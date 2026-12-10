# Ideia: complementar (ou substituir) a cross-entropy da tradução

> **Status:** ideia registrada, ainda não implementada.
> **Motivação:** resultados do PHOENIX-2014T até dez/2026.
> **Objetivo:** subir o BLEU-4 mudando **como a tradução é cobrada** no treino,
> sem mexer na arquitetura.

---

## 1. Por que olhar para a perda

- O melhor modelo de vídeo chega a **19,35** de BLEU-4 (v18); o mesmo decoder,
  traduzindo glosas perfeitas, chega a **25,47** (teto do Gloss2Text). Há
  ~6 pontos entre o que o decoder consegue e o que ele entrega a partir do vídeo.
- O maior salto do projeto (+1,5 BLEU-4, v15) veio de mudar **o treino da
  tradução** (label smoothing e lr do decoder), não a arquitetura.
- A perda de tradução hoje é a **cross-entropy (CE)** por token, com label
  smoothing 0,1.

---

## 2. A CE e os seus limites

A CE cobra, em cada posição da frase, `−log` da probabilidade dada ao token
certo, com **teacher forcing** (o decoder vê os tokens certos anteriores). Ela é
estável e barata, mas tem três limites conhecidos:

1. **Alvo pobre:** a referência é uma única frase; a CE ensina "100% neste
   token" (ou 90%, com label smoothing), sem dizer quais alternativas também
   seriam boas.
2. **Descompasso de métrica:** minimizar a CE por token não é o mesmo que
   maximizar o BLEU da frase inteira.
3. **Viés de exposição:** no treino o decoder nunca vê os próprios erros; na
   geração ele precisa continuar depois de errar.

Quase nenhuma alternativa **substitui** a CE por completo: elas são **somadas**
a ela ou usadas como **ajuste fino** depois de um treino com CE.

---

## 3. As alternativas

### 3.1 Destilação de conhecimento a partir do Gloss2Text — a mais promissora

O projeto já tem um **professor**: o T5 do pré-treino Gloss2Text
(`pretrain_decoder.py`), que traduz glosas com BLEU-4 25,47. O aluno é o
modelo de vídeo.

**Por token (word-level KD):** a cada lote, o professor recebe as **glosas
verdadeiras** da frase e produz, para cada posição do texto, a distribuição de
probabilidades sobre o vocabulário. O aluno aprende a imitá-la:

```
L = (1 − β) · CE  +  β · KL(aluno ‖ professor)  +  λ · CTC
```

```
CE (one-hot):  "regnet" 100%
professor:     "regnet" 62% · "regnen" 21% · "wird" 9% · ...
```

A distribuição do professor diz quais palavras são alternativas plausíveis e
onde há dúvida: um alvo mais rico que a resposta única (ataca o limite 1).
Uma **temperatura** `τ` suaviza as duas distribuições antes do KL.

**Por sequência (sequence-level KD):** antes do treino, o professor traduz
todas as frases do treino (beam search). O aluno é treinado para reproduzir as
**traduções do professor** no lugar das referências (ou com as duas). As
traduções do professor são mais regulares e fáceis de aprender, e em tradução
com pouco dado isso costuma ajudar.

**Por que combina com o projeto:** o professor já existe; ataca o lado da
tradução, onde está o gargalo; e mira exatamente a distância até o teto.

### 3.2 R-Drop (regularização por consistência)

Cada frase passa **duas vezes** pelo modelo; como o dropout é aleatório, as
saídas diferem um pouco. Uma perda extra obriga as duas a concordarem:

```
L = CE₁ + CE₂ + α · KL_simétrico(saída₁, saída₂)  (+ λ · CTC)
```

É uma regularização forte, com ganhos relatados em tradução com pouco dado. O
custo é **dobrar o forward**: o treino fica ~1,5–2× mais lento.

### 3.3 Treino por sequência: MRT e aprendizado por reforço (SCST)

O modelo **gera** frases candidatas durante o treino, calcula o BLEU de cada uma
e é ajustado para favorecer as melhores (ataca os limites 2 e 3):

- **MRT** (*Minimum Risk Training*): minimiza o risco esperado, `−BLEU`, sobre um
  conjunto de candidatas amostradas;
- **SCST** (*self-critical*): REINFORCE com o BLEU como recompensa e a frase do
  greedy como linha de base.

Usado quase sempre como **ajuste fino** de um modelo já treinado com CE, por
poucas épocas. Ganho típico em tradução: de alguns décimos a ~1–2 pontos de BLEU.
Custo alto (geração dentro do treino) e risco de instabilidade.

### 3.4 Menos indicadas para este projeto

| Alternativa | O que faz | Por que não priorizar |
|---|---|---|
| Focal loss | dá menos peso aos tokens fáceis | resultados mistos em tradução; o label smoothing já cobre parte do efeito |
| Scheduled sampling | às vezes alimenta o decoder com os próprios palpites | não é uma perda nova; efeito pequeno em Transformers |
| Unlikelihood | pune repetições | o `--no-repeat-ngram-size` já resolve na decodificação |

---

## 4. Como se relaciona com o que já existe

- **Label smoothing:** compatível com todas. Na destilação por token, o KL com
  o professor já faz papel parecido; vale testar `β` com e sem o label smoothing.
- **CTC:** continua somada, inalterada; as alternativas mexem só na parte da tradução.
- **Diagnóstico `--log-loss-parts`:** passa a registrar também a nova parcela
  (KL, R-Drop ou risco), para ver se ela compete com a CE ou com a CTC no encoder.
- **Pré-treino do decoder:** a destilação usa o mesmo modelo como professor; as
  duas coisas podem ser combinadas (aluno com `--t5` pré-treinado **e** destilação).

---

## 5. Plano de implementação

Em ordem de custo, cada uma atrás de flags, sem mudar o treino quando desligada
(regressão bit a bit, como nas outras funcionalidades):

1. **Destilação por sequência** (a mais simples): um script
   (ex.: `tools/distill_targets.py`) que traduz o treino com o professor e grava
   um manifesto com as traduções dele (campo `text` trocado, ou um campo extra).
   O treino de sinais usa esse manifesto; **nenhuma mudança no `slt_model.py`**.
2. **Destilação por token:** flags como `--distill-teacher <pasta best/>`,
   `--distill-weight β` e `--distill-temp τ`. O professor roda só o forward
   sobre as glosas do lote (o collate já carrega as glosas quando o CTC está
   ligado) e o KL entra na soma.
3. **R-Drop:** `--rdrop-alpha α`; dois forwards por lote e o KL entre eles.
4. **MRT / SCST:** um modo de ajuste fino (`--mrt-epochs`, número de candidatas,
   métrica de recompensa), partindo de um `best.pt`.

---

## 6. Plano de experimentos

Cada linha muda uma coisa em relação à melhor receita (v15/v18), mesma semente:

| # | Experimento | Pergunta |
|---|---|---|
| 1 | Destilação por sequência (alvo = traduções do professor) | Um alvo mais regular ajuda com pouco dado? |
| 2 | Destilação por sequência (referência + professor) | Misturar os dois alvos é melhor que trocar? |
| 3 | Destilação por token, `β ∈ {0,3; 0,5}`, `τ ∈ {1; 2}` | Quanto o alvo "macio" do professor fecha da distância até o teto? |
| 4 | R-Drop, `α ∈ {1; 5}` | A regularização por consistência ajuda além do label smoothing? |
| 5 | MRT como ajuste fino do melhor modelo | Otimizar o BLEU diretamente rende os últimos pontos? |

Comparar **BLEU-4**, **METEOR** e o **WER** (para ver se o encoder é afetado),
com 2–3 sementes nas configurações finais.

---

## 7. Riscos

- **Professor ruim em alguns casos:** o professor traduz glosas; onde o vídeo tem
  informação que as glosas não têm, ele pode puxar o aluno para uma tradução pior.
  Por isso a destilação entra **com** a CE, com peso `β`, e não no lugar dela.
- **Custo:** destilação por token adiciona um forward do professor por lote;
  R-Drop dobra o forward; MRT gera frases durante o treino.
- **Instabilidade do MRT/SCST:** começar só depois de um treino com CE, com lr
  baixo e poucas épocas.

---

## 8. Referências (conferir antes de citar)

- Hinton, Vinyals & Dean, *Distilling the Knowledge in a Neural Network*, 2015 —
  destilação com temperatura.
- Kim & Rush, *Sequence-Level Knowledge Distillation*, EMNLP 2016 — destilação
  por token e por sequência em tradução.
- Liang et al., *R-Drop: Regularized Dropout for Neural Networks*, NeurIPS 2021.
- Shen et al., *Minimum Risk Training for Neural Machine Translation*, ACL 2016.
- Edunov et al., *Classical Structured Prediction Losses for Sequence to Sequence
  Learning*, NAACL 2018 — comparação de perdas por sequência em tradução.
- Rennie et al., *Self-critical Sequence Training for Image Captioning*, CVPR 2017.
- Bengio et al., *Scheduled Sampling for Sequence Prediction with Recurrent Neural
  Networks*, NeurIPS 2015.
- Welleck et al., *Neural Text Generation with Unlikelihood Training*, ICLR 2020.
- Lin et al., *Focal Loss for Dense Object Detection*, ICCV 2017.
