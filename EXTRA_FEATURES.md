# Features extras de entrada e normalização (`--extra-features`, `--input-norm`)

Por padrão o encoder recebe, por frame, as 1035 colunas do Passo 3: posição,
velocidade e aceleração dos 115 pontos. Estas duas flags, **desligadas por
padrão**, mudam essa entrada sem reextrair a base:

- `--extra-features GRUPOS` acrescenta colunas calculadas **sob demanda** (no
  `Dataset`, ao carregar cada `.npy`) a partir das posições;
- `--input-norm` normaliza cada coluna (z-score) com média e desvio do treino.

O código fica em [`skeltrans/training/data/features.py`](skeltrans/training/data/features.py).

## Grupos

Os grupos seguem os parâmetros fonológicos da Libras:

| Grupo | Parâmetro | O que calcula | Colunas |
|---|---|---|---|
| `A` | Configuração de mão | mão centrada no punho e ÷ tamanho da palma (63), flexão nas 15 articulações dos dedos em radianos (π = esticado), distâncias entre as 5 pontas ÷ palma (10) — por mão | 176 |
| `B` | Orientação da palma | vetor normal unitário da palma, por mão | 6 |
| `C` | Ponto de articulação | punho e ponta do indicador até nariz, boca, peito e cada ombro (por mão) + punho a punho | 21 |
| `D` | Movimento | velocidade escalar de cada punho | 2 |
| `E` | Não manuais | abertura da boca, abertura dos olhos e altura das sobrancelhas (razões) | 5 |
| `F` | Presença | 1/0 por grupo detectado: pose, mão esq., mão dir., face | 4 |
| `H` | Cabeça | giro lateral (yaw), inclinação vertical (pitch) e lateral (roll), estimados de nariz, olhos e orelhas da pose, + a variação de cada um entre frames (aceno, balanço) | 6 |
| `I` | Movimento das mãos | direção do movimento do punho (vetor unitário), deslocamento do punho em 4 e 8 frames (o arco do movimento), rotação da palma entre frames (radianos) e movimento dos dedos em relação ao punho ÷ palma, por mão | 22 |
| `J` | Relação entre as mãos e contato | vetor punho esq. − punho dir., menor distância entre as pontas das duas mãos, menor distância das pontas de cada mão ao centro da palma da outra, vetor ponta do indicador − nariz de cada mão | 12 |

Com `A`–`F`, a entrada passa de 1035 para **1249** colunas; com todos os
grupos (`A`–`F`, `H`, `I`, `J`), para **1289**. A ordem das letras não importa
(`F,A` = `A,F`). Não existe grupo `G` (reservado para a forma da boca, ainda
não implementada).

- `A`, `B`, `E` e `H` são razões ou ângulos: **não dependem da escala** do frame.
- `I` e `J` são diferenças entre pontos ou entre frames: **não dependem da
  posição** do corpo no frame.
- Mão (ou face) não detectada → as features dela ficam em 0, e o grupo `F`
  indica que esse 0 significa "ausente". Por isso `A` deve vir com `F`.
- Em `H`, `I` e `J`, o que compara dois frames (variação, deslocamento,
  rotação) fica em 0 no início da frase e quando o ponto falta em algum dos
  dois frames; o que precisa das duas mãos fica em 0 quando falta uma delas.
- As escalas dos grupos são diferentes (radianos, razões, 0/1), então use
  `--input-norm` junto.
- `H`, `I` e `J` vieram depois de `A`–`F` e não mudam as colunas deles:
  checkpoints treinados com `A`–`F` recebem exatamente a mesma entrada.

### Por que H, I e J

As substituições são o maior erro do WER (o modelo acha o sinal, mas confunde
qual é). Os três grupos dão ao encoder, prontas, pistas que hoje ele precisa
deduzir sozinho das coordenadas:

- **H (cabeça):** aceno e balanço marcam negação, afirmação e pergunta, e
  mudam a frase alemã sem aparecer como glosa separada.
- **I (movimento):** muitos pares de sinais têm a mesma forma de mão e diferem
  só na direção, no arco ou na rotação do movimento; `D` só tinha a velocidade
  escalar do punho.
- **J (relação e contato):** onde uma mão está em relação à outra e se elas se
  tocam fazem parte do ponto de articulação; `C` só tinha distâncias, sem
  direção.

## Normalização (`--input-norm`)

Antes do treino começar, o rank 0 percorre o conjunto de **treino** uma vez e
calcula média e desvio de cada coluna sobre todos os frames reais. A
validação e o teste nunca entram nessas estatísticas. Colunas constantes ficam
com desvio 1.

As estatísticas ficam em buffers do encoder (`encoder.input_mean`,
`encoder.input_std`), ou seja, **dentro do `.pt`**. O padding continua 0
depois da normalização.

## Uso

```bash
# ablation, uma execução por linha (mesmos hiperparâmetros no resto)
python3 slt_model.py ... --input-norm                       --out-dir ck_norm
python3 slt_model.py ... --input-norm --extra-features A,F  --out-dir ck_AF
python3 slt_model.py ... --input-norm --extra-features A,C,F --out-dir ck_ACF

# H, I e J sobre a receita atual (A–F), um de cada vez e depois juntos
python3 slt_model.py ... --input-norm --extra-features A,B,C,D,E,F,H       --out-dir ck_AF_H
python3 slt_model.py ... --input-norm --extra-features A,B,C,D,E,F,I       --out-dir ck_AF_I
python3 slt_model.py ... --input-norm --extra-features A,B,C,D,E,F,J       --out-dir ck_AF_J
python3 slt_model.py ... --input-norm --extra-features A,B,C,D,E,F,H,I,J   --out-dir ck_AF_HIJ
```

Um checkpoint com `--init-encoder` precisa ter sido pré-treinado com os mesmos
grupos (a dimensão da entrada muda).

Acompanhe com `--eval-every` (BLEU/METEOR na validação) e, com `--use-ctc`,
pelo WER de glosas no `evaluate_slt.py --wer`.

## Avaliação, inferência e checkpoints

- `evaluate_slt.py` e `infer_slt.py` **não têm flags novas**: os grupos ficam
  gravados no checkpoint (`args.model.extra_features`), e a normalização vem
  nos buffers. A entrada é montada pela mesma função do treino.
- Ao carregar, a dimensão do `input_proj` é conferida contra os grupos
  gravados; se não baterem, o carregamento falha com mensagem explícita.
- Checkpoints anteriores a estas flags carregam como antes: 1035 colunas, sem
  normalização.
- Sem as flags, a entrada e o `state_dict` são idênticos aos de antes.

## Custo

Calcular `A`–`F` leva ~4 ms por frase de 600 frames num núcleo de CPU, e
todos os grupos (`A`–`F`, `H`, `I`, `J`), ~5,6 ms (medido em dez/2026). Isso roda nos workers do `DataLoader`, em paralelo com a GPU. Se o uso da
GPU (`nvidia-smi`) cair durante o treino, aumente `--num-workers`. A
normalização percorre o treino uma vez no início (usando os mesmos workers).

## Testes

```bash
python3 tests/test_extra_features.py
python3 tests/test_extra_features_hij.py
```

O segundo arquivo testa `H`, `I` e `J` com geometria montada à mão: cabeça reta
dá yaw e roll 0, girar o nariz ou inclinar os olhos dá o valor esperado; punho
em linha reta dá direção (1, 0, 0) e o deslocamento certo em 4 e 8 frames;
palma girando 0,1 rad por frame dá rotação 0,1; dedos parados dão movimento 0;
mãos encostadas dão contato 0; mão ausente zera as relações; e as colunas de
`A`–`F` continuam idênticas.

Cobre: dimensões, entrada idêntica sem grupos, invariância à escala e à
translação, mão ausente zerada e sinalizada, ângulo de dedo esticado = π,
padding em 0 após a normalização e o ciclo salvar → carregar checkpoint.
