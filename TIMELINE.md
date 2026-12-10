# Timeline do SkeLTrans

Histórico das ideias implementadas no framework: **o quê**, **quando**, **por
quê** e, quando houver, **o efeito medido**. A fonte das datas é o git; os
resultados são os do conjunto de **teste** do PHOENIX-2014T informados em cada
treino.

**Como atualizar:** a cada alteração no framework, acrescente uma entrada no
**topo** da seção 1, com:

```
### AAAA-MM-DD · Título curto
- **Tipo:** Funcionalidade | Correção | Ferramenta | Infraestrutura | Documentação | Ideia
- **Commit:** `abc1234`
- **O quê:** o que mudou (flags, arquivos principais).
- **Por quê:** o problema ou a hipótese.
- **Padrão:** se muda o comportamento sem flags (ou "desligado; sem a flag, nada muda").
- **Resultado:** efeito medido, quando houver (ou "a medir").
- **Docs:** onde está documentado.
```

Resultados de treino novos entram também na tabela da seção 2.

---

## 1. Linha do tempo (mais recente primeiro)

### 2026-12-10 · Ideia: complementar ou substituir a cross-entropy da tradução
- **Tipo:** Ideia
- **Commit:** (a commitar)
- **O quê:** nota `ideas/alternativas-cross-entropy.md` com os limites da CE (alvo pobre, descompasso com o BLEU, viés de exposição) e as alternativas: destilação a partir do professor Gloss2Text (por token e por sequência, a mais promissora), R-Drop, MRT/SCST e as menos indicadas (focal loss, scheduled sampling, unlikelihood), com plano de implementação e de experimentos.
- **Docs:** pasta `ideas/` (ver seção 3).

### 2026-12-10 · Registro das perdas separadas e do gradiente de cada uma no encoder
- **Tipo:** Ferramenta
- **Commit:** (a commitar)
- **O quê:** `--log-loss-parts N` grava, num único arquivo (`<out-dir>/loss_history.jsonl`), a CE e a CTC separadas e, a cada N passos, o gradiente que cada uma manda para o encoder (normas e cosseno: > 0 cooperam, < 0 competem). As linhas de época trazem as médias e, na mesma linha, a `val_loss` e as métricas da validação. Código em `skeltrans/training/loss_parts.py`; o `SLTModel` passa a expor as parcelas da perda (`last_loss_parts`). Em DDP, só as perdas separadas (o diagnóstico de gradiente fica desligado).
- **Por quê:** o encoder recebe gradiente da CE e da CTC; o WER melhora treino após treino e o BLEU não acompanha. Medir se as duas perdas competem decide se vale separá-las (peso da CE no encoder ou treino em fases).
- **Padrão:** só registra. O treino é bit a bit idêntico com e sem a flag (verificado com o diagnóstico em todo passo e com `--grad-checkpoint`) e ao commit anterior.
- **Resultado:** a medir no PHOENIX.
- **Docs:** `docs/diagnostico-perdas.md`; testes em `tests/test_loss_parts.py` (7).

### 2026-12-08 · mBART no pré-treino do decoder (fase 1: medir o teto)
- **Tipo:** Funcionalidade
- **Commit:** (a commitar)
- **O quê:** o `pretrain_decoder.py` passa a aceitar um mBART em `--t5` (ex.: `facebook/mbart-large-cc25`): o modelo é carregado pela config (`AutoModelForSeq2SeqLM`), o tokenizer recebe os idiomas (`--src-lang`/`--tgt-lang`, padrão `de_DE`) e a geração começa pelo código de idioma (`decoder_start_token_id` no cc25, `forced_bos_token_id` no mBART-50). Nova `--freeze-embeddings` (tira a tabela de embeddings do otimizador; no mBART, ~256M parâmetros). O `slt_model.py` recusa um mBART no `--t5` com mensagem clara (a integração é a fase 2).
- **Por quê:** o teto do GermanT5 é 25,47, abaixo da meta de 30. Medir o teto do mBART decide, com pouco custo, se vale integrá-lo ao treino de sinais.
- **Padrão:** sem mudança para o T5: o Gloss2Text com T5 e o treino de sinais são bit a bit idênticos ao commit anterior.
- **Resultado:** a medir (teto do mBART contra 25,47 do GermanT5).
- **Docs:** seção 4b de `docs/decoder/gloss2text.md`, seção 6b de `docs/comandos-treinamento.md`; testes em `tests/test_pretrain_decoder_mbart.py` (7).

### 2026-12-08 · Referências da literatura para cada ideia
- **Tipo:** Documentação
- **Commit:** (a commitar)
- **O quê:** `docs/referencias-literatura.md` associa cada ideia implementada a artigos da literatura (origem, inspiração ou comparação), com as 50 referências conferidas na web e os pontos ainda a conferir antes de citar.
- **Por quê:** fundamentar cada decisão do framework na literatura, para a tese e as apresentações.
- **Padrão:** só documentação.
- **Resultado:** a busca achou o MSKA (Guan et al., 2024), só com keypoints, com BLEU-4 29,03 no teste do PHOENIX-2014T: resultados perto de 30 são possíveis só com esqueleto (com extrator whole-body e vários fluxos).
- **Docs:** `docs/referencias-literatura.md`.

### 2026-12-08 · Features extras H (cabeça), I (movimento das mãos) e J (relação entre as mãos)
- **Tipo:** Funcionalidade
- **Commit:** `33888cc`
- **O quê:** três grupos novos em `--extra-features` (`skeltrans/training/data/features.py`): **H** (6) yaw, pitch e roll da cabeça a partir de nariz, olhos e orelhas da pose, mais a variação entre frames; **I** (22) direção do movimento do punho, deslocamento em 4 e 8 frames, rotação da palma e movimento dos dedos em relação ao punho, por mão; **J** (12) vetor entre os punhos, menor distância entre as pontas das duas mãos (contato), pontas de cada mão até a palma da outra e vetor indicador − nariz. Com A–F + H, I, J a entrada tem 1289 colunas. Custo: ~1,7 ms a mais por frase de 600 frames.
- **Por quê:** as substituições dominam o WER (o modelo acha o sinal e confunde qual é). D só tinha a velocidade escalar do punho, C só distâncias sem direção e nada descrevia a cabeça; aceno/balanço marcam negação e pergunta, e muitos pares de sinais diferem só no movimento ou no contato.
- **Padrão:** desligado; sem as letras novas, a entrada é idêntica. As colunas de A–F não mudam (conferido bit a bit), então checkpoints antigos continuam iguais.
- **Resultado:** a medir (sobre a melhor receita, um grupo por vez e depois H,I,J juntos).
- **Docs:** `EXTRA_FEATURES.md`, seção 7b de `docs/comandos-treinamento.md`; testes em `tests/test_extra_features_hij.py` (15).

### 2026-11-24 · Pré-treino do decoder em Gloss2Text
- **Tipo:** Funcionalidade
- **Commit:** `674df76`
- **O quê:** `pretrain_decoder.py` (código em `skeltrans/training/gloss2text.py`) treina o T5 a traduzir as glosas verdadeiras dos manifestos (`tokens` → `text`), só com texto, e salva a melhor época da validação em `<out-dir>/best` (formato Hugging Face). No SLT, basta `--t5 <out-dir>/best`: nenhuma flag nova, e avaliação e inferência carregam o T5 pelo caminho gravado no checkpoint. Com `--test-manifest`, mede o **teto do decoder** (BLEU com glosas perfeitas) em `teto.json`. Opções: `--gloss-noise` / `--noise-mix` (glosas do treino corrompidas como pelo encoder: substituição, deleção, inserção), `--lowercase-glosses`, `--drop-markers`; `--label-smoothing`, `--select-by`, `--seed`, `--low-vram`, `--grad-checkpoint`.
- **Por quê:** até a v17 o WER caiu a cada treino e o BLEU estacionou em ~19; o gargalo é a tradução. Separar "ler o encoder" de "traduzir a gramática de sinais" deixa ao decoder só a primeira tarefa no SLT, e o teto diz se a meta de 30 é alcançável com esse decoder.
- **Padrão:** só um script novo; nenhum arquivo existente do treino mudou (treino bit a bit idêntico ao commit anterior).
- **Resultado:** v18 (= v17 com `--t5` pré-treinado, mesma semente): BLEU-4 19,35 contra 18,92 da v17 (+0,43), BLEU-3 +0,47, METEOR −0,18, WER 36,63 (+0,68). Ganho pequeno, dentro do ruído de uma semente; melhor BLEU-4 até agora por margem mínima (19,22 da v15). **Teto do decoder** (GermanT5 nl36, glosas verdadeiras do teste, beam 4): BLEU-4 25,47, BLEU-1 49,07, METEOR 46,44. A v18 chega a ~76% do teto; a meta de 30 está acima do que esse decoder traduz mesmo com glosas perfeitas.
- **Docs:** `docs/decoder/gloss2text.md`, seção 6b de `docs/comandos-treinamento.md`, `ideas/pretreino-decoder-gloss2text.md`; testes em `tests/test_pretrain_decoder.py` (11).

### 2026-11-23 · Página de comandos de treinamento
- **Tipo:** Documentação
- **Commit:** `b829f39`
- **O quê:** `docs/comandos-treinamento.md` reúne, em PowerShell e bash, os comandos de cada módulo (receita base v15, `flat`, `parts`, `gcn`, `concept`, pré-treino, augmentation, multi-GPU, avaliação, média de checkpoints, ajuste da decodificação e inferência). A receita base de `docs/encoders/README.md` passou da v11 para a v15.
- **Por quê:** ter num lugar só tudo o que é preciso para rodar cada experimento.
- **Padrão:** só documentação.
- **Docs:** `docs/comandos-treinamento.md`.

### 2026-11-23 · Ideia: encoder em múltiplos fluxos com fusão tardia
- **Tipo:** Ideia
- **Commit:** `b829f39`
- **O quê:** nota `ideas/encoder-multifluxo-fusao-tardia.md`: um encoder temporal para as mãos e outro para corpo + rosto, cada um com CTC auxiliar, fundidos antes do T5; plano para implementar atrás de `--encoder-streams` sem mudar o padrão.
- **Docs:** pasta `ideas/` (ver seção 3).

### 2026-11-23 · Pré-treino do encoder por masked pose modeling
- **Tipo:** Funcionalidade
- **Commit:** `b829f39`
- **O quê:** `pretrain_encoder.py` (código em `skeltrans/training/pretrain.py` e `models/masked_pose.py`) esconde trechos dos keypoints (`--mask-mode frames|hands|mixed`, `--mask-ratio`, `--mask-span`) e treina o `LandmarkEncoder` a reconstruí-los, sem glosas nem traduções. Gera `encoder.pt` (só o encoder + spec + estatísticas do `--input-norm`; lido com `weights_only=True`). No SLT, `--init-encoder <encoder.pt>` carrega esses pesos como ponto de partida, conferindo antes que `--extra-features`, `--input-norm`, `--encoder-type`, `--d-model`, `--nhead`, `--num-layers` e `--ds-steps` são os mesmos. Novo `KeypointDataset` (manifestos sem texto).
- **Por quê:** ~7 mil frases é pouco para um encoder que começa do zero; reconstruir keypoints escondidos ensina a estrutura do movimento, o que deve reduzir as substituições (≈23 dos 37,5 de WER da v15). Permite usar keypoints sem rótulo de outros datasets.
- **Padrão:** desligado; sem `--init-encoder`, o treino é o mesmo de antes. Avaliação e inferência não mudam (o `best.pt` contém tudo).
- **Resultado:** v19 (v15 com `--init-encoder` **e** `--t5` pré-treinado, 70 épocas, seed 1): BLEU-4 18,33 (−0,89 vs v15), WER 36,89 (−0,6), com deleções no menor valor até agora (8,58) e substituições maiores (24,46 vs 23,10). Duas mudanças juntas. **v20** (só `--init-encoder`, 100 épocas, patience 20, seed 1; base justa = v17): BLEU-4 18,62 (−0,30), WER 37,90 (+1,95), sub 25,38 (+3,05), del 7,83 (−2,32), ins 4,69 (+1,22). Mesmo padrão da v19: o encoder pré-treinado emite mais glosas (menos deleções), porém mais erradas (mais substituições e inserções). Pré-treinado só com o train do PHOENIX, não ajudou. **v21** (v20 com `--encoder-lr 1e-4`): BLEU-4 17,13 (−1,49 vs v20), WER 41,96 (+4,06), sub 27,67, del 9,29, ins 5,00. Com lr menor o encoder fica mais preso aos pesos do pré-treino e piora: o problema não era o lr destruir o pré-treino, e sim a representação do masked pose modeling não servir para distinguir sinais. Linha do pré-treino do encoder (só com o train do PHOENIX) encerrada por ora.
- **Docs:** `docs/encoders/pretrain.md`; testes em `tests/test_pretrain_encoder.py` (19).

### 2026-11-22 · Tour guiado pelo código
- **Tipo:** Ferramenta
- **Commit:** `208754c`
- **O quê:** `tools/tour_um_lote.py` passa um lote pelo código real e imprime formas, máscaras e perdas em cada etapa (Dataset, collate, encoder, T5, CTC, otimizador, geração). Roda sem dados (`--sintetico`) ou com um manifesto real.
- **Por quê:** acompanhar e explicar o que o código faz, lendo-o pelo caminho de um lote.
- **Padrão:** ferramenta à parte; não muda o treino.
- **Docs:** guia "Tour guiado pelo código" (biblioteca Explicador).

### 2026-11-22 · Data augmentation dos keypoints
- **Tipo:** Funcionalidade
- **Commit:** `a499026`
- **O quê:** `--aug-speed`, `--aug-spatial`, `--aug-noise`, `--aug-flip` (`skeltrans/training/data/augment.py`), só no treino. Recalcula velocidade/aceleração, preserva ausentes, roda antes das `--extra-features`.
- **Por quê:** ~7 mil frases de treino é pouco para um encoder do zero; receita do SignCLIP, com o mesmo extrator e a mesma normalização.
- **Padrão:** desligado; sem as flags, cada frase sai idêntica.
- **Resultado:** a medir (sugestão: uma por vez sobre o v15, começando por `--aug-speed 0.2`).
- **Docs:** `AUGMENTATION.md`.

### 2026-11-22 · Correções da extração: estado do Holistic e proporção da imagem
- **Tipo:** Correção
- **Commit:** `5b0d086`
- **O quê:** (1) o estado do MediaPipe Holistic passa a ser zerado antes de cada vídeo (s3 e `infer_slt.py`); (2) `--aspect` (s4, s5, infer) leva X e Z à escala de Y antes de normalizar.
- **Por quê:** (1) o rastreamento e a suavização vazavam de um vídeo para o seguinte, e o resultado dependia do vídeo anterior, do `--workers` e da ordem; (2) o MediaPipe divide X pela largura e Y pela altura, o que distorce ângulos e distâncias no PHOENIX (210 × 260).
- **Padrão:** (1) muda a extração (os `.npy` antigos têm o problema; reextrair para corrigir); (2) desligado, saída idêntica byte a byte sem a flag.
- **Resultado:** a medir (renormalizar com `--aspect 210x260`; depois reextrair).
- **Docs:** `documentations/PHOENIX.md` (seções 6.3 e 6.4).

### 2026-11-22 · Ideias: extrator whole-body e alinhamento contrastivo
- **Tipo:** Ideia
- **Commit:** `76fbd1b`
- **O quê:** notas `ideas/extrator-whole-body-sapiens.md` e `ideas/alinhamento-contrastivo-pose-texto.md`.
- **Docs:** pasta `ideas/` (ver seção 3).

### 2026-11-10 · Encoder por conceitos
- **Tipo:** Funcionalidade
- **Commit:** `ced4880`
- **O quê:** `--temporal-mode concept` (+ `--concept-layers`, `--concept-queries`, `--concept-boundaries`, `--concept-greedy-prob`): uma posição de memória por sinal, com fronteiras dadas pelo CTC (alinhamento forçado no treino, greedy na inferência).
- **Por quê:** aproximar a memória do decoder de "um vetor por sinal", como as glosas.
- **Padrão:** `stride` (o original), bit a bit idêntico.
- **Resultado:** 1º treino (lr 3e-5, label smoothing 0,1, K=1, 4 + 2 camadas): BLEU-4 17,98, WER 38,25 (del 12,15). Contra a v16 (`stride`, mesma config): −0,78 de BLEU-4 e mais deleções (10,6 → 12,15). Com K=1, não ajudou; faltam as ablações K=2, greedy-prob e 6 camadas de frames.
- **Docs:** `docs/encoders/concept.md`.

### 2026-11-10 · Diagramas da arquitetura e ideia de pré-treino Gloss2Text
- **Tipo:** Documentação + Ideia
- **Commit:** `60fd917`
- **O quê:** diagramas draw.io (arquitetura versões 1 e 2 e exemplos didáticos) em `documentations/`; nota `ideas/pretreino-decoder-gloss2text.md`.

### 2026-11-09 · Seed, label smoothing, média de checkpoints e ajuste da decodificação
- **Tipo:** Funcionalidade + Ferramenta
- **Commit:** `767c04a`
- **O quê:** `--seed`; `--label-smoothing`; `tools/average_checkpoints.py`; `tools/tune_decoding.py`; `--length-penalty` e `--no-repeat-ngram-size` na avaliação e na inferência.
- **Por quê:** reprodutibilidade, regularização da tradução e ganhos "de graça" na geração.
- **Padrão:** treino bit a bit idêntico com os padrões.
- **Resultado:** v15 (com `--label-smoothing 0.1` e lr do decoder 5e-5): **BLEU-4 19,22**, maior salto até então (+1,5).
- **Docs:** `EVALUATION.md`, `INSTRUCTIONS.md`.

### 2026-10-28 · Encoder por grafo do esqueleto
- **Tipo:** Funcionalidade
- **Commit:** `b7d1a34`
- **O quê:** `--encoder-type gcn`: 115 nós, 128 arestas escritas à mão, 3 partições (ST-GCN), grafo aprendido, pooling por parte. Ausentes não diluem vizinhos; roda só nos frames reais.
- **Por quê:** dar ao encoder a estrutura do esqueleto (forma da mão), atacando as substituições do WER.
- **Padrão:** `flat` (o original).
- **Resultado:** não melhorou o BLEU frente ao `flat`.
- **Docs:** `ENCODER_GCN.md`.

### 2026-10-24 · Lr separado e encoder por partes
- **Tipo:** Funcionalidade
- **Commit:** `f2a92f2`
- **O quê:** `--encoder-lr` (lr próprio para encoder + CTC); `--encoder-type parts` (uma MLP por parte do corpo + fusão).
- **Por quê:** o encoder começa do zero e o decoder é pré-treinado; partes do corpo com redes próprias.
- **Padrão:** um lr só e `flat`; bit a bit idêntico.
- **Resultado:** lr separado entrou no v10 (BLEU-4 17,29); `parts` não melhorou o BLEU.
- **Docs:** `ENCODER_PARTS.md`.

### 2026-10-19 · Critério de seleção por métrica
- **Tipo:** Funcionalidade
- **Commit:** `5312063`
- **O quê:** `--select-by {val_loss,bleu1..4,meteor}`; `best_loss.pt` para comparação; `--patience` em épocas desde a melhor avaliação; broadcast da métrica no DDP.
- **Por quê:** o menor val_loss não é o maior BLEU, e o early stopping pela loss cortava treinos com o BLEU ainda subindo.
- **Padrão:** `val_loss` (o original).
- **Docs:** `INSTRUCTIONS.md`, `MULTI_GPU.md`.

### 2026-10-19 · Estatísticas das features
- **Tipo:** Ferramenta
- **Commit:** `3926b37`
- **O quê:** `tools/landmark_stats.py`: distribuição de T, simulação de padding por lote e magnitude por grupo/canal.

### 2026-10-19 · Features extras e normalização da entrada
- **Tipo:** Funcionalidade
- **Commit:** `17636ad`
- **O quê:** `--extra-features` (grupos A–F: configuração de mão, orientação da palma, ponto de articulação, movimento, não manuais, presença) e `--input-norm` (z-score com estatísticas do treino, gravado no `.pt`).
- **Por quê:** entregar ao modelo os parâmetros fonológicos prontos e pôr as colunas na mesma escala.
- **Padrão:** desligado; entrada e `state_dict` idênticos.
- **Resultado:** v10 (A,B,C) BLEU-4 17,29 / WER 43,5; v11 (A,B,C,F + input-norm) 17,81 / 40,0; A–F + input-norm 17,72 / 38,5.
- **Docs:** `EXTRA_FEATURES.md`.

### 2026-10-13 · BLEU durante o treino e dump da configuração
- **Tipo:** Funcionalidade
- **Commit:** `19325aa`
- **O quê:** `--eval-every`, `--eval-beams`, `--eval-max-samples` (`eval_history.jsonl`); `training_config.json` com comando, versões, commit e hardware.
- **Por quê:** acompanhar a métrica de tradução, e não só a loss; registrar exatamente como cada treino foi feito.
- **Docs:** `INSTRUCTIONS.md`.

### 2026-10-08 · Correções e documentação do PHOENIX
- **Tipo:** Correção + Documentação
- **Commit:** `e530bb3`
- **O quê:** ajustes em checkpoint/modelo; `documentations/PHOENIX.md` (adaptação, ambiente, passo a passo) e `EVALUATION.md`.

### 2026-09-29 · Downsampling temporal no encoder
- **Tipo:** Funcionalidade
- **Commit:** `e2b5921`
- **O quê:** `--ds-steps` (convoluções stride 2 antes do Transformer: T → T/2ⁿ), com a máscara reduzida propagada para o T5 e o CTC.
- **Por quê:** frases longas e redundantes; atenção mais barata; proporção frames/palavras mais próxima do pré-treino do T5.
- **Resultado:** `--ds-steps 8` colapsava as frases do PHOENIX para 1 posição (BLEU-4 5,4, WER 99); com `--ds-steps 2`, BLEU-4 11,38.

### 2026-09-29 · Suporte ao PHOENIX-2014T
- **Tipo:** Funcionalidade + Ferramenta
- **Commit:** `3af9b2c`
- **O quê:** `tools/phoenix_prepare.py` (manifestos com `text` e `tokens`), `tools/phoenix_detection_report.py`, WER de glosas (`--wer`) e BERTScore (`--bertscore`) na avaliação.
- **Por quê:** levar o pipeline do V-LIBRASIL ao PHOENIX, base com resultados comparáveis na literatura.

### 2026-08-05 · Treino multi-GPU (DDP)
- **Tipo:** Infraestrutura
- **Commit:** `67bd932`
- **O quê:** `torchrun` → um processo por GPU, DistributedSampler, val_loss global, salvamento só no rank 0.
- **Padrão:** `python3` continua em 1 GPU.
- **Docs:** `MULTI_GPU.md`.

### 2026-08-05 · Gradient checkpointing
- **Tipo:** Infraestrutura
- **Commit:** `c4641bf`
- **O quê:** `--grad-checkpoint` no LandmarkEncoder e no decoder T5.
- **Por quê:** falta de memória por ativações de atenção em sequências longas.
- **Docs:** `LOW_VRAM.md`.

### 2026-08-05 · Economia de memória de GPU
- **Tipo:** Infraestrutura
- **Commit:** `e853104`
- **O quê:** `--low-vram`: offload do encoder T5, bf16 e AdamW 8-bit.
- **Docs:** `LOW_VRAM.md`.

### 2026-07-29 · Estrutura do projeto
- **Tipo:** Funcionalidade
- **Commit:** `1ad2940` (e `483d498`, README)
- **O quê:** pipeline de dados do V-LIBRASIL (s1–s5: vocabulário, filtro, mapeamento sentença → vídeos, extração MediaPipe, normalização, síntese de frases por keyframe blending) e o modelo SLT (LandmarkEncoder + decoder T5, CTC opcional, early stopping, avaliação e inferência).

---

## 2. Marcos de resultado (PHOENIX-2014T, teste)

| Data | Treino | Mudança principal | BLEU-4 | WER |
|---|---|---|---|---|
| ~2026-10-15 | v7 | `--ds-steps 8` (frases colapsadas) | 5,4 | 99,3 |
| 2026-10-19 | linha de base | `--ds-steps 2`, lote 64, `--max-text-len 64` | 11,38 | — |
| 2026-10-20 | — | (config não registrada) | 16,51 | 45 |
| 2026-10-25 | v10 | extras A,B,C · CTC 1,0 · `--encoder-lr` · `--select-by bleu4` | 17,29 | 43,46 |
| 2026-10-26 | v11 | + F · `--input-norm` | 17,81 | 40,01 |
| 2026-11-09 | — | extras A–F · `--input-norm` | 17,72 | 38,53 |
| 2026-11-11 | **v15** | lr do decoder 5e-5 · `--label-smoothing 0.1` | **19,22** | 37,5 |
| 2026-11-13 | v16 | v15 com `--lr 3e-5` | 18,76 | 37,97 |
| 2026-11-13 | concept v1 | `--temporal-mode concept` (lr 3e-5) | 17,98 | 38,25 |
| 2026-11-24 | v17 | v15 com `--epochs 100 --patience 25` | 18,92 | **35,95** |
| 2026-12-03 | **v18** | v17 com `--t5` = decoder pré-treinado em Gloss2Text | **19,35** | 36,63 |
| 2026-12-04 | v19 | v15 com `--t5` pré-treinado **e** `--init-encoder` (os dois pré-treinos) | 18,33 | 36,89 |
| 2026-12-07 | v20 | v17 com `--init-encoder` (só o encoder pré-treinado) | 18,62 | 37,90 |
| 2026-12-08 | v21 | v20 com `--encoder-lr 1e-4` (em vez de 3e-4) | 17,13 | 41,96 |

Padrão observado até nov/2026: o WER cai a cada treino, mas o BLEU-4 cresce
pouco; o gargalo passou para o lado da tradução (decoder).

---

## 3. Ideias registradas (ainda não implementadas)

| Data | Ideia | Nota |
|---|---|---|
| 2026-12-10 | Complementar ou substituir a CE da tradução: destilação a partir do professor Gloss2Text (por token e por sequência), R-Drop, MRT/SCST | `ideas/alternativas-cross-entropy.md` |
| 2026-11-24 | Perda de alinhamento entre o encoder de landmarks e o encoder de texto do T5 pré-treinado em Gloss2Text (complemento do pré-treino do decoder) | `ideas/pretreino-decoder-gloss2text.md`, seção 4.1 |
| 2026-11-22 | Extrator whole-body (Sapiens / RTMPose) convertido para o formato de 115 pontos | `ideas/extrator-whole-body-sapiens.md` |
| 2026-11-22 | Alinhamento contrastivo entre pose e texto (SignCLIP) | `ideas/alinhamento-contrastivo-pose-texto.md` |
| 2026-11-23 | Encoder em múltiplos fluxos (mãos × corpo + rosto) com fusão tardia e CTC por fluxo | `ideas/encoder-multifluxo-fusao-tardia.md` |

Quando uma ideia for implementada, ela ganha uma entrada na seção 1 e sai desta tabela.
