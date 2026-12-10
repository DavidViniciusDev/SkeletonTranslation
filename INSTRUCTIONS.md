# INSTRUCTIONS — Como usar o SkeletonTranslation

Guia prático de ponta a ponta: do vídeo bruto em Libras à tradução em português.
O projeto tem **duas etapas** independentes:

1. **Extração** (`skeltrans.extraction`) — transforma o corpus e os vídeos em
   *features* de frase prontas para treino.
2. **Treino/Modelo** (`skeltrans.training`) — treina o Encoder-Decoder
   (LandmarkEncoder + PTT5) que traduz as features em texto.

> Para a visão geral da arquitetura de pastas, veja [STRUCTURE.md](STRUCTURE.md).

---

## 1. Pré-requisitos

- **Python 3.10+** (testado em 3.12).
- Dependências: `torch`, `transformers`, `mediapipe`, `opencv-python`,
  `numpy`, `scipy`.

### Ambiente

Todos os comandos assumem que você está **na raiz do projeto**
(`Doutorado/SkeletonTranslation/`), pois é lá que vive o pacote `skeltrans/` e a
árvore `data/`.

```bash
cd Doutorado/SkeletonTranslation

# criar um ambiente virtual (recomendado)
python3 -m venv .venv
source .venv/bin/activate
pip install torch transformers mediapipe opencv-python numpy scipy
```

> Já existe um `.venv` pronto na pasta irmã `../SkeLTrans/.venv`. Se quiser
> reaproveitá-lo sem instalar nada, use o interpretador dele diretamente:
> `../SkeLTrans/.venv/bin/python -m skeltrans.extraction.pipeline ...`

### GPU / CPU

Se a GPU estiver ocupada ou incompatível, force CPU:

```bash
# no treino / smoke-test:
python3 slt_model.py --smoke-test --device cpu

# para esconder a GPU de qualquer passo:
CUDA_VISIBLE_DEVICES="" python3 slt_model.py --smoke-test
```

Se a GPU tiver **pouca memória**, ative as otimizações opcionais com
`--low-vram` (offload do encoder ocioso do T5, bfloat16 e AdamW 8-bit) —
disponível no treino, na inferência e na avaliação. Desligado por padrão.
Detalhes em [`LOW_VRAM.md`](LOW_VRAM.md).

Com **mais de uma GPU**, treine com DDP trocando só o lançador
(`torchrun --nproc_per_node=2 slt_model.py ...` — mesmos argumentos);
`python3` continua treinando em 1 GPU. Detalhes em [`MULTI_GPU.md`](MULTI_GPU.md).

---

## 2. Layout dos dados (`data/`)

```
data/
├── raw/        entradas + landmarks extraídos
│   ├── pt_br2libras_gloss.csv            corpus texto→glosa (fonte)
│   ├── pt_br2libras_gloss.json           idem, em JSON
│   ├── videos_words_by_word.json         vocabulário de vídeos do V-LIBRASIL
│   └── landmarks_115/                    .npy (T,115,3) por sinal (saída do s3)
├── interim/    intermediários gerados
│   ├── libras_gloss_vocab.txt
│   ├── pt_br2libras_gloss_in_vocab.json
│   ├── pt_br2libras_gloss_sentence_videos.json
│   └── train.json · val.json             (splits, se gerados aqui)
└── features/   features finais
    ├── landmarks_115_norm9/              .npy (T,115,9) normalizados (s4)
    └── sentence_features/                features de frase + manifest.json (s5)
```

Os caminhos default vivem em [`skeltrans/extraction/config.py`](skeltrans/extraction/config.py)
(`DATA_ROOT` + dataclass `Paths`). Para outro layout, edite `DATA_ROOT` ou passe
os caminhos por CLI em cada passo.

---

## 3. Etapa 1 — Extração

### 3.1 Rodar o pipeline inteiro (um comando)

```bash
python -m skeltrans.extraction.pipeline
```

Executa, em ordem: **s1a → s1b → s2 → s3 → s4 → s5**. Cada passo roda em seu
próprio processo (isolando o multiprocessing do MediaPipe/normalização) e o
pipeline para no primeiro erro.

### 3.2 Controlar o trecho executado

```bash
python -m skeltrans.extraction.pipeline --list           # lista os passos e sai
python -m skeltrans.extraction.pipeline --dry-run         # mostra os comandos, sem executar
python -m skeltrans.extraction.pipeline --from s3         # do s3 até o fim
python -m skeltrans.extraction.pipeline --to s2           # do início até o s2
python -m skeltrans.extraction.pipeline --from s3 --to s4 # apenas s3 e s4
python -m skeltrans.extraction.pipeline --only s4         # somente um passo

# passar argumentos a UM passo (só com --only), após ' -- ':
python -m skeltrans.extraction.pipeline --only s3 -- --workers 8 --limit 100
```

### 3.3 Os passos, um a um

Cada passo também roda isolado — pelo **shim** na raiz (`python3 <nome>.py`) ou
por **módulo** (`python -m skeltrans.extraction.steps.<passo>`). Os defaults já
apontam para `data/`.

| # | Shim | Entrada → Saída | Principais opções |
|---|------|-----------------|-------------------|
| s1a | `build_vocab.py` | `raw/*.csv` → `interim/…vocab.txt` | `--csv --out` |
| s1b | `filter_sentences_by_vocab.py` | glosas + vocab → `interim/…in_vocab.json` | `--gloss-json --vocab-json --out` |
| s2  | `build_sentence_videos.py` | in_vocab → `interim/…sentence_videos.json` | `--gloss-json --vocab-json --out` |
| s3  | `extract_landmarks.py` | vídeos `.mp4` **ou** diretórios de frames → `raw/landmarks_115/*.npy` | `--workers --limit --video --overwrite --with-visibility` |
| s4  | `normalize_landmarks.py` | landmarks → `features/landmarks_115_norm9/` | `--workers --origin --file --overwrite` |
| s5  | `build_sentence_features.py` | vídeos+landmarks → `features/sentence_features/` + manifesto | `--limit --transition-frames --interp-mode --feature-mode --variants --anchor --origin` |

Exemplos úteis:

```bash
# s3: reprocessar um único vídeo (útil p/ depurar), 4 processos
python3 extract_landmarks.py --video /libras/v-librasil/videos_words_augmentation/0-casa.mp4 --workers 4

# s3: extrair de um diretório de frames (ex.: PHOENIX-2014T) em vez de um vídeo
python3 extract_landmarks.py --video /dados/phoenix/features/fullFrame-210x260px/train/01April_2010_Thursday_heute_default-0/ --workers 4

# s4: normalizar tudo com origem no nariz em vez dos ombros
python3 normalize_landmarks.py --origin nose

# s5: gerar só as 20 primeiras sentenças, colagem "seca" (ablation, sem interpolação)
python3 build_sentence_features.py --limit 20 --interp-mode none
```

> **Dica de retomada (resume):** s3, s4 e s5 pulam arquivos que já existem na
> saída. Use `--overwrite` para reprocessar.

### 3.4 Saída da extração

Ao fim do s5 você terá, em `data/features/sentence_features/`:
- um `.npy` por sentença/variante (a sequência contínua de features),
- `manifest.json` (mapa feature → texto-alvo + metadados),
- `manifest.csv` e `manifest.stats.json`.

O `manifest.json` é a entrada do treino.

---

## 4. Dividir em treino / validação / teste

`split_manifest.py` faz um split **signer-independent** (intérprete held-out):

```bash
python3 split_manifest.py \
    --manifest data/features/sentence_features/manifest.json \
    --out-dir data/interim \
    --train-interpreters 0,1 --test-interpreters 2 \
    --val-ratio 0.1 --seed 42
```

- **train.json** — intérpretes de treino, *todas* as augmentations.
- **val.json** — intérpretes de treino, só a base (`none`); separado do treino por `sentence_id`.
- **test.json** — intérprete(s) de teste, só a base; nunca visto no treino.
- `--test-exclude-train-sentences` torna o teste disjunto também em texto.

---

## 5. Etapa 2 — Treino do modelo

### 5.1 Validar a arquitetura (sem dados, sem download)

```bash
python3 slt_model.py --smoke-test --device cpu
```

Monta um T5 minúsculo e roda forward/backward/generate com dados aleatórios.
Serve para conferir a instalação e a integração encoder↔decoder em segundos.

### 5.2 Treino real

```bash
python3 slt_model.py \
    --train-manifest data/interim/train.json \
    --val-manifest   data/interim/val.json \
    --epochs 30 --batch-size 8 --lr 3e-5 \
    --out-dir checkpoints
```

Salva `checkpoints/epochN.pt` a cada época e `checkpoints/best.pt` quando o
critério de seleção melhora (por padrão a perda de validação; ver
`--select-by` abaixo), junto com o tokenizer.

No início do treino, grava também `checkpoints/training_config.json` com toda a
configuração usada: `config` (modelo, dados e treino, as mesmas dataclasses
gravadas nos `.pt`) e `run` (comando executado, data/hora, commit do git e se
havia alterações não commitadas, versões de Python/torch/transformers, GPU,
número de parâmetros, precisão, otimizador, passos por época, total de passos e
tamanho dos conjuntos). Se algo falhar ao gravar esse arquivo, o treino só
imprime um aviso e continua.

### 5.3 Opções principais do treino

| Grupo | Flags |
|-------|-------|
| Dados | `--train-manifest --val-manifest --features-dir --max-text-len` |
| Modelo | `--t5 --d-model --nhead --num-layers --dropout --encoder-type` (ver [ENCODER_PARTS.md](ENCODER_PARTS.md) e [ENCODER_GCN.md](ENCODER_GCN.md)) |
| Eixo temporal | `--temporal-mode --concept-layers --concept-queries --concept-boundaries --concept-greedy-prob` (ver [docs/encoders/concept.md](docs/encoders/concept.md)) |
| Otimização | `--epochs --batch-size --lr --encoder-lr --warmup-steps --grad-clip --label-smoothing` |
| Reprodutibilidade | `--seed` |
| Diagnóstico | `--log-loss-parts N`: CE e CTC separadas e o gradiente de cada uma no encoder, em `loss_history.jsonl` (só registra; ver [docs/diagnostico-perdas.md](docs/diagnostico-perdas.md)) |
| Execução | `--num-workers --log-every --out-dir --device` |
| Monitoramento | `--eval-every --eval-beams --eval-max-samples` |
| Seleção e parada | `--select-by --patience --min-delta` |
| Entrada | `--extra-features --input-norm` (ver [EXTRA_FEATURES.md](EXTRA_FEATURES.md)) |
| Augmentation (só treino) | `--aug-speed --aug-spatial --aug-noise --aug-flip` (ver [AUGMENTATION.md](AUGMENTATION.md)) |
| Encoder pré-treinado | `--init-encoder <encoder.pt>`, gerado por `pretrain_encoder.py` (ver [docs/encoders/pretrain.md](docs/encoders/pretrain.md)) |
| Decoder pré-treinado | `--t5 <pasta best/>`, gerada por `pretrain_decoder.py` (Gloss2Text; ver [docs/decoder/gloss2text.md](docs/decoder/gloss2text.md)) |

Todos os comandos de treino, módulo a módulo, estão em
[docs/comandos-treinamento.md](docs/comandos-treinamento.md).

**Label smoothing (`--label-smoothing`):** em vez de exigir 100% de
probabilidade no token certo, o alvo reparte um pouco (ex.: `0.1`) entre os
demais tokens. Reduz o excesso de confiança do decoder num corpus pequeno e é
padrão em tradução de sinais. Vale só no treino: a `val_loss` continua sendo a
cross-entropy pura, comparável entre execuções. Padrão: `0` (desligado).

**Semente (`--seed N`):** fixa random/numpy/torch e a ordem dos lotes. Na CPU,
duas execuções com a mesma semente dão pesos idênticos; na GPU ficam muito
próximas, mas não bit a bit, porque algumas operações CUDA (como o backward do
CTC) não são determinísticas. Use 2–3 sementes nas configurações finais para
reportar média e desvio. Sem a flag, nada muda.

**Depois do treino**, sem retreinar: média de checkpoints
(`tools/average_checkpoints.py`) e ajuste da decodificação na validação
(`tools/tune_decoding.py`). Ver [EVALUATION.md](EVALUATION.md), seção 7.

**Learning rate separado (`--encoder-lr`):** o encoder de landmarks começa do
zero, e o decoder T5 já vem pré-treinado. Com `--encoder-lr`, o encoder (e o
head CTC) usa esse lr, e o decoder fica com `--lr`; por exemplo,
`--lr 5e-5 --encoder-lr 5e-4`. O warmup e o decaimento linear valem para os
dois, na mesma proporção. Sem a flag, um lr só vale para tudo, como antes. Os
dois lrs aparecem no log de cada passo (`lr ... enc_lr ...`) e em
`run.param_groups` no `training_config.json`.

**Métricas durante o treino (`--eval-every N`):** a cada N épocas (e na última)
o modelo gera traduções para o conjunto de **validação** (`--val-manifest`) e
imprime BLEU-1..4 e METEOR, gravando o histórico em
`<out-dir>/eval_history.jsonl`. Por padrão é só monitoramento: `best.pt` e o
early stopping continuam por `val_loss`. O padrão é greedy (`--eval-beams 1`),
mais rápido e um pouco abaixo do `evaluate_slt.py` (beam 4). O conjunto de
**teste** nunca entra aqui; ele fica para a avaliação final
([EVALUATION.md](EVALUATION.md)).

**Critério de seleção e parada (`--select-by`):** define o que escolhe o
`best.pt` e o que conta como "melhora" para o early stopping.

| `--select-by` | Sentido | Exige |
|---|---|---|
| `val_loss` (padrão) | menor é melhor | `--val-manifest` |
| `bleu1` · `bleu2` · `bleu3` · `bleu4` · `meteor` | maior é melhor | `--val-manifest` e `--eval-every N` |

Com uma métrica:

- o `best.pt` é a época com a maior métrica no dev, e o checkpoint de menor
  `val_loss` continua sendo salvo, em `best_loss.pt`, para comparar os dois
  critérios no mesmo treino;
- `--patience` conta **épocas** desde a melhor avaliação (com `--eval-every 2
  --patience 20`, o treino para depois de 10 avaliações seguidas sem melhora);
- `--min-delta` passa a ser em pontos da métrica (ex.: `0.1` de BLEU-4);
- a métrica é medida com `--eval-beams` (padrão greedy). Para uma seleção mais
  fiel ao `evaluate_slt.py`, use `--eval-beams 4`, ao custo de avaliações mais
  lentas.

```bash
python3 slt_model.py ... --eval-every 2 --select-by bleu4 --patience 20
```

Veja a ajuda completa (com explicação de cada flag):

```bash
python3 slt_model.py --help
```

> **`--features-dir`**: se o `manifest.json` e os `.npy` estiverem em pastas
> diferentes, aponte aqui a pasta dos `.npy` (cada feature é buscada por
> *basename*).

---

## 6. Estatísticas e testes

```bash
# estatísticas do corpus (nº de sentenças, vocabulário, durações, ...)
python3 dataset_stats.py                       # usa data/interim/…sentence_videos.json
python3 dataset_stats.py outro_arquivo.json

# teste de regressão da normalização (compara com a referência em ../SkeLTrans/)
python3 tests/test_geometry_regression.py
```

---

## 7. Fluxo completo, do zero (resumo)

```bash
cd Doutorado/SkeletonTranslation
source .venv/bin/activate                       # ou use ../SkeLTrans/.venv

# 1) extração completa (texto → features de frase)
python -m skeltrans.extraction.pipeline

# 2) split em train/val/test
python3 split_manifest.py --out-dir data/interim \
    --train-interpreters 0,1 --test-interpreters 2

# 3) treino
python3 slt_model.py \
    --train-manifest data/interim/train.json \
    --val-manifest   data/interim/val.json \
    --epochs 30 --out-dir checkpoints
```

---

## 8. Problemas comuns

| Sintoma | Causa provável / solução |
|---------|--------------------------|
| `CUDA error: out of memory` no smoke-test | GPU ocupada → use `--device cpu` ou `CUDA_VISIBLE_DEVICES=""`. |
| `ModuleNotFoundError: skeltrans` | Rode a partir da **raiz** do projeto (onde está a pasta `skeltrans/`). |
| Passo não encontra o arquivo de entrada | Confira se os dados estão em `data/` (ver seção 2) ou passe o caminho por CLI. |
| `mediapipe nao instalado` no s3 | `pip install mediapipe opencv-python`. |
| s3/s4/s5 "pulando" tudo | Saída já existe → use `--overwrite` para reprocessar. |
| Warning de *compute capability* do PyTorch | GPU antiga não suportada pelo build do torch; rode em CPU. |
