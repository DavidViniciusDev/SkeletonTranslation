# Diagnóstico das perdas separadas (`--log-loss-parts`)

O treino otimiza a soma `L = CE + λ · CTC`. O decoder só recebe gradiente da
CE, mas o **encoder recebe das duas**: da CTC diretamente e da CE pela
cross-attention. Se as duas puxam o encoder para lados diferentes, elas
competem, e uma delas sai perdendo.

`--log-loss-parts N` **só registra**: o treino é bit a bit idêntico com e sem a
flag (verificado nos testes, inclusive com `--grad-checkpoint`). O código fica
em [`skeltrans/training/loss_parts.py`](../skeltrans/training/loss_parts.py).

## Uso

Acrescente a flag a qualquer treino:

```bash
python3 slt_model.py ... --log-loss-parts 50
```

Tudo vai para **um arquivo só**: `<out-dir>/loss_history.jsonl`.

## O arquivo

Cada linha é um JSON, com um campo `tipo`:

**`"tipo": "passo"`**, a cada N passos:

```json
{"tipo": "passo", "epoca": 12, "passo": 50, "passo_global": 2492,
 "ce": 2.31, "ctc": 1.84, "total": 4.15,
 "grad_enc_ce": 0.42, "grad_enc_ctc": 0.97, "cos_ce_ctc": -0.18}
```

**`"tipo": "epoca"`**, no fim de cada época, com as médias e a validação:

```json
{"tipo": "epoca", "epoca": 12, "ce": 2.28, "ctc": 1.80, "total": 4.08,
 "grad_enc_ce": 0.40, "grad_enc_ctc": 0.95, "cos_ce_ctc": -0.15, "passos_diagnostico": 4,
 "val_loss": 2.71, "BLEU-1": 41.2, "BLEU-4": 18.9, "METEOR": 37.5}
```

| Campo | O que é |
|---|---|
| `ce` | a perda de tradução **do treino** (com o label smoothing, se ligado) |
| `ctc` | a perda de glosas **já multiplicada** pelo `--ctc-weight`, como entra na soma |
| `total` | `ce + ctc`, a perda otimizada |
| `grad_enc_ce` | norma do gradiente que a CE manda para o encoder |
| `grad_enc_ctc` | norma do gradiente que a CTC manda para o encoder |
| `cos_ce_ctc` | cosseno entre os dois gradientes |
| `val_loss`, `BLEU-*`, `METEOR` | a validação da época (as métricas só nas épocas avaliadas pelo `--eval-every`) |

Os gradientes são **brutos**: medidos antes do clipping (`--grad-clip`) e do
otimizador, sobre todos os pesos do encoder de landmarks (não o head CTC nem
o decoder). O `eval_history.jsonl` continua existindo, igual, porque o
`tools/average_checkpoints.py --best` lê dele.

## Como ler

| O que aparece | Leitura | O que fazer |
|---|---|---|
| `cos_ce_ctc` > 0 de forma consistente | as perdas **cooperam** no encoder | separar as perdas não deve ajudar |
| `cos_ce_ctc` < 0 de forma consistente | as perdas **competem** | testar um peso menor da CE no encoder, ou treinar em fases |
| `cos_ce_ctc` ≈ 0 | os objetivos são quase independentes | cada perda ajusta direções diferentes do encoder |
| `grad_enc_ctc` muito maior que `grad_enc_ce` (ex.: 5×) | a CTC **domina** o encoder | o encoder é moldado quase só pelo reconhecimento; testar um `--ctc-weight` menor |
| `ce` cai e o `BLEU-4` da mesma linha não acompanha | a tradução melhora no treino, mas não generaliza | regularização (label smoothing, dropout) |

Olhe a **tendência ao longo das épocas**, não um passo isolado: o cosseno de um
passo varia bastante de lote para lote. As médias das linhas de época já
suavizam isso.

## Custo

- **Perdas separadas:** custo praticamente nulo (todo passo).
- **Diagnóstico de gradiente:** dois backwards extras sobre o encoder nos
  passos de diagnóstico. Com `N = 50`, o treino fica poucos por cento mais
  lento. Valores pequenos de `N` só servem para testes.
- **DDP (várias GPUs):** o diagnóstico de gradiente fica desligado, porque
  o backward extra correria fora da sincronização entre os processos. As
  perdas separadas continuam registradas (as do processo 0).

## Testes

```bash
python3 tests/test_loss_parts.py
```

Cobre: gradientes com resposta conhecida (cooperação, competição, sem CTC),
nada escrito nos `.grad` dos pesos, o grafo mantido para o backward normal, as
parcelas da perda no modelo (`ce + ctc = total`, já com o peso), as linhas do
arquivo e um treino com e sem a flag com **pesos idênticos**.
