"""Registro das perdas separadas e do gradiente de cada uma no encoder.

Com ``--log-loss-parts N``, o treino grava em ``<out-dir>/loss_history.jsonl``
(um arquivo só, para a análise inteira) dois tipos de linha:

- ``"tipo": "passo"`` (a cada N passos): CE, CTC e total do passo e, fora do
  DDP, o diagnóstico de gradiente no encoder;
- ``"tipo": "epoca"`` (fim de cada época): as médias da época e, quando houve
  avaliação, a ``val_loss`` e as métricas da validação.

O diagnóstico de gradiente responde se as duas perdas cooperam ou competem no
encoder (a única parte que recebe gradiente das duas):

- ``grad_enc_ce``: norma L2 do gradiente que a CE manda para o encoder;
- ``grad_enc_ctc``: idem para a CTC, já multiplicada pelo ``--ctc-weight``;
- ``cos_ce_ctc``: cosseno entre os dois (> 0 cooperam, < 0 competem).

São gradientes brutos, antes do clipping e do otimizador. O cálculo usa
``torch.autograd.grad``, que não escreve nos ``.grad`` dos pesos: o passo de
otimização seguinte é exatamente o mesmo de um treino sem a flag.
"""

import math

import torch


def grad_conflict(params, ce, ctc):
    """Normas e cosseno dos gradientes de ``ce`` e ``ctc`` em ``params``.

    ``ctc`` pode ser None (treino sem CTC): só a norma da CE é medida. O grafo
    é mantido (``retain_graph``) para o backward normal que vem depois.
    """
    params = [p for p in params if p.requires_grad]
    g_ce = torch.autograd.grad(ce, params, retain_graph=True, allow_unused=True)
    sq_ce = sum(float(g.float().pow(2).sum()) for g in g_ce if g is not None)
    out = {"grad_enc_ce": math.sqrt(sq_ce)}
    if ctc is None:
        return out
    g_ctc = torch.autograd.grad(ctc, params, retain_graph=True, allow_unused=True)
    sq_ctc = dot = 0.0
    for a, b in zip(g_ce, g_ctc):
        if b is None:
            continue
        sq_ctc += float(b.float().pow(2).sum())
        if a is not None:
            dot += float((a.float() * b.float()).sum())
    n_ctc = math.sqrt(sq_ctc)
    out["grad_enc_ctc"] = n_ctc
    den = out["grad_enc_ce"] * n_ctc
    out["cos_ce_ctc"] = dot / den if den > 0 else None
    return out


class LossPartsRecorder:
    """Acumula CE/CTC/total por passo e o diagnóstico de gradiente, e monta as
    linhas do ``loss_history.jsonl``."""

    PART_KEYS = ("ce", "ctc", "total")
    GRAD_KEYS = ("grad_enc_ce", "grad_enc_ctc", "cos_ce_ctc")

    def __init__(self):
        self.reset()

    def reset(self):
        self._sums = {k: 0.0 for k in self.PART_KEYS + self.GRAD_KEYS}
        self._counts = {k: 0 for k in self.PART_KEYS + self.GRAD_KEYS}

    def add(self, values):
        """Soma os valores de um passo (chaves ausentes ou None são ignoradas)."""
        for k, v in values.items():
            if k in self._sums and v is not None:
                self._sums[k] += float(v)
                self._counts[k] += 1

    def step_row(self, epoch, step, global_step, parts, diag=None):
        row = {"tipo": "passo", "epoca": epoch, "passo": step, "passo_global": global_step}
        row.update({k: _r(parts.get(k)) for k in self.PART_KEYS})
        if diag:
            row.update({k: _r(diag.get(k)) for k in self.GRAD_KEYS})
        return row

    def epoch_row(self, epoch, val_loss=None, metrics=None):
        row = {"tipo": "epoca", "epoca": epoch}
        for k in self.PART_KEYS + self.GRAD_KEYS:
            if self._counts[k]:
                row[k] = _r(self._sums[k] / self._counts[k])
        if self._counts["grad_enc_ce"]:
            row["passos_diagnostico"] = self._counts["grad_enc_ce"]
        if val_loss is not None:
            row["val_loss"] = _r(val_loss)
        if metrics:
            row.update({k: _r(v) for k, v in metrics.items()})
        return row


def _r(v, nd=6):
    return None if v is None else round(float(v), nd)
