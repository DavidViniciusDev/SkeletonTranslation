#!/usr/bin/env python3
"""Testes do registro das perdas separadas (--log-loss-parts).

Tudo offline: gradientes com resposta conhecida, um SLTModel minúsculo e um
treino curto em dados sintéticos com tokenizer local.

Uso:
    python3 tests/test_loss_parts.py
    (também compatível com: pytest tests/test_loss_parts.py)
"""
import json
import math
import os
import sys
import tempfile

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from skeltrans.common.layout import INPUT_DIM  # noqa: E402
from skeltrans.training.loss_parts import LossPartsRecorder, grad_conflict  # noqa: E402


# --------------------------------------------------------------------------- #
# grad_conflict: gradientes com resposta conhecida
# --------------------------------------------------------------------------- #
def test_grad_conflict_known_answer():
    w = torch.nn.Parameter(torch.tensor([1.0, 2.0, 3.0]))
    a, b = torch.tensor([1.0, 0.0, 0.0]), torch.tensor([-1.0, 1.0, 0.0])
    ce, ctc = (w * a).sum(), (w * b).sum()            # gradientes = a e b
    d = grad_conflict([w], ce, ctc)
    assert math.isclose(d["grad_enc_ce"], 1.0)
    assert math.isclose(d["grad_enc_ctc"], math.sqrt(2))
    assert math.isclose(d["cos_ce_ctc"], -1 / math.sqrt(2), rel_tol=1e-6)   # competem
    assert w.grad is None                             # não escreve nos .grad


def test_grad_conflict_cooperate_and_no_ctc():
    w = torch.nn.Parameter(torch.ones(4))
    d = grad_conflict([w], (2 * w).sum(), (3 * w).sum())
    assert math.isclose(d["cos_ce_ctc"], 1.0, rel_tol=1e-6)                 # cooperam
    d = grad_conflict([w], (2 * w).sum(), None)
    assert set(d) == {"grad_enc_ce"} and math.isclose(d["grad_enc_ce"], 4.0)


def test_grad_conflict_keeps_graph_for_backward():
    w = torch.nn.Parameter(torch.tensor([1.0, -1.0]))
    ce, ctc = (w ** 2).sum(), (3 * w).sum()
    grad_conflict([w], ce, ctc)
    (ce + ctc).backward()                             # o backward normal ainda funciona
    assert torch.allclose(w.grad, torch.tensor([2.0 + 3, -2.0 + 3]))


# --------------------------------------------------------------------------- #
# SLTModel: parcelas da perda
# --------------------------------------------------------------------------- #
def _slt(use_ctc=True):
    from transformers import T5Config, T5ForConditionalGeneration
    from skeltrans.training.models import SLTModel
    torch.manual_seed(0)
    cfg = T5Config(vocab_size=40, d_model=16, d_ff=32, num_layers=1, num_decoder_layers=1,
                   num_heads=2, d_kv=8, decoder_start_token_id=0, pad_token_id=0, eos_token_id=1)
    return SLTModel(T5ForConditionalGeneration(cfg), d_model=16, nhead=2, num_layers=1,
                    use_ctc=use_ctc, gloss_vocab_size=9 if use_ctc else 0, ds_steps=1)


def _batch():
    g = torch.Generator().manual_seed(1)
    feats = torch.randn(2, 24, INPUT_DIM, generator=g)
    mask = torch.zeros(2, 24, dtype=torch.bool)
    labels = torch.randint(2, 40, (2, 5), generator=g)
    gloss = torch.tensor([[1, 2, 3], [4, 5, 0]])
    glen = torch.tensor([3, 2])
    return feats, mask, labels, gloss, glen


def test_model_parts_sum_to_total():
    m = _slt().eval()
    feats, mask, labels, gloss, glen = _batch()
    with torch.no_grad():
        loss, _ = m(feats, mask, labels, gloss_targets=gloss, gloss_lengths=glen, ctc_weight=0.7)
    p = m.last_loss_parts
    assert torch.equal(p["total"], loss)
    assert torch.allclose(p["ce"] + p["ctc"], loss)
    with torch.no_grad():
        m(feats, mask, labels, gloss_targets=gloss, gloss_lengths=glen, ctc_weight=1.4)
    assert torch.allclose(m.last_loss_parts["ctc"], 2 * p["ctc"], rtol=1e-5)   # já com o peso


def test_model_parts_without_ctc_and_with_smoothing():
    m = _slt(use_ctc=False).eval()
    feats, mask, labels, _, _ = _batch()
    with torch.no_grad():
        base, _ = m(feats, mask, labels)
        assert m.last_loss_parts["ctc"] is None
        assert torch.equal(m.last_loss_parts["ce"], base)
        ls, _ = m(feats, mask, labels, label_smoothing=0.1)
    assert torch.equal(m.last_loss_parts["ce"], ls) and not torch.equal(ls, base)


# --------------------------------------------------------------------------- #
# Recorder
# --------------------------------------------------------------------------- #
def test_recorder_rows():
    r = LossPartsRecorder()
    r.add({"ce": 2.0, "ctc": 1.0, "total": 3.0})
    r.add({"ce": 4.0, "ctc": None, "total": 4.0, "grad_enc_ce": 0.5, "cos_ce_ctc": -0.2})
    row = r.epoch_row(3, val_loss=2.5, metrics={"BLEU-4": 18.2})
    assert row["tipo"] == "epoca" and row["epoca"] == 3
    assert row["ce"] == 3.0 and row["ctc"] == 1.0 and row["total"] == 3.5
    assert row["grad_enc_ce"] == 0.5 and row["cos_ce_ctc"] == -0.2
    assert row["passos_diagnostico"] == 1
    assert row["val_loss"] == 2.5 and row["BLEU-4"] == 18.2
    s = r.step_row(3, 10, 230, {"ce": 1.0, "ctc": 0.5, "total": 1.5}, {"grad_enc_ce": 0.3})
    assert s["tipo"] == "passo" and s["passo_global"] == 230 and s["grad_enc_ce"] == 0.3
    r.reset()
    assert "ce" not in r.epoch_row(4)


# --------------------------------------------------------------------------- #
# Integração: Trainer.fit grava um único arquivo e não muda o treino
# --------------------------------------------------------------------------- #
def _corpus(tmp):
    from skeltrans.training.gloss2text import toy_tokenizer
    rng = np.random.default_rng(0)
    frases = ["morgen regnet es", "heute scheint die sonne", "der wind wird stark"]
    for split, n in (("train", 8), ("val", 4)):
        items = []
        for i in range(n):
            p = os.path.join(tmp, f"{split}{i}.npy")
            np.save(p, rng.standard_normal((int(rng.integers(30, 50)), 115, 9)).astype(np.float32))
            items.append({"features": p, "text": frases[i % 3],
                          "tokens": frases[i % 3].upper().split()})
        with open(os.path.join(tmp, f"{split}.json"), "w", encoding="utf-8") as f:
            json.dump(items, f)
    words = [w for s in frases for w in s.split()]
    return toy_tokenizer(words, os.path.join(tmp, "tok"))


def _fit(tmp, tok, out, **train_kw):
    from torch.utils.data import DataLoader
    from transformers import T5Config, T5ForConditionalGeneration
    from skeltrans.training.config import TrainConfig
    from skeltrans.training.data import LandmarkTextDataset, make_collate
    from skeltrans.training.evaluate import make_eval_collate
    from skeltrans.training.gloss_vocab import GlossVocab
    from skeltrans.training.models import SLTModel
    from skeltrans.training.trainer import Trainer

    torch.manual_seed(0)
    gv = GlossVocab.build_from_manifest(os.path.join(tmp, "train.json"))
    t5 = T5ForConditionalGeneration(T5Config(
        vocab_size=len(tok), d_model=16, d_ff=32, num_layers=1, num_decoder_layers=1,
        num_heads=2, d_kv=8, decoder_start_token_id=0, pad_token_id=0, eos_token_id=1))
    model = SLTModel(t5, d_model=16, nhead=2, num_layers=1, ds_steps=1, use_ctc=True,
                     gloss_vocab_size=len(gv))
    tr = LandmarkTextDataset(os.path.join(tmp, "train.json"), return_gloss=True)
    va = LandmarkTextDataset(os.path.join(tmp, "val.json"))
    dl = DataLoader(tr, batch_size=2, shuffle=False, collate_fn=make_collate(tok, 16, gv))
    vdl = DataLoader(va, batch_size=2, shuffle=False, collate_fn=make_collate(tok, 16))
    edl = DataLoader(va, batch_size=2, shuffle=False, collate_fn=make_eval_collate())
    cfg = TrainConfig(epochs=2, lr=1e-3, warmup_steps=1, log_every=1000, out_dir=out,
                      device="cpu", ctc_weight=0.5, eval_every=1, eval_beams=1, **train_kw)
    Trainer(model, tok, cfg, torch.device("cpu"), meta={}).fit(dl, vdl, edl)
    return model


def test_fit_writes_single_file_and_keeps_training_identical():
    torch.use_deterministic_algorithms(True)
    with tempfile.TemporaryDirectory() as tmp:
        tok = _corpus(tmp)
        off = _fit(tmp, tok, os.path.join(tmp, "off"))
        on = _fit(tmp, tok, os.path.join(tmp, "on"), log_loss_parts=2)
        assert not os.path.exists(os.path.join(tmp, "off", "loss_history.jsonl"))
        for k, v in off.state_dict().items():                # treino idêntico
            assert torch.equal(v, on.state_dict()[k]), k
        rows = [json.loads(l) for l in open(os.path.join(tmp, "on", "loss_history.jsonl"))]
    steps = [r for r in rows if r["tipo"] == "passo"]
    epochs = [r for r in rows if r["tipo"] == "epoca"]
    assert len(steps) == 4 and [r["passo_global"] for r in steps] == [2, 4, 6, 8]  # 4 passos/época
    assert all({"ce", "ctc", "grad_enc_ce", "grad_enc_ctc", "cos_ce_ctc"} <= set(r) for r in steps)
    assert [r["epoca"] for r in epochs] == [1, 2]
    for r in epochs:
        assert {"ce", "ctc", "total", "grad_enc_ce", "cos_ce_ctc", "val_loss", "BLEU-4"} <= set(r)
        assert math.isclose(r["ce"] + r["ctc"], r["total"], rel_tol=1e-4)
        assert -1.0 <= r["cos_ce_ctc"] <= 1.0


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"OK  {t.__name__}")
    print(f"\n{len(tests)} testes passaram")
