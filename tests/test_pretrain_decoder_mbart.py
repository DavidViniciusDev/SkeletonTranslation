#!/usr/bin/env python3
"""Testes do pretrain_decoder.py com mBART (fase 1: medir o teto).

Tudo offline: um mBART minúsculo criado do zero e um tokenizer local que imita
o formato do mBART-cc25 (``X </s> de_DE``, sem decoder_start na config).

Uso:
    python3 tests/test_pretrain_decoder_mbart.py
    (também compatível com: pytest tests/test_pretrain_decoder_mbart.py)
"""
import os
import sys
import tempfile

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from skeltrans.training.gloss2text import (MBART_DEFAULT_LANG, Gloss2TextCollate,  # noqa: E402
                                           Gloss2TextConfig, build_and_train,
                                           generation_overrides, load_tokenizer, model_family,
                                           resolve_langs, write_toy_corpus)


def _cfg(train, val, model_dir, out, **kw):
    base = dict(train_manifest=train, val_manifest=val, test_manifest=val, t5_name=model_dir,
                epochs=1, batch_size=4, warmup_steps=1, eval_beams=1, log_every=10_000,
                out_dir=out, device="cpu", seed=0)
    base.update(kw)
    return Gloss2TextConfig(**base)


def test_family_and_langs():
    with tempfile.TemporaryDirectory() as tmp:
        _, _, t5 = write_toy_corpus(tmp)
        _, _, mb = write_toy_corpus(tmp, family="mbart")
        assert model_family(t5) == "t5" and model_family(mb) == "mbart"
    assert resolve_langs("t5") == (None, None)
    assert resolve_langs("mbart") == (MBART_DEFAULT_LANG, MBART_DEFAULT_LANG)
    assert resolve_langs("mbart", "de_DE", "en_XX") == ("de_DE", "en_XX")
    try:
        resolve_langs("t5", tgt_lang="de_DE")
    except ValueError:
        return
    raise AssertionError("idioma com T5 deveria falhar")


def test_generation_overrides():
    with tempfile.TemporaryDirectory() as tmp:
        _, _, t5 = write_toy_corpus(tmp)
        _, _, mb = write_toy_corpus(tmp, family="mbart")
        assert generation_overrides(load_tokenizer(t5, "t5"), "t5") == {}
        tok = load_tokenizer(mb, "mbart", "de_DE", "de_DE")
        assert generation_overrides(tok, "mbart", "de_DE") == {"decoder_start_token_id": 3}
        try:
            generation_overrides(tok, "mbart", "xx_XX")
        except ValueError:
            pass
        else:
            raise AssertionError("idioma desconhecido deveria falhar")

    class MBart50TokenizerFast:          # só o nome da classe importa
        unk_token_id = 2

        @staticmethod
        def convert_tokens_to_ids(t):
            return 7

    assert generation_overrides(MBart50TokenizerFast(), "mbart", "de_DE") == \
        {"forced_bos_token_id": 7}


def test_mbart_labels_end_with_lang_code():
    with tempfile.TemporaryDirectory() as tmp:
        _, _, mb = write_toy_corpus(tmp, family="mbart")
        tok = load_tokenizer(mb, "mbart", "de_DE", "de_DE")
        batch = [(["MORGEN", "REGEN"], "morgen regnet es im norden")]
        for target_kw in (False, True):
            ids, _, labels, _, _ = Gloss2TextCollate(tok, 32, 32, target_kw=target_kw)(batch)
            assert ids[0, -2:].tolist() == [1, 3]                  # glosas ... </s> de_DE
            assert labels[0, -2:].tolist() == [1, 3]               # texto ... </s> de_DE


def test_mbart_learns_and_writes_teto():
    """O mBART minúsculo aprende o corpus: prova que treino (código de idioma
    deslocado para o início pelo próprio mBART) e geração (decoder_start =
    de_DE) estão coerentes."""
    torch.manual_seed(0)
    with tempfile.TemporaryDirectory() as tmp:
        tr, va, mb = write_toy_corpus(tmp, n_train=16, n_val=4, family="mbart")
        out = os.path.join(tmp, "out")
        s = build_and_train(_cfg(tr, va, mb, out, epochs=40, lr=3e-3, warmup_steps=5,
                                 label_smoothing=0.0, patience=0))
        assert s["family"] == "mbart"
        assert s["teto"]["BLEU-4"] > 80, s["teto"]
        import json
        rows = json.load(open(os.path.join(out, "teto.json"), encoding="utf-8"))["predictions"]
        assert not any("de_DE" in r["hyp"] for r in rows)          # código não vaza no texto


def test_freeze_embeddings():
    from transformers import AutoModelForSeq2SeqLM
    torch.manual_seed(0)
    with tempfile.TemporaryDirectory() as tmp:
        tr, va, mb = write_toy_corpus(tmp, family="mbart")
        before = AutoModelForSeq2SeqLM.from_pretrained(mb)
        out = os.path.join(tmp, "out")
        build_and_train(_cfg(tr, va, mb, out, epochs=2, lr=1e-2, test_manifest=None,
                             freeze_embeddings=True))
        after = AutoModelForSeq2SeqLM.from_pretrained(os.path.join(out, "best"))
        emb = "model.shared.weight"
        assert torch.equal(before.state_dict()[emb], after.state_dict()[emb])
        k = "model.decoder.layers.0.fc1.weight"
        assert not torch.equal(before.state_dict()[k], after.state_dict()[k])


def test_t5_rejects_lang_flags():
    with tempfile.TemporaryDirectory() as tmp:
        tr, va, t5 = write_toy_corpus(tmp)
        try:
            build_and_train(_cfg(tr, va, t5, os.path.join(tmp, "o"), tgt_lang="de_DE"))
        except ValueError as exc:
            assert "--src-lang/--tgt-lang" in str(exc)
            return
    raise AssertionError("--tgt-lang com T5 deveria falhar")


def test_slt_rejects_mbart_decoder():
    """slt_model.py ainda só aceita T5: um mBART no --t5 falha com mensagem clara."""
    from skeltrans.training.config import DataConfig, ModelConfig, TrainConfig
    from skeltrans.training.trainer import build_and_train as slt_build
    with tempfile.TemporaryDirectory() as tmp:
        _, _, mb = write_toy_corpus(tmp, family="mbart")
        try:
            slt_build(ModelConfig(t5_name=mb), DataConfig(), TrainConfig(device="cpu"))
        except ValueError as exc:
            assert "mBART" in str(exc)
            return
    raise AssertionError("mBART no SLT deveria falhar")


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"OK  {t.__name__}")
    print(f"\n{len(tests)} testes passaram")
