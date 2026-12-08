#!/usr/bin/env python3
"""Testes dos grupos de features extras H (cabeça), I (movimento das mãos) e
J (relação entre as mãos e contato).

Geometria construída à mão (posições sintéticas), para conferir o que cada
coluna significa; não exige a base nem download de pesos.

Uso:
    python3 tests/test_extra_features_hij.py
    (também compatível com: pytest tests/test_extra_features_hij.py)
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from skeltrans.common.geometry import normalize_array  # noqa: E402
from skeltrans.common.layout import INPUT_DIM, LEFT_HAND, NOSE, POSE, RIGHT_HAND  # noqa: E402
from skeltrans.training.data.features import (GROUP_DIMS, build_input,  # noqa: E402
                                              compute_extra, feature_dim)

AF = "A,B,C,D,E,F"
AJ = "A,B,C,D,E,F,H,I,J"
L_EYE, R_EYE, L_EAR, R_EAR = 2, 5, 7, 8          # índices da pose (MediaPipe)


def _base(T=20, seed=0):
    """Posições aleatórias (T,115,3), todas presentes (nenhum ponto em 0)."""
    return np.random.default_rng(seed).uniform(0.3, 0.7, (T, 115, 3))


def _set_head(pts, center=(0.5, 0.3, 0.1), nose_dx=0.0, nose_dy=0.03, roll=0.0):
    """Olhos a ±0,05 e orelhas a ±0,1 do centro; nariz deslocado de (dx, dy)."""
    c = np.array(center)
    axis = np.array([np.cos(roll), np.sin(roll), 0.0])
    pts[:, POSE.start + L_EYE] = c + 0.05 * axis
    pts[:, POSE.start + R_EYE] = c - 0.05 * axis
    pts[:, POSE.start + L_EAR] = c + 0.10 * axis
    pts[:, POSE.start + R_EAR] = c - 0.10 * axis
    pts[:, POSE.start + NOSE] = c + np.array([nose_dx, nose_dy, 0.0])
    return pts


def _flat_hand(origin):
    """Mão (21,3) no plano XY a partir do punho em `origin` (normal da palma = eixo Z)."""
    h = np.zeros((21, 3))
    for i in range(1, 21):
        finger, joint = divmod(i - 1, 4)
        h[i] = [-0.04 + 0.02 * finger, 0.04 + 0.02 * joint, 0.0]
    return h + np.asarray(origin)


def _rot_y(v, a):
    c, s = np.cos(a), np.sin(a)
    return v @ np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])


# --------------------------------------------------------------------------- #
# Compatibilidade
# --------------------------------------------------------------------------- #

def test_dims_and_af_columns_unchanged():
    x = normalize_array(_base(30))
    for g in "HIJ":
        assert compute_extra(x, g).shape == (30, GROUP_DIMS[g])
    assert feature_dim(AJ) == INPUT_DIM + 214 + 40
    full = build_input(x, AJ)
    np.testing.assert_array_equal(full[:, :INPUT_DIM + 214], build_input(x, AF))
    assert np.all(np.isfinite(full))


# --------------------------------------------------------------------------- #
# H: cabeça
# --------------------------------------------------------------------------- #

def test_head_neutral_turn_and_roll():
    h = compute_extra(_set_head(_base(5)), "H")
    np.testing.assert_allclose(h[:, 0], 0.0, atol=1e-9)            # yaw: nariz no meio
    np.testing.assert_allclose(h[:, 1], 0.3, atol=1e-9)            # pitch: 0,03 / 0,1
    np.testing.assert_allclose(h[:, 2], 0.0, atol=1e-9)            # roll: olhos na horizontal
    turned = compute_extra(_set_head(_base(5), nose_dx=0.02), "H")
    np.testing.assert_allclose(turned[:, 0], 0.1, atol=1e-9)       # 0,02 / 0,2
    tilted = compute_extra(_set_head(_base(5), roll=0.3), "H")
    np.testing.assert_allclose(tilted[:, 2], 0.3, atol=1e-9)


def test_head_velocity_is_frame_difference():
    pts = _base(6)
    for t in range(6):
        _set_head(pts[t:t + 1], nose_dx=0.01 * t)                   # cabeça girando
    h = compute_extra(pts, "H")
    assert np.all(h[0, 3:] == 0), "1o frame nao tem anterior"
    np.testing.assert_allclose(h[1:, 3], 0.05, atol=1e-9)          # 0,01 / 0,2 por frame
    np.testing.assert_allclose(h[1:, 4:], 0.0, atol=1e-9)


def test_head_scale_and_translation_invariant():
    x = normalize_array(_base(10))
    y = x.copy()
    y[..., :3] = x[..., :3] * 2.5 + np.array([0.7, -1.1, 0.2], dtype=np.float32)
    np.testing.assert_allclose(compute_extra(y, "H"), compute_extra(x, "H"), atol=1e-4)


def test_head_absent_is_zero():
    pts = _set_head(_base(6))
    pts[2:4, POSE.start + L_EAR] = 0.0
    h = compute_extra(pts, "H")
    assert np.all(h[2:4] == 0)
    assert np.all(h[4, 3:] == 0), "variacao logo apos o buraco precisa ser 0"
    assert np.any(h[5] != 0)


# --------------------------------------------------------------------------- #
# I: movimento das mãos
# --------------------------------------------------------------------------- #

def _moving_left_hand(T=12, step=0.01):
    pts = _base(T)
    for t in range(T):
        pts[t, LEFT_HAND] = _flat_hand([0.2 + step * t, 0.5, 0.1])
    return pts


def test_wrist_direction_and_displacement():
    i = compute_extra(_moving_left_hand(), "I")
    assert np.all(i[0, 0:3] == 0)                                  # 1o frame: sem velocidade
    np.testing.assert_allclose(i[1:, 0:3], [[1, 0, 0]] * 11, atol=1e-9)
    assert np.all(i[:4, 3:6] == 0) and np.all(i[:8, 6:9] == 0)
    np.testing.assert_allclose(i[4:, 3:6], [[0.04, 0, 0]] * 8, atol=1e-9)
    np.testing.assert_allclose(i[8:, 6:9], [[0.08, 0, 0]] * 4, atol=1e-9)
    # mão inteira só transladando: palma não gira e dedos não se mexem
    np.testing.assert_allclose(i[:, 9:11], 0.0, atol=1e-9)


def test_palm_rotation_angle():
    pts = _base(6)
    w = np.array([0.4, 0.5, 0.1])
    for t in range(6):
        pts[t, LEFT_HAND] = _rot_y(_flat_hand(w) - w, 0.1 * t) + w
    i = compute_extra(pts, "I")
    assert i[0, 9] == 0
    np.testing.assert_allclose(i[1:, 9], 0.1, atol=1e-6)


def test_finger_motion_positive_when_fingers_move():
    pts = _base(5)
    for t in range(5):
        h = _flat_hand([0.4, 0.5, 0.1])
        h[1:, 1] += 0.01 * t * np.arange(1, 21) / 20               # dedos se abrindo
        pts[t, LEFT_HAND] = h
    i = compute_extra(pts, "I")
    assert i[0, 10] == 0 and np.all(i[1:, 10] > 0)


def test_motion_absent_hand_and_gaps():
    pts = _moving_left_hand()
    pts[5, LEFT_HAND] = 0.0
    i = compute_extra(pts, "I")
    assert np.all(i[5, :11] == 0)
    assert np.all(i[9, 3:6] == 0), "deslocamento de 4 frames cruza o buraco"
    assert np.all(i[6, 9:11] == 0), "rotacao/dedos logo apos o buraco"
    assert np.any(i[10, 3:6] != 0)


def test_motion_translation_invariant():
    x = normalize_array(_base(16))
    y = x.copy()
    y[..., :3] += np.array([0.3, -0.2, 0.05], dtype=np.float32)
    np.testing.assert_allclose(compute_extra(y, "I"), compute_extra(x, "I"), atol=1e-4)


# --------------------------------------------------------------------------- #
# J: relação entre as mãos e contato
# --------------------------------------------------------------------------- #

def _two_hands(gap=0.3):
    pts = _base(3)
    pts[:, LEFT_HAND] = _flat_hand([0.3, 0.5, 0.1])
    pts[:, RIGHT_HAND] = _flat_hand([0.3 + gap, 0.5, 0.1])
    pts[:, POSE.start + NOSE] = [0.45, 0.2, 0.1]
    return pts


def test_hand_relation_values():
    pts = _two_hands()
    j = compute_extra(pts, "J")
    np.testing.assert_allclose(j[:, 0:3], [[-0.3, 0, 0]] * 3, atol=1e-9)
    tips_l, tips_r = pts[0, LEFT_HAND][[4, 8, 12, 16, 20]], pts[0, RIGHT_HAND][[4, 8, 12, 16, 20]]
    brute = min(np.linalg.norm(a - b) for a in tips_l for b in tips_r)
    np.testing.assert_allclose(j[:, 3], brute, atol=1e-9)
    left_index = pts[0, LEFT_HAND][8]
    np.testing.assert_allclose(j[:, 6:9], [left_index - pts[0, POSE.start + NOSE]] * 3,
                               atol=1e-9)


def test_contact_goes_to_zero():
    pts = _two_hands()
    pts[:, RIGHT_HAND.start + 4] = pts[:, LEFT_HAND.start + 8]     # polegar dir. toca o indicador esq.
    j = compute_extra(pts, "J")
    np.testing.assert_allclose(j[:, 3], 0.0, atol=1e-12)


def test_relation_with_one_hand_absent():
    pts = _two_hands()
    pts[:, RIGHT_HAND] = 0.0
    j = compute_extra(pts, "J")
    assert np.all(j[:, 0:6] == 0), "relacoes entre maos precisam das duas"
    assert np.any(j[:, 6:9] != 0) and np.all(j[:, 9:12] == 0)


def test_relation_translation_invariant():
    x = normalize_array(_base(8))
    y = x.copy()
    y[..., :3] += np.array([-0.4, 0.25, 0.1], dtype=np.float32)
    np.testing.assert_allclose(compute_extra(y, "J"), compute_extra(x, "J"), atol=1e-4)


# --------------------------------------------------------------------------- #
# Encoder
# --------------------------------------------------------------------------- #

def test_encoders_accept_all_groups():
    import torch

    from skeltrans.training.models.landmark_encoder import LandmarkEncoder
    feats = torch.from_numpy(build_input(normalize_array(_base(24)), AJ)).unsqueeze(0)
    mask = torch.zeros(1, 24, dtype=torch.bool)
    for enc_type in ("flat", "parts", "gcn"):
        torch.manual_seed(0)
        enc = LandmarkEncoder(input_dim=feature_dim(AJ), d_model=16, nhead=2, num_layers=1,
                              ds_steps=1, encoder_type=enc_type, input_norm=True)
        out, m = enc(feats, mask)
        assert out.shape == (1, 12, 16) and torch.isfinite(out).all(), enc_type


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"OK  {t.__name__}")
    print(f"\n{len(tests)} testes passaram")
