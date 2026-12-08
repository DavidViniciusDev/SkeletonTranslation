"""Features extras de entrada, calculadas sob demanda a partir das posições.

As features do Passo 3 (X,Y,Z + velocidade + aceleração dos 115 pontos) são
mantidas intactas; cada grupo abaixo ACRESCENTA colunas ao fim do vetor de
1035 de cada frame. Os grupos seguem os parâmetros fonológicos da Libras:

    A  configuração de mão  mão centrada no punho e dividida pelo tamanho da
                            palma (63), flexão nas 15 articulações dos dedos
                            (radianos) e distâncias entre as 5 pontas ÷ palma
                            (10) — por mão                              176
    B  orientação da palma  vetor normal unitário da palma, por mão       6
    C  ponto de articulação punho e ponta do indicador até nariz, boca,
                            peito e ombros (5 refs × 2 pontos × 2 mãos)
                            + distância punho-punho                      21
    D  movimento            velocidade escalar de cada punho              2
    E  não manuais          abertura da boca, dos olhos e altura das
                            sobrancelhas (razões entre distâncias)         5
    F  presença             1/0 por grupo detectado: pose, mão esq,
                            mão dir, face                                 4
    H  cabeça               giro lateral (yaw), inclinação vertical
                            (pitch) e inclinação lateral (roll) + a
                            variação de cada um entre frames               6
    I  movimento das mãos   direção do movimento do punho (3),
                            deslocamento do punho em 4 e 8 frames (6),
                            rotação da palma (1) e movimento dos dedos
                            em relação ao punho (1) — por mão             22
    J  relação entre mãos   vetor punho esq. − punho dir. (3), menor
       e contato            distância entre pontas das duas mãos (1),
                            menor distância das pontas de cada mão à
                            palma da outra (2) e vetor ponta do
                            indicador − nariz de cada mão (6)             12

A, B e E são razões ou ângulos: não dependem da escala do frame. Quando a mão
(ou a face) não foi detectada, as features dela ficam em 0; o grupo F diz à
rede que esse 0 significa "ausente". Nos grupos H, I e J, uma feature que
depende de mais de um frame (variação, deslocamento) fica em 0 quando algum
dos frames envolvidos não tem o ponto, e no início da frase.

Os grupos A–F foram definidos primeiro; H, I e J vieram depois (dez/2026) e
não alteram as colunas dos anteriores: checkpoints treinados com A–F
continuam carregando e recebendo a mesma entrada.

Calcular aqui, no Dataset, em vez de gravar nos .npy, permite o ablation de
grupos sem reextrair a base: cada combinação é só uma flag (--extra-features).
"""

import numpy as np

from skeltrans.common.layout import (FACE, FACE_MASK, INPUT_DIM, L_SHOULDER,
                                     LEFT_HAND, N_POINTS, NOSE, POSE, R_SHOULDER,
                                     RIGHT_HAND)

EPS = 1e-6

# Dimensão acrescentada por grupo (a ordem das colunas segue a ordem das chaves).
GROUP_DIMS = {"A": 176, "B": 6, "C": 21, "D": 2, "E": 5, "F": 4,
              "H": 6, "I": 22, "J": 12}
GROUP_NAMES = {"A": "configuracao de mao", "B": "orientacao da palma",
               "C": "ponto de articulacao", "D": "movimento",
               "E": "nao manuais", "F": "presenca", "H": "cabeca",
               "I": "movimento das maos", "J": "relacao entre maos e contato"}

# --- pontos da pose usados pela cabeça (índices do MediaPipe Pose) --- #
_POSE_L_EYE, _POSE_R_EYE, _POSE_L_EAR, _POSE_R_EAR = 2, 5, 7, 8
# janelas (em frames) do deslocamento do punho no grupo I
_DISP_WINDOWS = (4, 8)

# --- geometria da mão (índices do MediaPipe Hands, base 0 = punho) --- #
_FINGERS = [[0, 1, 2, 3, 4], [0, 5, 6, 7, 8], [0, 9, 10, 11, 12],
            [0, 13, 14, 15, 16], [0, 17, 18, 19, 20]]
# 15 articulações: (anterior, vértice, seguinte) em cada dedo
_JOINTS = np.array([(f[i - 1], f[i], f[i + 1]) for f in _FINGERS for i in (1, 2, 3)])
_TIPS = [4, 8, 12, 16, 20]
_TIP_PAIRS = np.array([(a, b) for i, a in enumerate(_TIPS) for b in _TIPS[i + 1:]])
_WRIST, _INDEX_MCP, _MIDDLE_MCP, _PINKY_MCP, _INDEX_TIP = 0, 5, 9, 17, 8


def _face(mesh_id):
    """Posição, no vetor de 115 pontos, de um índice do FaceMesh da máscara."""
    return FACE.start + FACE_MASK.index(mesh_id)


def _norm(v):
    return np.linalg.norm(v, axis=-1)


def _point_ok(p):
    """(T,3) -> (T,) True onde o ponto foi detectado (ausente = [0,0,0])."""
    return np.abs(p).sum(axis=-1) > 0


def _group_ok(pts):
    """(T,K,3) -> (T,) True onde algum ponto do grupo foi detectado."""
    return np.abs(pts).sum(axis=(1, 2)) > 0


def _lag(x, ok, k):
    """``x[t] - x[t-k]`` onde o ponto existe nos dois frames; 0 no resto.

    x: (T, ...) ; ok: (T,) bool. Os k primeiros frames ficam em 0 (não há
    frame anterior). Devolve (diferença, válido) com as mesmas formas.
    """
    diff = np.zeros_like(x)
    valid = np.zeros(ok.shape, dtype=bool)
    if k < len(x):
        valid[k:] = ok[k:] & ok[:-k]
        diff[k:] = x[k:] - x[:-k]
    mask = valid.reshape(valid.shape + (1,) * (x.ndim - 1))
    return np.where(mask, diff, 0.0), valid


def _palm_normal(h):
    """(T,21,3) -> (T,3) normal da palma (sem normalizar), como no grupo B."""
    return np.cross(h[:, _INDEX_MCP] - h[:, _WRIST], h[:, _PINKY_MCP] - h[:, _WRIST])


def _min_pair_dist(a, b):
    """(T,N,3), (T,M,3) -> (T,) menor distância entre um ponto de a e um de b."""
    return _norm(a[:, :, None, :] - b[:, None, :, :]).min(axis=(1, 2))


# --------------------------------------------------------------------------- #
# API
# --------------------------------------------------------------------------- #
def parse_groups(spec):
    """'A,f' / ['F','A'] / '' -> tupla canônica ordenada, ex.: ('A', 'F')."""
    if not spec:
        return ()
    items = spec if isinstance(spec, (list, tuple)) else str(spec).split(",")
    items = [s.strip().upper() for s in items if s and s.strip()]
    bad = sorted(set(items) - set(GROUP_DIMS))
    if bad:
        raise ValueError(f"grupo(s) de feature desconhecido(s): {bad}. "
                         f"Validos: {', '.join(GROUP_DIMS)}")
    return tuple(sorted(set(items)))


def format_groups(groups):
    """Inverso de parse_groups: ('A','F') -> 'A,F' (formato gravado no config)."""
    return ",".join(parse_groups(groups))


def feature_dim(groups=()):
    """Dimensão total da entrada do encoder: 1035 + colunas dos grupos."""
    return INPUT_DIM + sum(GROUP_DIMS[g] for g in parse_groups(groups))


def compute_extra(feats, groups):
    """Calcula as colunas extras de uma frase.

    feats: (T, 115, C) com C >= 3 (posições nos 3 primeiros canais; com C >= 6,
    a velocidade do Passo 3 nos canais 3:6). Retorna (T, D_extra) float32.
    """
    groups = parse_groups(groups)
    T = feats.shape[0]
    if not groups:
        return np.zeros((T, 0), dtype=np.float32)
    pos = np.asarray(feats[..., :3], dtype=np.float64)
    hands = [pos[:, LEFT_HAND], pos[:, RIGHT_HAND]]                      # 2 x (T,21,3)
    palm = [_norm(h[:, _MIDDLE_MCP] - h[:, _WRIST]) for h in hands]      # tamanho da palma
    hand_ok = [_group_ok(h) & (p > EPS) for h, p in zip(hands, palm)]
    out = []

    if "A" in groups:
        for h, p, ok in zip(hands, palm, hand_ok):
            ps = np.where(ok, p, 1.0)[:, None]                           # (T,1)
            rel = (h - h[:, :1]) / ps[:, :, None]                        # (T,21,3)
            v1 = h[:, _JOINTS[:, 0]] - h[:, _JOINTS[:, 1]]
            v2 = h[:, _JOINTS[:, 2]] - h[:, _JOINTS[:, 1]]
            # atan2(|v1 x v2|, v1.v2): estável perto de 0 e pi e sem EPS no
            # denominador (arccos(dot/(|v1||v2|+EPS)) enviesa ossos curtos)
            ang = np.arctan2(_norm(np.cross(v1, v2)), (v1 * v2).sum(-1))  # (T,15), pi = esticado
            tips = _norm(h[:, _TIP_PAIRS[:, 0]] - h[:, _TIP_PAIRS[:, 1]]) / ps  # (T,10)
            block = np.concatenate([rel.reshape(T, -1), ang, tips], axis=1)
            out.append(block * ok[:, None])

    if "B" in groups:
        for h, ok in zip(hands, hand_ok):
            n = np.cross(h[:, _INDEX_MCP] - h[:, _WRIST], h[:, _PINKY_MCP] - h[:, _WRIST])
            nn = _norm(n)[:, None]
            valid = ok[:, None] & (nn > EPS)
            out.append(np.where(valid, n / np.maximum(nn, EPS), 0.0))

    if "C" in groups:
        lip_up, lip_low = pos[:, _face(13)], pos[:, _face(14)]
        ls, rs = pos[:, POSE.start + L_SHOULDER], pos[:, POSE.start + R_SHOULDER]
        nose = pos[:, POSE.start + NOSE]
        refs = [(nose, _point_ok(nose)),
                ((lip_up + lip_low) / 2, _point_ok(lip_up) & _point_ok(lip_low)),
                ((ls + rs) / 2, _point_ok(ls) & _point_ok(rs)),                  # peito
                (ls, _point_ok(ls)), (rs, _point_ok(rs))]
        for h, ok in zip(hands, hand_ok):
            cols = [_norm(h[:, k] - ref) * (ok & ref_ok)
                    for k in (_WRIST, _INDEX_TIP) for ref, ref_ok in refs]
            out.append(np.stack(cols, axis=1))
        both = hand_ok[0] & hand_ok[1]
        out.append((_norm(hands[0][:, _WRIST] - hands[1][:, _WRIST]) * both)[:, None])

    if "D" in groups:
        if feats.shape[-1] >= 6:
            vel = np.asarray(feats[..., 3:6], dtype=np.float64)
        else:                                       # só posições: diferença finita
            vel = np.zeros_like(pos)
            vel[1:] = pos[1:] - pos[:-1]
        for sl, ok in zip((LEFT_HAND, RIGHT_HAND), hand_ok):
            out.append((_norm(vel[:, sl.start + _WRIST]) * ok)[:, None])

    if "E" in groups:
        face_ok = _group_ok(pos[:, FACE])

        def ratio(a, b, c, d):
            """|a-b| / |c-d| entre pontos do FaceMesh; 0 sem face ou sem escala."""
            den = _norm(pos[:, _face(c)] - pos[:, _face(d)])
            num = _norm(pos[:, _face(a)] - pos[:, _face(b)])
            return np.where(face_ok & (den > EPS), num / np.maximum(den, EPS), 0.0)

        out.append(np.stack([
            ratio(13, 14, 61, 291),      # abertura da boca ÷ largura da boca
            ratio(159, 145, 33, 133),    # abertura do olho esq ÷ largura do olho
            ratio(386, 374, 362, 263),   # abertura do olho dir
            ratio(105, 159, 33, 133),    # sobrancelha esq -> pálpebra ÷ largura do olho
            ratio(334, 386, 362, 263),   # sobrancelha dir
        ], axis=1))

    if "F" in groups:
        out.append(np.stack([_group_ok(pos[:, sl]) for sl in (POSE, LEFT_HAND, RIGHT_HAND, FACE)],
                            axis=1).astype(np.float64))

    # Os blocos abaixo (H, I, J) vêm depois de A–F, na ordem de GROUP_DIMS:
    # quem treinou com A–F recebe exatamente as mesmas colunas de antes.
    nose = pos[:, POSE.start + NOSE]
    nose_ok = _point_ok(nose)

    if "H" in groups:
        # Postura da cabeça a partir de nariz, olhos e orelhas da pose. São
        # ângulos e razões entre distâncias: não dependem da escala nem da
        # posição do corpo no frame.
        l_eye, r_eye = pos[:, POSE.start + _POSE_L_EYE], pos[:, POSE.start + _POSE_R_EYE]
        l_ear, r_ear = pos[:, POSE.start + _POSE_L_EAR], pos[:, POSE.start + _POSE_R_EAR]
        eye_w, ear_w = _norm(l_eye - r_eye), _norm(l_ear - r_ear)
        head_ok = (nose_ok & _point_ok(l_eye) & _point_ok(r_eye) & _point_ok(l_ear)
                   & _point_ok(r_ear) & (eye_w > EPS) & (ear_w > EPS))
        eye_vec = l_eye - r_eye
        # roll: ângulo da linha dos olhos no plano da imagem (0 = cabeça reta)
        roll = np.arctan2(eye_vec[:, 1], eye_vec[:, 0])
        # yaw: quanto o nariz se desloca para o lado do meio das orelhas
        yaw = (nose[:, 0] - (l_ear[:, 0] + r_ear[:, 0]) / 2) / np.maximum(ear_w, EPS)
        # pitch: altura do nariz em relação à linha dos olhos
        pitch = (nose[:, 1] - (l_eye[:, 1] + r_eye[:, 1]) / 2) / np.maximum(eye_w, EPS)
        head = np.where(head_ok[:, None], np.stack([yaw, pitch, roll], axis=1), 0.0)
        d_head, _ = _lag(head, head_ok, 1)                    # aceno, balanço, inclinação
        d_head[:, 2] = (d_head[:, 2] + np.pi) % (2 * np.pi) - np.pi   # roll em (-pi, pi]
        out.append(np.concatenate([head, d_head], axis=1))

    if "I" in groups:
        if feats.shape[-1] >= 6:
            vel_all = np.asarray(feats[..., 3:6], dtype=np.float64)
        else:                                       # só posições: diferença finita
            vel_all = np.zeros_like(pos)
            vel_all[1:] = pos[1:] - pos[:-1]
        for h, p, ok, sl in zip(hands, palm, hand_ok, (LEFT_HAND, RIGHT_HAND)):
            wrist = h[:, _WRIST]
            # direção do movimento do punho (vetor unitário; 0 parado ou ausente)
            v = vel_all[:, sl.start + _WRIST]
            speed = _norm(v)
            moving = ok & (speed > EPS)
            direction = np.where(moving[:, None], v / np.maximum(speed, EPS)[:, None], 0.0)
            # deslocamento do punho em janelas maiores: o arco do movimento
            disps = [_lag(wrist, ok, k)[0] for k in _DISP_WINDOWS]
            # rotação da palma: ângulo entre a normal de um frame e a do anterior
            n = _palm_normal(h)
            nn = _norm(n)
            n_ok = ok & (nn > EPS)
            u = np.where(n_ok[:, None], n / np.maximum(nn, EPS)[:, None], 0.0)
            rot = np.zeros(T)
            if T > 1:
                rot[1:] = np.arctan2(_norm(np.cross(u[1:], u[:-1])), (u[1:] * u[:-1]).sum(-1))
                rot[1:] *= n_ok[1:] & n_ok[:-1]
            # movimento dos dedos em relação ao punho (÷ palma): abrir/fechar,
            # dedos tremulando, sem contar o deslocamento da mão inteira
            ps = np.where(ok, p, 1.0)[:, None, None]
            rel = (h[:, 1:] - h[:, :1]) / ps                        # (T,20,3)
            d_rel, _ = _lag(rel, ok, 1)
            fingers = _norm(d_rel).mean(axis=1)
            out.append(np.concatenate([direction, *disps, rot[:, None], fingers[:, None]],
                                      axis=1))

    if "J" in groups:
        left, right = hands
        both = hand_ok[0] & hand_ok[1]
        # posição de uma mão em relação à outra (com direção, não só distância)
        between = (left[:, _WRIST] - right[:, _WRIST]) * both[:, None]
        # contato: menor distância entre pontas das duas mãos
        tip_tip = _min_pair_dist(left[:, _TIPS], right[:, _TIPS]) * both
        # pontas de uma mão até o centro da palma da outra
        palm_ids = [_WRIST, _INDEX_MCP, _MIDDLE_MCP, 13, _PINKY_MCP]
        centers = [h[:, palm_ids].mean(axis=1, keepdims=True) for h in hands]
        l_to_r = _min_pair_dist(left[:, _TIPS], centers[1]) * both
        r_to_l = _min_pair_dist(right[:, _TIPS], centers[0]) * both
        # ponta do indicador em relação ao nariz (acima/abaixo, frente/lado)
        to_nose = [(h[:, _INDEX_TIP] - nose) * (ok & nose_ok)[:, None]
                   for h, ok in zip(hands, hand_ok)]
        out.append(np.concatenate([between, tip_tip[:, None], l_to_r[:, None],
                                   r_to_l[:, None], *to_nose], axis=1))

    extra = np.concatenate(out, axis=1)
    assert extra.shape[1] == sum(GROUP_DIMS[g] for g in groups), extra.shape
    return extra.astype(np.float32)


def build_input(feats, groups=()):
    """(T,115,C) ou achatado (T,115*C) -> (T, D) float32 pronto para o encoder:
    as colunas originais (achatadas) seguidas das extras dos `groups`."""
    arr = np.asarray(feats, dtype=np.float32)
    groups = parse_groups(groups)
    if arr.ndim == 2 and groups:
        arr = arr.reshape(arr.shape[0], N_POINTS, -1)
    base = arr.reshape(arr.shape[0], -1) if arr.ndim == 3 else arr
    if not groups:
        return base
    return np.concatenate([base, compute_extra(arr, groups)], axis=1)


def compute_input_stats(dataset, num_workers=0):
    """Média e desvio por coluna sobre TODOS os frames reais de `dataset`
    (o de treino: a validação nunca entra nas estatísticas).

    Colunas constantes (desvio ~0) ficam com desvio 1, para não dividir por
    zero nem amplificar ruído numérico. Devolve (mean, std) float32 (D,).
    """
    from torch.utils.data import DataLoader

    s = ss = None
    n = 0
    # batch_size=None: o DataLoader só paraleliza o __getitem__ (sem collate)
    for item in DataLoader(dataset, batch_size=None, num_workers=num_workers):
        x = item[0].numpy().astype(np.float64)        # (T, D)
        if s is None:
            s, ss = np.zeros(x.shape[1]), np.zeros(x.shape[1])
        s += x.sum(axis=0)
        ss += (x * x).sum(axis=0)
        n += x.shape[0]
    if not n:
        raise ValueError("dataset vazio: impossivel calcular as estatisticas de entrada.")
    mean = s / n
    std = np.sqrt(np.maximum(ss / n - mean * mean, 0.0))
    std[std < 1e-6] = 1.0
    return mean.astype(np.float32), std.astype(np.float32)
