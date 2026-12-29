"""Professores com erro conhecido, fabricados a partir da referência do AgML.

Serve ao experimento de ruído (docs/preregistro_ruido.md): se o aluno
corrige os erros do professor, até onde, e de que tipo de erro. Partindo das
copas da referência (as máscaras do AgML separadas em componentes), cada
função estraga as copas de um jeito controlado:

- ``random_noise``: cada copa, com probabilidade ``rate``, sofre um de três
  erros sorteados com a mesma chance: é apagada (o professor não a viu), é
  partida em duas por uma reta ao acaso pelo centro, ou é fundida com a copa
  vizinha mais próxima (o fecho convexo das duas, só sobre o fundo). O erro
  muda de copa para copa e de imagem para imagem: é ruído.
- ``systematic_split``: em toda imagem, a fração ``rate`` das maiores copas
  é partida ao meio, sempre na mesma direção. Imita o professor antigo no
  dossel fechado do Cerrado, que partia as copas grandes: é um viés, igual
  em todas as imagens.

Tudo é determinístico: a mesma semente e o mesmo índice de imagem dão o
mesmo professor, para os treinos serem reproduzíveis.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

MODES = ("aleatorio", "sistematico")


def _relabel(labels: np.ndarray) -> np.ndarray:
    """Renumera 1..N sem buracos, na ordem em que os ids aparecem."""
    ids = np.unique(labels)
    ids = ids[ids > 0]
    lut = np.zeros(int(labels.max()) + 1, np.int32)
    lut[ids] = np.arange(1, len(ids) + 1)
    return lut[labels]


def _split(mask: np.ndarray, angle: float) -> np.ndarray:
    """Metade da máscara de um lado da reta pelo centroide com esse ângulo."""
    ys, xs = np.nonzero(mask)
    cy, cx = ys.mean(), xs.mean()
    side = (ys - cy) * np.cos(angle) - (xs - cx) * np.sin(angle) > 0
    half = np.zeros_like(mask)
    half[ys[side], xs[side]] = True
    return half


def _hull(mask: np.ndarray) -> np.ndarray:
    from skimage.morphology import convex_hull_image

    return convex_hull_image(mask)


def random_noise(labels: np.ndarray, rate: float, rng: np.random.Generator) -> np.ndarray:
    """Apaga, parte ou funde cada copa com probabilidade ``rate`` (um terço cada)."""
    out = labels.astype(np.int32).copy()
    ids = [int(i) for i in np.unique(labels) if i > 0]
    if rate <= 0 or not ids:
        return out
    centers = dict(zip(ids, ndi.center_of_mass(labels > 0, labels, ids)))
    nxt = int(out.max()) + 1
    merged: set[int] = set()
    for i in ids:
        if i in merged or rng.random() >= rate:
            continue
        op = rng.integers(3)
        m = out == i
        if not m.any():
            continue
        if op == 0:                                     # apagar
            out[m] = 0
        elif op == 1 and m.sum() >= 20:                 # partir
            out[_split(m, rng.uniform(0, np.pi)) & m] = nxt
            nxt += 1
        elif op == 2:                                   # fundir com a vizinha
            others = [j for j in ids if j != i and j not in merged and (out == j).any()]
            if not others:
                continue
            cy, cx = centers[i]
            j = min(others, key=lambda k: (centers[k][0] - cy) ** 2 + (centers[k][1] - cx) ** 2)
            both = m | (out == j)
            out[_hull(both) & ((out == 0) | both)] = i
            merged.update((i, j))
    return _relabel(out)


def systematic_split(labels: np.ndarray, rate: float, angle: float = np.pi / 2) -> np.ndarray:
    """Parte ao meio a fração ``rate`` das maiores copas da imagem, sempre
    pela mesma direção (vertical, por padrão)."""
    out = labels.astype(np.int32).copy()
    ids, areas = np.unique(labels[labels > 0], return_counts=True)
    if rate <= 0 or not len(ids):
        return out
    k = int(round(rate * len(ids)))
    nxt = int(out.max()) + 1
    for i in ids[np.argsort(-areas)][:k]:
        m = out == i
        if m.sum() < 20:
            continue
        out[_split(m, angle) & m] = nxt
        nxt += 1
    return _relabel(out)


def corrupt(labels: np.ndarray, mode: str, rate: float, seed: int, index: int) -> np.ndarray:
    """Professor com erro: ``mode`` em MODES, ``rate`` em [0, 1]."""
    if mode == "aleatorio":
        return random_noise(labels, rate, np.random.default_rng([seed, index]))
    if mode == "sistematico":
        return systematic_split(labels, rate)
    raise ValueError(f"modo {mode!r}; use um de {MODES}")
