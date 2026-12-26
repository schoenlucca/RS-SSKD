"""scripts/check_alignment.py: escala ≈ 1 com translação pura, ≠ 1 com zoom."""

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from check_alignment import fit_affine, grid_offsets  # noqa: E402


def _tex(n=300):
    t = ndi.gaussian_filter(np.random.default_rng(0).random((n, n)), 2)
    return ((t - t.min()) / (t.max() - t.min()) * 255).astype(np.uint8)


def test_translacao_pura():
    band = _tex()
    rgb = ndi.shift(band.astype(float), (3, -2), order=1, mode="reflect")  # rgb em p+(3,-2)
    sy, sx, rot, res = fit_affine(grid_offsets(rgb, band))
    assert sy == pytest.approx(1, abs=0.005) and sx == pytest.approx(1, abs=0.005)
    assert abs(rot) < 0.3 and res < 0.5


def test_escala_diferente_aparece():
    band = _tex()
    c = np.array(band.shape) / 2
    # rgb = bandas ampliadas 4% em torno do centro: ponto q da RGB vem de c+(q-c)/1.04
    rgb = ndi.affine_transform(band.astype(float), np.eye(2) / 1.04, offset=c - c / 1.04, order=1)
    sy, sx, _, _ = fit_affine(grid_offsets(rgb, band))
    assert sy == pytest.approx(1 / 1.04, abs=0.01) and sx == pytest.approx(1 / 1.04, abs=0.01)
