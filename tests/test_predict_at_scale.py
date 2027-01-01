"""scripts/predict_at_scale.py: prevê na escala do aluno e devolve na do conjunto."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from predict_at_scale import predict_dataset, region  # noqa: E402
from test_labeling import _voo_com_rgb  # noqa: E402


def test_regiao():
    assert region({"y0": 0, "x0": 50, "recorte": 100, "escala": 0.5}, 1.0) == (0, 100, 200, 2)
    with pytest.raises(ValueError):
        region({"y0": 0, "x0": 0, "recorte": 100, "escala": 0.5}, 0.75)


def test_previsao_reduzida_para_o_conjunto(tmp_path):
    pytest.importorskip("pandas")
    from rsskd.cerrado import build_dataset
    from rsskd.data import AgmlTreeCrowns

    _voo_com_rgb(tmp_path / "proj", "A", 2)
    build_dataset(tmp_path / "proj", tmp_path / "c", {"train": [], "val": [], "test": ["A"]},
                  scale=0.5, tile=50, overlap=0, log=None)
    ds = AgmlTreeCrowns(tmp_path / "c", split="test")
    vistos = []

    def prever(im):
        vistos.append(tuple(im.shape))
        lab = np.zeros(im.shape[1:], np.int32)
        lab[20:60, 40:80] = 1
        return lab

    labs = predict_dataset(prever, ds, tmp_path / "proj", 1.0, lambda b: b.astype(np.float32),
                           log=lambda *_: None)
    assert len(labs) == len(ds) == 8                 # 2 disparos × 4 recortes de 50
    assert set(vistos) == {(4, 100, 100)}           # o aluno vê a região na escala 1,0
    ys, xs = np.nonzero(labs[0])
    assert labs[0].shape == (50, 50)
    assert (ys.min(), ys.max(), xs.min(), xs.max()) == (10, 29, 20, 39)
