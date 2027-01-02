"""scripts/teacher_detectree2.py sem o Detectron2: um preditor falso, um voo com foto RGB."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from teacher_detectree2 import crop_tile, generate, masks_to_labels  # noqa: E402
from test_labeling import _voo_com_rgb  # noqa: E402
from test_predict_detectron2 import _Inst  # noqa: E402


def test_sobreposicao_fica_com_o_maior_score_e_limiar():
    m = np.zeros((3, 10, 10), bool)
    m[0, 0:6, 0:6] = True
    m[1, 3:9, 3:9] = True
    m[2, 0:2, 8:10] = True
    lab = masks_to_labels(m, np.array([0.4, 0.9, 0.2]), min_score=0.3)
    assert lab.max() == 2                       # a de 0,2 fica de fora
    assert lab[4, 4] == 1                       # a de 0,9 vem primeiro e fica com a sobreposição
    assert lab[0, 0] == 2 and lab[0, 9] == 0


def test_recorte_renumera():
    lab = np.zeros((6, 6), np.int32)
    lab[0, 0], lab[5, 5] = 3, 7
    t = crop_tile(lab, 3, 3, 3)
    assert t[2, 2] == 1 and t.max() == 1


def _quadrado(img):
    h, w = img.shape[:2]
    m = np.zeros((1, h, w), bool)
    m[0, h // 5:2 * h // 5, 3 * w // 10:w // 2] = True   # na foto RGB de 200 px: 40-80, 60-100
    return {"instances": _Inst(m, np.array([0.8], np.float32))}


@pytest.mark.parametrize("fator", [1.0, 0.5])
def test_copas_vao_para_as_bandas_e_a_escala(tmp_path, fator):
    pytest.importorskip("pandas")
    pytest.importorskip("cv2")
    from rsskd.cerrado import build_dataset
    from rsskd.pseudolabels import PseudoLabelStore

    _voo_com_rgb(tmp_path / "proj", "A", 2, desloc=(4, -6))
    build_dataset(tmp_path / "proj", tmp_path / "c", {"train": ["A"], "val": [], "test": []},
                  scale=0.5, tile=100, overlap=0, log=None)
    out = tmp_path / "pseudo"
    n = generate(tmp_path / "c", out, _quadrado, ["train"], tmp_path / "proj", fator, 0.3,
                 log=lambda *_: None)
    assert n == {"train": 2}
    store = PseudoLabelStore(out)
    assert store.params()["professor"]["tipo"] == "Detectree2"
    lab = store.load("train", 0)
    assert lab.shape == (100, 100) and lab.max() == 1
    ys, xs = np.nonzero(lab)
    # foto = bandas + (4, -6): nas bandas, linhas 36-76 e colunas 66-106; na escala 0,5, a metade
    assert ys.mean() == pytest.approx(27.5, abs=1.5)
    assert xs.mean() == pytest.approx(42.5, abs=1.5)
    # Rodar de novo não refaz nada; outro professor na mesma pasta é recusado.
    assert generate(tmp_path / "c", out, _quadrado, ["train"], tmp_path / "proj", fator, 0.3,
                    log=lambda *_: None) == {"train": 0}
    with pytest.raises(SystemExit):
        generate(tmp_path / "c", out, _quadrado, ["train"], tmp_path / "proj", fator, 0.5,
                 log=lambda *_: None)


def test_faixa_de_copas_incertas():
    m = np.zeros((3, 10, 10), bool)
    m[0, 0:4, 0:4] = True
    m[1, 5:9, 5:9] = True
    m[2, 0:3, 7:10] = True
    lab = masks_to_labels(m, np.array([0.8, 0.2, 0.05]), min_score=0.1, max_score=0.3)
    assert lab.max() == 1 and lab[6, 6] == 1 and lab[1, 1] == 0 and lab[1, 8] == 0
