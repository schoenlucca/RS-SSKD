"""scripts/predict_detectron2.py sem o Detectron2: um preditor falso com a mesma saída."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from predict_detectron2 import mask_polygons, predict_folder  # noqa: E402


class _Inst:
    def __init__(self, masks, scores):
        import torch

        self.pred_masks = torch.as_tensor(masks)
        self.scores = torch.as_tensor(scores)

    def __len__(self):
        return len(self.scores)

    def to(self, _):
        return self


def _fake(img):
    h, w = img.shape[:2]
    m = np.zeros((1, h, w), bool)
    m[0, h // 4:h // 2, w // 4:w // 2] = True
    return {"instances": _Inst(m, np.array([0.8], np.float32))}


def test_poligono_de_um_quadrado():
    m = np.zeros((20, 20), bool)
    m[5:10, 2:8] = True
    (p,) = mask_polygons(m)
    xs, ys = p[0::2], p[1::2]
    assert (min(xs), max(xs), min(ys), max(ys)) == (2, 7, 5, 9)


@pytest.mark.parametrize("fator", [1.0, 0.5])
def test_coco_que_o_conversor_le(tmp_path, fator):
    cv2 = pytest.importorskip("cv2")
    pasta = tmp_path / "fotos"
    pasta.mkdir()
    cv2.imwrite(str(pasta / "a.png"), np.zeros((100, 120, 3), np.uint8))
    coco = predict_folder(_fake, pasta, fator, log=lambda *a: None)
    assert coco["images"] == [{"id": 1, "file_name": "a.png", "width": 120, "height": 100}]
    (a,) = coco["annotations"]
    xs, ys = a["segmentation"][0][0::2], a["segmentation"][0][1::2]
    assert abs(min(xs) - 30) <= 1 and abs(min(ys) - 25) <= 1   # volta ao tamanho da foto
    assert a["score"] == pytest.approx(0.8)
    # o conversor (import_predictions) lê esse COCO
    from import_predictions import coco_predictions

    p = tmp_path / "p.json"
    p.write_text(json.dumps(coco))
    anns, sizes = coco_predictions(p, 0.5)
    assert sizes["a.png"] == (100, 120) and len(anns["a.png"]) == 1
