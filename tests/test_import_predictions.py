"""scripts/import_predictions.py: previsões de fora no formato e alinhamento do teste."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from import_predictions import main, shift_labels  # noqa: E402


@pytest.fixture
def teste(tmp_path):
    pd = pytest.importorskip("pandas")
    from import_labels import png16

    rows = []
    for i, desloc in enumerate([[4.0, -6.0], None]):
        b = np.full((5, 50, 50), i, np.uint8)
        meta = {"arquivo": f"foto{i}.png", "escala": 0.5, "recorte": 50, "desloc_rgb": desloc}
        rows.append({"bands": b.tobytes(), "bands_shape": [5, 50, 50], "bands_dtype": "uint8",
                     "band_metadata": json.dumps(meta), "band_order": "[]",
                     "mask": png16(np.zeros((50, 50), np.int32)), "rgb": None, "split": "test"})
    d = tmp_path / "cerrado"
    d.mkdir()
    pd.DataFrame(rows).to_parquet(d / "test.parquet", index=False)
    return d


def _coco(path, score=0.9):
    # quadrado de 40 px na foto de 100 px (foto RGB), canto em (20, 30)
    sq = [30, 20, 70, 20, 70, 60, 30, 60]
    coco = {"images": [{"id": 1, "file_name": "foto0.png", "width": 100, "height": 100},
                       {"id": 2, "file_name": "foto1.png", "width": 100, "height": 100}],
            "annotations": [{"id": 1, "image_id": 1, "segmentation": [sq], "score": score},
                            {"id": 2, "image_id": 2, "segmentation": [sq], "score": score},
                            {"id": 3, "image_id": 2, "segmentation": [[0, 0, 8, 0, 8, 8, 0, 8]],
                             "score": 0.1}]}
    path.write_text(json.dumps(coco))
    return path


def test_coco_com_desloc_e_escala(teste, tmp_path):
    from rsskd.predictions import PredictionStore

    out = tmp_path / "prev"
    main(["--coco", str(_coco(tmp_path / "p.json")), "--pasta", str(teste), "--nome", "X",
          "--saida", str(out)])
    st = PredictionStore(out)
    a, b = st.load("test", 0), st.load("test", 1)
    assert a.shape == (50, 50) and a.max() == 1 and b.max() == 1   # a de score 0,1 saiu
    ya, xa = np.nonzero(a)
    yb, xb = np.nonzero(b)
    assert ya.min() - yb.min() == 2 and xa.min() - xb.min() == -3   # (4, -6) / 2
    assert st.info()["metodo"] == "X" and len(st.info()["imagens"]["test"]) == 2


def test_mascaras_e_falta_de_previsao(teste, tmp_path):
    from PIL import Image

    from rsskd.predictions import PredictionStore

    m = tmp_path / "mascaras"
    m.mkdir()
    lab = np.zeros((100, 100), np.uint16)
    lab[20:60, 30:70] = 1
    Image.fromarray(lab).save(m / "foto0.png")
    with pytest.raises(SystemExit, match="sem previsão"):
        main(["--mascaras", str(m), "--pasta", str(teste), "--nome", "Y",
              "--saida", str(tmp_path / "p1")])
    np.save(m / "foto1.npy", lab.astype(np.int32))
    main(["--mascaras", str(m), "--pasta", str(teste), "--nome", "Y",
          "--saida", str(tmp_path / "p2")])
    a = PredictionStore(tmp_path / "p2").load("test", 0)
    assert np.nonzero(a)[0].min() == 12                                 # (20 + 4) / 2


def test_deslocar():
    x = np.zeros((5, 5), np.int32)
    x[1, 1] = 7
    assert shift_labels(x, 2, -1)[3, 0] == 7 and shift_labels(x, -2, 0).sum() == 0
