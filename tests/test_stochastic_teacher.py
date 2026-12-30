"""Professor estocástico: versões com parâmetros sorteados e o treino com elas."""

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import generate_pseudolabels as gp  # noqa: E402
from test_train import dados_falsos  # noqa: E402,F401  (fixture do treino falso)

from rsskd.pseudolabels import PseudoLabelStore, VersionedStore  # noqa: E402


def test_faixas_e_sorteio_reprodutivel():
    r = gp.parse_ranges(["min_distance=12:27", "th1,th2=-0.47:-0.37"])
    assert r[0] == (["min_distance"], 12.0, 27.0, True)
    assert r[1][0] == ["th1", "th2"] and r[1][3] is False
    a = gp.sample_params(r, 0, 1, "train", 5)
    assert a == gp.sample_params(r, 0, 1, "train", 5)
    assert isinstance(a["min_distance"], int) and 12 <= a["min_distance"] <= 27
    assert a["th1"] == a["th2"] and -0.47 <= a["th1"] <= -0.37
    draws = {gp.sample_params(r, 0, k, "train", 5)["min_distance"] for k in range(20)}
    assert len(draws) > 3                                  # muda entre versões
    with pytest.raises(ValueError):
        gp.parse_ranges(["min_distance=27:12"])


def test_versoes_gravadas(tmp_path, monkeypatch):
    from rsskd.data import Sample
    from rsskd.teacher import TebakaTeacher

    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[:64, :64]
    bands = np.zeros((5, 64, 64), np.uint8)
    for cy, cx in [(16, 16), (16, 46), (46, 30)]:
        blob = ((yy - cy) ** 2 + (xx - cx) ** 2) < 100
        bands[3][blob] = 200                               # NIR alto nas copas
    bands[0] = 40
    bands = (bands + rng.integers(0, 5, bands.shape)).astype(np.uint8)

    class FakeDS:
        def __init__(self, *a, split=None, **k):
            pass

        def __len__(self):
            return 3

        def __getitem__(self, i):
            return Sample(bands, np.zeros((64, 64), np.uint8), None, "x", i, {})

    monkeypatch.setattr(gp, "AgmlTreeCrowns", FakeDS)
    monkeypatch.setattr(gp.TebakaTeacher, "from_config",
                        classmethod(lambda cls, c: TebakaTeacher(min_area=10)))
    out = tmp_path / "est"
    gp.main(["--saida", str(out), "--divisoes", "train", "--versoes", "2",
             "--sortear", "min_distance=3:9"])
    for k in range(2):
        st = PseudoLabelStore(out / f"v{k}")
        assert st.indices("train") == [0, 1, 2]
        assert st.params()["professor"]["estocastico"]["versao"] == k
        draws = json.loads((out / f"v{k}" / "sorteio.json").read_text())
        assert set(draws["train"]) == {"0", "1", "2"}
    with pytest.raises(ValueError):                         # parâmetro inexistente
        gp.main(["--saida", str(tmp_path / "x"), "--divisoes", "train", "--versoes", "1",
                 "--sortear", "nao_existe=1:2"])


def test_store_sorteia_versoes(tmp_path):
    import torch

    roots = []
    for k in range(3):
        st = PseudoLabelStore(tmp_path / f"v{k}")
        st.root.mkdir(parents=True)
        (st.root / "parametros.json").write_text('{"professor": {}}')
        st.save("train", 0, np.full((4, 4), k + 1, np.int32))
        roots.append(st.root)
    PseudoLabelStore(roots[0]).save("train", 1, np.ones((4, 4), np.int32))   # só na v0
    vs = VersionedStore(roots)
    assert vs.indices("train") == [0]                       # comum a todas
    torch.manual_seed(0)
    seen = {int(vs.load("train", 0).max()) for _ in range(30)}
    assert seen == {1, 2, 3}


def test_treino_com_versoes(dados_falsos, tmp_path):
    from train_student import main as treinar

    dados, pseudo, entrada = dados_falsos
    vers = []
    for k in range(2):
        d = tmp_path / f"v{k}"
        shutil.copytree(pseudo, d)
        vers.append(str(d))
    run = treinar(["--nome", "est", "--pasta", str(dados), "--copas", str(pseudo),
                   "--copas-versoes", *vers, "--entrada", str(entrada), "--lote", "1",
                   "--sem-pretreino", "--dispositivo", "cpu", "--saida", str(tmp_path / "runs"),
                   "--epocas", "1", "--max-passos-por-epoca", "1", "--aquecimento", "1",
                   "--paciencia", "0", "--peso-consistencia", "0"])
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    assert cfg["copas_versoes"] == vers and (run / "melhor.pt").exists()
