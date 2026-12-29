"""scripts/make_labeled_subsets.py e o --iniciar-de do train_student."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from make_labeled_subsets import main, split_photos, subset, tile_positions  # noqa: E402
from test_train import dados_falsos  # noqa: E402,F401  (fixture do treino falso)


def test_recortes_cobrem_a_foto():
    assert tile_positions(500, 256) == [0, 244]
    assert tile_positions(256, 256) == [0]
    assert tile_positions(800, 256) == [0, 181, 363, 544]


def test_subconjuntos_aninhados_e_validacao_fixa():
    val, pool = split_photos(50, 15, 0)
    assert len(val) == 15 and len(pool) == 35 and not set(val) & set(pool)
    for r in range(3):
        s5, s10, s25 = (set(subset(pool, k, r, 0)) for k in (5, 10, 25))
        assert s5 <= s10 <= s25 <= set(pool)
    assert subset(pool, 5, 0, 0) != subset(pool, 5, 1, 0)


@pytest.fixture
def fotos_rotuladas(tmp_path):
    pd = pytest.importorskip("pandas")
    from import_labels import png16

    rng = np.random.default_rng(0)
    rows = []
    for i in range(6):
        bands = rng.integers(0, 255, (5, 300, 300), dtype=np.uint8)
        lab = np.zeros((300, 300), np.int32)
        lab[20:80, 20:80] = 1
        lab[240:290, 200:280] = 2                     # cortada pela borda do recorte
        lab[100:140, 250:258] = 3                     # sobra só uma lasca no recorte da direita
        rows.append({"bands": bands.tobytes(), "bands_shape": [5, 300, 300],
                     "bands_dtype": "uint8", "band_metadata": json.dumps({"arquivo": f"f{i}"}),
                     "band_order": json.dumps(["G", "R", "RE", "NIR", "B"]),
                     "mask": png16(lab), "rgb": None, "split": "test"})
    d = tmp_path / "rotuladas"
    d.mkdir()
    pd.DataFrame(rows).to_parquet(d / "test.parquet", index=False)
    return d


def test_monta_conjuntos(fotos_rotuladas, tmp_path):
    from rsskd.data import AgmlTreeCrowns
    from rsskd.pseudolabels import PseudoLabelStore

    out = tmp_path / "k"
    main(["--origem", str(fotos_rotuladas), "--k", "1", "4", "--repeticoes", "2", "--val", "2",
          "--saida", str(out)])
    plano = json.loads((out / "plano.json").read_text(encoding="utf-8"))
    assert set(plano["conjuntos"]) == {"k1_r0", "k4_r0", "k1_r1"}   # k = reservatório: 1 repetição
    tr = AgmlTreeCrowns(out / "k4_r0", split="train")
    assert len(tr) == 4 * 4 and tr[0].bands.shape == (5, 256, 256)
    store = PseudoLabelStore(out / "k4_r0" / "copas")
    assert store.indices("train") == list(range(16)) and len(store.indices("val")) == 8
    for i in range(16):                                # a máscara e as copas são as mesmas
        ref = tr[i].mask
        lab = store.load("train", i)
        assert ((ref > 0) == (lab > 0)).all()
        ids, n = np.unique(lab[lab > 0], return_counts=True)
        assert (n >= 30).all()                         # lascas fora


def test_ajuste_fino_parte_dos_pesos_de_outro_treino(dados_falsos, tmp_path):
    import torch

    from train_student import main as treinar

    dados, pseudo, entrada = dados_falsos
    base = ["--pasta", str(dados), "--copas", str(pseudo), "--entrada", str(entrada),
            "--lote", "1", "--sem-pretreino", "--dispositivo", "cpu",
            "--saida", str(tmp_path / "runs"), "--epocas", "1",
            "--max-passos-por-epoca", "1", "--aquecimento", "1", "--paciencia", "0",
            "--peso-consistencia", "0"]
    a = treinar(["--nome", "a"] + base)
    b = treinar(["--nome", "b", "--iniciar-de", str(a / "melhor.pt"), "--lr", "0"] + base)
    wa = torch.load(a / "melhor.pt", weights_only=False)["modelo"]
    wb = torch.load(b / "melhor.pt", weights_only=False)["modelo"]
    k = next(k for k in wa if "backbone.body.layer4" in k and k.endswith("weight"))
    assert torch.allclose(wa[k], wb[k])                # lr 0: os pesos não mudaram
    assert json.loads((b / "config.json").read_text(encoding="utf-8"))["iniciar_de"]

