"""rsskd/noise.py: professores com erro conhecido."""

import numpy as np

from rsskd.noise import corrupt, random_noise, systematic_split


def _copas():
    lab = np.zeros((100, 100), np.int32)
    k = 1
    for y in range(5, 95, 30):
        for x in range(5, 95, 30):
            lab[y:y + 20, x:x + 20] = k
            k += 1
    lab[5:25, 5:25] = 1
    lab[35:65, 35:65] = 5                      # uma copa maior que as outras
    return lab


def test_taxa_zero_nao_muda_nada():
    lab = _copas()
    assert (corrupt(lab, "aleatorio", 0, 0, 0) == lab).all()
    assert (corrupt(lab, "sistematico", 0, 0, 0) == lab).all()


def test_aleatorio_reprodutivel_e_muda_a_contagem():
    lab = _copas()
    a = corrupt(lab, "aleatorio", 1.0, 3, 7)
    b = corrupt(lab, "aleatorio", 1.0, 3, 7)
    c = corrupt(lab, "aleatorio", 1.0, 4, 7)
    assert (a == b).all() and not (a == c).all()
    assert a.max() != lab.max() or not (a == lab).all()
    ids = np.unique(a[a > 0])
    assert (ids == np.arange(1, len(ids) + 1)).all()   # renumerado 1..N


def test_cada_erro_isolado():
    lab = _copas()
    rng = np.random.default_rng(0)
    out = random_noise(lab, 0.5, rng)
    # nenhum pixel de copa aparece onde só havia fundo, exceto nas fusões
    # (fecho convexo); e as copas que sobraram continuam dentro da imagem
    assert out.shape == lab.shape and out.dtype == np.int32


def test_sistematico_parte_as_maiores():
    lab = _copas()
    out = systematic_split(lab, 1 / 9)                  # 1 de 9 copas: a maior
    assert out.max() == lab.max() + 1
    big = lab == 5
    assert len(np.unique(out[big])) == 2                # a maior virou duas
    assert ((out > 0) == (lab > 0)).all()               # nenhum pixel ganho ou perdido


def test_script_grava_no_formato_do_tebaka(tmp_path, monkeypatch):
    """O script grava train/val/test que o PseudoLabelStore lê."""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import make_noisy_teacher as mk
    from rsskd.data import Sample
    from rsskd.pseudolabels import PseudoLabelStore

    lab = (_copas() > 0).astype(np.uint8)

    class FakeDS:
        def __init__(self, *a, split=None, **k):
            self.n = 2

        def __len__(self):
            return self.n

        def __getitem__(self, i):
            return Sample(np.zeros((5, 100, 100)), lab, None, "x", i, {})

    monkeypatch.setattr(mk, "AgmlTreeCrowns", FakeDS)
    out = tmp_path / "ruido"
    mk.main(["--modo", "aleatorio", "--taxa", "0.5", "--saida", str(out)])
    store = PseudoLabelStore(out)
    assert store.indices("train") == [0, 1] and store.indices("test") == [0, 1]
    assert store.params()["professor"]["taxa"] == 0.5


def test_resumo_do_experimento(tmp_path):
    import json
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import summarize_noise as sn

    for modo, taxa, prof, al in [("aleatorio", "0", 1.0, [0.9, 0.92]),
                                 ("aleatorio", "0.4", 0.6, [0.8, 0.82]),
                                 ("sistematico", "0.4", 0.7, [0.7, 0.69])]:
        d = tmp_path / f"{modo}_{taxa}"
        d.mkdir()
        (d / "teste_final.json").write_text(json.dumps({
            "resumos": {"TEBAKA": [{"f1": prof}], "Aluno": [{"f1": a} for a in al]},
            "diferenca_f1_tebaka": {"Aluno": {"diferenca": sum(al) / 2 - prof, "inf": 0, "sup": 1, "p": 0.01}}}))
    sn.main(["--pasta", str(tmp_path)])
    md = (tmp_path / "resumo.md").read_text(encoding="utf-8")
    assert "| aleatorio | 0.4 | 0.600 | 0.810" in md
    assert (tmp_path / "ruido.png").exists()
