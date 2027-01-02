"""Aluno ruidoso: aumento forte (rsskd/augment.py) e regiões ignoradas (rsskd/ignore.py)."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from test_train import dados_falsos  # noqa: E402,F401  (fixture)


def test_aumento_forte_mexe_nas_cores_e_nao_nas_copas():
    from rsskd.augment import StrongAugment

    torch.manual_seed(0)
    bands = np.random.default_rng(0).uniform(0.1, 0.5, (4, 16, 16)).astype(np.float32)
    crowns = np.zeros((16, 16), np.int32)
    crowns[2:6, 3:9] = 1
    b, c = StrongAugment(gain=0.2, noise=0.05)(bands, crowns)
    assert b.shape == bands.shape and (b >= 0).all()
    assert c.sum() == crowns.sum() and set(np.unique(c)) == {0, 1}   # só gira
    # As mesmas posições nas bandas e nas copas: o que era copa continua copa.
    assert not np.allclose(np.sort(b.ravel()), np.sort(bands.ravel()))


def _modelo():
    from rsskd.detector import build_student
    from rsskd.ignore import enable_ignore

    m = build_student(6, pretrained_backbone=False, image_size=64)
    enable_ignore(m)
    return m


def test_rpn_descarta_ancoras_de_fundo_nas_regioes_ignoradas():
    m = _modelo()
    anchors = [torch.tensor([[0., 0., 10., 10.], [40., 40., 50., 50.], [20., 20., 30., 30.]])]
    alvo = {"boxes": torch.tensor([[0., 0., 10., 10.]]), "labels": torch.tensor([1]),
            "ignore_boxes": torch.tensor([[40., 40., 50., 50.]])}
    labels, _ = m.rpn.assign_targets_to_anchors(anchors, [alvo])
    assert labels[0].tolist() == [1.0, -1.0, 0.0]       # copa, ignorada, fundo
    sem = {k: v for k, v in alvo.items() if k != "ignore_boxes"}
    labels, _ = m.rpn.assign_targets_to_anchors(anchors, [sem])
    assert labels[0].tolist() == [1.0, 0.0, 0.0]


def test_roi_tira_propostas_de_fundo_nas_regioes_ignoradas():
    m = _modelo()
    props = [torch.tensor([[40., 40., 50., 50.], [20., 20., 30., 30.]])]
    alvo = {"boxes": torch.tensor([[0., 0., 10., 10.]]), "labels": torch.tensor([1]),
            "masks": torch.zeros((1, 64, 64), dtype=torch.uint8),
            "ignore_boxes": torch.tensor([[40., 40., 50., 50.]])}
    p, matched, labels, regs = m.roi_heads.select_training_samples(props, [alvo])
    caixas = p[0].tolist()
    assert [40., 40., 50., 50.] not in caixas                 # a ignorada saiu
    assert [0., 0., 10., 10.] in caixas                        # a copa do professor ficou
    assert len(p[0]) == len(labels[0]) == len(matched[0]) == len(regs[0])


def test_dataset_leva_as_regioes_ignoradas_e_treina(dados_falsos, tmp_path):
    from rsskd.augment import StrongAugment
    from rsskd.dataset import CrownDataset
    from rsskd.inputs import InputSpec
    from rsskd.pseudolabels import PseudoLabelStore
    from train_student import main as treinar

    dados, pseudo, entrada = dados_falsos
    ign = PseudoLabelStore(tmp_path / "ignorar")
    for split in ("train", "val"):
        for i in range(2):
            lab = np.zeros((64, 64), np.int32)
            lab[40:55, 40:55] = 1                      # uma copa incerta
            lab[12:20, 12:20] = 2                      # sob a copa do professor: a copa vence
            ign.save(split, i, lab)
    ds = CrownDataset("train", pseudo, InputSpec.load(entrada), dataset_dir=dados,
                      transform=StrongAugment(), ignore_dir=tmp_path / "ignorar")
    _, alvo = ds[0]
    assert alvo["boxes"].shape == (1, 4) and alvo["ignore_boxes"].shape == (1, 4)
    x0, y0, x1, y1 = alvo["ignore_boxes"][0].tolist()
    assert (x1 - x0, y1 - y0) == (15, 15)
    treinar(["--nome", "ign", "--pasta", str(dados), "--copas", str(pseudo),
             "--entrada", str(entrada), "--lote", "1", "--sem-pretreino", "--dispositivo", "cpu",
             "--saida", str(tmp_path / "runs"), "--epocas", "1", "--max-passos-por-epoca", "2",
             "--paciencia", "0", "--peso-consistencia", "0", "--aumento", "forte",
             "--ignorar", str(tmp_path / "ignorar")])
    assert (tmp_path / "runs" / "ign" / "melhor.pt").exists()
