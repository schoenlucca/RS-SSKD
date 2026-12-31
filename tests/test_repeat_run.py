"""scripts/repeat_run.py: a mesma linha do treino base, com só a troca pedida."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_run import build_argv  # noqa: E402
from train_student import parse_args  # noqa: E402


def _base(**kw):
    a = parse_args(["--nome", "cal_inteiro_kd_s1", "--copas", "data/pseudo/cerrado_v3_500",
                    "--professor", "runs/cal_inteiro_s1/melhor.pt", "--lote", "1", "--amp",
                    "--salvar-epocas", "2", "3", "--regra-C", "2"])
    return vars(a) | {"etapa": 2, "professor_epoca": 3} | kw


def test_mesmos_parametros_menos_a_troca():
    cfg = _base()
    argv = build_argv(cfg, "dt2_e2_s1", {"copas": "data/pseudo/cerrado_dt2_500",
                                          "professor": "runs/cal_inteiro_s1/melhor.pt:"
                                                       "runs/dt2_e1_s1/melhor.pt"})
    novo = vars(parse_args(argv))
    mudou = {k for k in novo if novo[k] != cfg[k]}
    assert mudou == {"nome", "copas", "professor"}
    assert novo["professor"] == "runs/dt2_e1_s1/melhor.pt" and novo["amp"] is True


def test_troca_errada_e_recusada():
    with pytest.raises(SystemExit):
        build_argv(_base(), "x", {"professor": "runs/outro/melhor.pt:runs/y/melhor.pt"})
    with pytest.raises(SystemExit):
        build_argv(_base(), "x", {"nao_existe": "1"})
