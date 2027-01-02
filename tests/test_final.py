"""Avaliação final no teste (scripts/final_test.py)."""

import pytest

pytest.importorskip("torch")
from test_train import dados_falsos  # noqa: E402,F401  (fixture)


def test_avaliacao_final_com_sementes(dados_falsos, tmp_path):
    from final_test import main as final
    from run_seeds import main as rodar

    dados, pseudo, entrada = dados_falsos
    comum = ["--pasta", str(dados), "--copas", str(pseudo), "--entrada", str(entrada),
             "--lote", "1", "--sem-pretreino", "--dispositivo", "cpu",
             "--saida", str(tmp_path / "runs"), "--epocas", "1",
             "--max-passos-por-epoca", "1", "--paciencia", "0", "--peso-consistencia", "0"]
    rodar(["--nome", "m", "--sementes", "0", "1", "--"] + comum)
    args = [f"Aluno={tmp_path / 'runs' / 'm_s*'}", "--split", "val", "--pasta", str(dados),
            "--copas", str(pseudo), "--previsoes", str(tmp_path / "prev"),
            "--saida", str(tmp_path / "saidas"), "--dispositivo", "cpu", "--bootstrap", "200"]
    resumos, comparacoes = final(args)
    assert list(resumos) == ["TEBAKA", "Aluno"] and len(resumos["Aluno"]) == 2
    assert "Aluno" in comparacoes
    md = (tmp_path / "saidas" / "final_val.md").read_text(encoding="utf-8")
    assert "| TEBAKA | 1 |" in md and "| Aluno | 2 |" in md
    assert "F1 (IoU 0,75)" in md and "IoU pixel" in md
    assert "f1_iou25" in resumos["Aluno"][0]
    assert not (tmp_path / "saidas" / "registro_teste.csv").exists()   # só no teste
    # Rodar de novo não exporta de novo.
    antes = (tmp_path / "prev" / "m_s0" / "info.json").stat().st_mtime
    final(args)
    assert (tmp_path / "prev" / "m_s0" / "info.json").stat().st_mtime == antes
    with pytest.raises(FileNotFoundError, match="Nenhum treino"):
        final(["Outro=" + str(tmp_path / "runs" / "zzz*")] + args[1:])
    # Diferença entre dois métodos (o professor estocástico contra o fixo, no artigo).
    final(args + ["--comparar", "Aluno", "TEBAKA"])
    import json
    js = json.loads((tmp_path / "saidas" / "final_val.json").read_text(encoding="utf-8"))
    assert "Aluno − TEBAKA" in js["comparacoes"]
    assert js["comparacoes"]["Aluno − TEBAKA"]["diferenca"] == pytest.approx(
        js["diferenca_f1_tebaka"]["Aluno"]["diferenca"])
    outras = js["comparacoes"]["Aluno − TEBAKA"]["outras"]
    assert set(outras) == {"f1_iou25", "f1_iou75", "iou_copa", "iou_pixel", "erro_contagem"}
    assert "Erro de contagem (menor é melhor)" in (tmp_path / "saidas" / "final_val.md").read_text(
        encoding="utf-8")
    with pytest.raises(SystemExit):
        final(args + ["--comparar", "Aluno", "Nenhum"])


def test_outras_metricas_na_escala_de_uma_semente():
    # 2 sementes contra 1 método: erro de contagem e IoU são médias, não somas.
    from final_test import compare_other

    from rsskd.evaluation import CrownMetrics
    import numpy as np

    ref = np.zeros((8, 8), np.int32)
    ref[:4, :4], ref[4:, 4:] = 1, 2
    so_um = ref.copy()
    so_um[ref == 2] = 0
    def metr(preds):
        m = CrownMetrics(extra_thr=(0.25, 0.75))
        for i, p in enumerate(preds):
            m.add(p, ref, index=i)
        return m
    a = [metr([ref, so_um, ref]), metr([ref, so_um, ref])]      # erra 1 copa na imagem 1
    b = [metr([so_um, so_um, so_um])]                           # erra 1 copa em todas
    d = compare_other(a, b, 500)
    assert d["erro_contagem"]["diferenca"] == pytest.approx(-2 / 3)
    assert d["iou_copa"]["diferenca"] == pytest.approx(0.0)
    assert d["f1_iou25"]["diferenca"] > 0


def test_bootstrap_de_medias_ignora_nan():
    from rsskd.stats import paired_bootstrap_mean
    import numpy as np

    d = paired_bootstrap_mean([1.0, 2.0, np.nan, 4.0], [0.0, 1.0, 5.0, 3.0], 500)
    assert d["diferenca"] == pytest.approx(1.0) and d["n"] == 3 and d["inf"] == d["sup"] == 1.0


def test_sementes_somadas_por_imagem():
    from final_test import pooled_rows

    from rsskd.evaluation import CrownMetrics
    import numpy as np

    ref = np.zeros((8, 8), np.int32)
    ref[:4, :4] = 1
    a, b = CrownMetrics(), CrownMetrics()
    a.add(ref, ref, index=0)
    b.add(np.zeros_like(ref), ref, index=0)
    (linha,) = pooled_rows([a, b])
    assert linha["tp"] == 1 and linha["fn"] == 1 and linha["n_ref"] == 2


def test_registro_do_teste_com_motivo(tmp_path):
    import csv

    from final_test import append_registry

    log = tmp_path / "registro_teste.csv"
    # Registro antigo, de antes da coluna motivo.
    log.write_text("data,modelo,metodos\n2026-11-16T14:36:05,melhor + TTA,X\n", encoding="utf-8")
    antes = append_registry(log, ["2026-11-17T10:00:00", "melhor + TTA", "X",
                                  "mesmas previsões, colunas novas"])
    assert antes == 1
    linhas = list(csv.reader(open(log, encoding="utf-8")))
    assert linhas[0] == ["data", "modelo", "metodos", "motivo"]
    assert linhas[1][3] == "" and linhas[2][3] == "mesmas previsões, colunas novas"
