"""Junta o experimento de ruído (docs/preregistro_ruido.md) numa tabela e numa figura.

Lê saidas/ruido/<modo>_<taxa>/teste_final.json, que o final_test.py grava
para cada professor com ruído, e escreve:

    saidas/ruido/resumo.md    F1 do professor e do aluno contra a referência,
                              e o ganho do aluno com IC 95%, por modo e taxa;
    saidas/ruido/ruido.pdf    a figura do artigo (uma coluna, em inglês): F1
                              contra a taxa de erro, professor tracejado, aluno
                              contínuo com cada semente em ponto claro (e .png).

Uso:
    python scripts/summarize_noise.py
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

def collect(root: Path, student: str = "Aluno"):
    rows = []
    for f in sorted(root.glob("*/teste_final.json")):
        modo, _, taxa = f.parent.name.rpartition("_")
        d = json.loads(f.read_text(encoding="utf-8"))
        prof = d["resumos"]["TEBAKA"][0]["f1"]
        al = [s["f1"] for s in d["resumos"][student]]
        g = d["diferenca_f1_tebaka"][student]
        rows.append({"modo": modo, "taxa": float(taxa), "professor": prof,
                     "aluno": statistics.mean(al),
                     "aluno_dp": statistics.stdev(al) if len(al) > 1 else 0.0,
                     "n": len(al), "sementes": al, "ganho": g["diferenca"], "inf": g["inf"],
                     "sup": g["sup"], "p": g["p"]})
    return sorted(rows, key=lambda r: (r["modo"], r["taxa"]))


def table(rows) -> str:
    lines = ["Experimento de ruído no AgML (teste, 60 imagens): F1 contra a referência, IoU 0,5.",
             "", "| Erro | Taxa | Professor | Aluno (média ± dp) | Ganho do aluno [IC 95%] | p |",
             "|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['modo']} | {r['taxa']:g} | {r['professor']:.3f} | "
                     f"{r['aluno']:.3f} ± {r['aluno_dp']:.3f} (n={r['n']}) | "
                     f"{r['ganho']:+.3f} [{r['inf']:.3f}; {r['sup']:.3f}] | {r['p']:.3f} |")
    return "\n".join(lines) + "\n"


PANELS = {"aleatorio": "Random errors",
          "sistematico": "Systematic error"}


def figure(rows, out: Path, width_in: float = 3.5):
    """Uma coluna do artigo (3,5 in): professor tracejado, aluno contínuo pela
    média das sementes, com cada semente como ponto claro. O professor sem erro
    (taxa 0) é o mesmo nos dois modos e começa as duas curvas."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 8,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "xtick.direction": "out", "ytick.direction": "out",
                         "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 400,
                         "savefig.bbox": "tight", "axes.titlelocation": "left"})
    teacher_c, student_c = "#6B6B6B", "#1F5FA8"
    clean = next((r for r in rows if r["modo"] == "aleatorio" and r["taxa"] == 0), None)
    modes = [m for m in PANELS if any(r["modo"] == m for r in rows)]
    fig, axes = plt.subplots(1, len(modes), figsize=(width_in, 2.3), sharey=True,
                             squeeze=False, gridspec_kw={"wspace": 0.08})
    for k, (ax, m) in enumerate(zip(axes[0], modes)):
        rs = [r for r in rows if r["modo"] == m]
        if clean is not None and m != "aleatorio":
            rs.append(clean)
        rs.sort(key=lambda r: r["taxa"])
        x = [r["taxa"] for r in rs]
        ax.plot(x, [r["professor"] for r in rs], "--o", color=teacher_c, ms=3.5, lw=1.2,
                label="Teacher")
        for r in rs:
            ax.scatter([r["taxa"]] * len(r["sementes"]), r["sementes"], s=9,
                       color=student_c, alpha=0.35, lw=0, zorder=2)
        ax.plot(x, [r["aluno"] for r in rs], "-s", color=student_c, ms=3.5, lw=1.4,
                label="Student (mean of 3 seeds)", zorder=3)
        ax.set_title(PANELS[m])
        ax.set_xlabel("Teacher error rate")
        ax.set_xticks([0, 0.2, 0.4, 0.6])
        ax.set_xlim(-0.04, 0.64)
        ax.grid(axis="y", alpha=0.3, lw=0.5)
        if k:
            ax.tick_params(labelleft=False)
    axes[0][0].set_ylabel("F1 vs. reference")
    axes[0][0].set_ylim(0.3, 1.04)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncols=2, frameon=False,
               bbox_to_anchor=(0.5, -0.2))
    for ext in ("pdf", "png"):
        fig.savefig(out / f"ruido.{ext}")
    return fig


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pasta", default="saidas/ruido")
    ap.add_argument("--aluno", default="Aluno", help="nome do método no final_test")
    args = ap.parse_args(argv)
    root = Path(args.pasta)
    rows = collect(root, args.aluno)
    if not rows:
        raise SystemExit(f"Nada em {root}/*/teste_final.json.")
    md = table(rows)
    (root / "resumo.md").write_text(md, encoding="utf-8")
    figure(rows, root)
    print(md)
    print(f"Tabela e figura em {root}/")


if __name__ == "__main__":
    main()
