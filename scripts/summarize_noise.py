"""Junta o experimento de ruído (docs/preregistro_ruido.md) numa tabela e numa figura.

Lê saidas/ruido/<modo>_<taxa>/teste_final.json, que o final_test.py grava
para cada professor com ruído, e escreve:

    saidas/ruido/resumo.md    F1 do professor e do aluno contra a referência,
                              e o ganho do aluno com IC 95%, por modo e taxa;
    saidas/ruido/ruido.pdf    F1 contra a taxa de erro, professor tracejado e
                              aluno contínuo, um painel por modo (e .png).

Uso:
    python scripts/summarize_noise.py
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

LABELS = {"aleatorio": "Erro aleatório (apagar, partir, fundir)",
          "sistematico": "Erro sistemático (partir as maiores)"}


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
                     "n": len(al), "ganho": g["diferenca"], "inf": g["inf"],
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


def figure(rows, out: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    modes = [m for m in LABELS if any(r["modo"] == m for r in rows)]
    fig, axes = plt.subplots(1, len(modes), figsize=(3.4 * len(modes), 2.8), sharey=True,
                             squeeze=False)
    for ax, m in zip(axes[0], modes):
        rs = [r for r in rows if r["modo"] == m]
        x = [r["taxa"] for r in rs]
        ax.plot(x, [r["professor"] for r in rs], "--o", color="0.45", label="Professor", ms=4)
        ax.errorbar(x, [r["aluno"] for r in rs], yerr=[r["aluno_dp"] for r in rs], fmt="-o",
                    color="#1f5fa8", label="Aluno", ms=4, capsize=2)
        ax.set_title(LABELS[m], fontsize=8)
        ax.set_xlabel("Taxa de erro do professor", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.3, lw=0.5)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0][0].set_ylabel("F1 contra a referência", fontsize=8)
    axes[0][0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out / f"ruido.{ext}", dpi=200)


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
