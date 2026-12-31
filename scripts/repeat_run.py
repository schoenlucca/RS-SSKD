"""Repete um treino com os mesmos parâmetros, trocando só o que for pedido.

Lê o config.json de um treino já feito e monta a mesma linha do
train_student.py. Serve para trocar o professor sem mudar mais nada do
RS-SSKD (docs/preregistro_professor_dt2.md):

    python3 scripts/repeat_run.py --base runs/cal_inteiro_s0 --nome dt2_e1_s0 \\
        --troca copas=data/pseudo/cerrado_dt2_500

`--troca professor=runs/cal_inteiro_s0/melhor.pt:runs/dt2_e1_s0/melhor.pt`
(com dois pontos) troca só aquele valor. Com --mostrar, só imprime a linha.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_student import parse_args  # noqa: E402

NAO_REPETIR = {"nome", "continuar"}


def build_argv(config: dict, name: str, swaps: dict[str, str]) -> list[str]:
    defaults = vars(parse_args(["--nome", "x"]))
    cfg = {k: v for k, v in config.items() if k in defaults}
    for key, value in swaps.items():
        key = key.replace("-", "_")
        if key not in defaults:
            raise SystemExit(f"--troca {key}: o train_student.py não tem esse parâmetro.")
        if ":" in value and not value.startswith(":"):
            old, new = value.split(":", 1)
            if str(cfg.get(key)) != old:
                raise SystemExit(f"--troca {key}: o treino base tem {cfg.get(key)!r}, não {old!r}.")
            value = new
        cfg[key] = value
    argv = ["--nome", name]
    for key, value in cfg.items():
        if key in NAO_REPETIR or value is None:
            continue
        flag = "--" + key.replace("_", "-")
        if isinstance(value, bool):
            if value:
                argv.append(flag)
        elif isinstance(value, list):
            argv += [flag] + [str(v) for v in value]
        else:
            argv += [flag, str(value)]
    return argv


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="pasta do treino a repetir (com config.json)")
    ap.add_argument("--nome", required=True)
    ap.add_argument("--troca", action="append", default=[], metavar="PARAM=VALOR")
    ap.add_argument("--mostrar", action="store_true")
    args = ap.parse_args(argv)
    config = json.loads((Path(args.base) / "config.json").read_text(encoding="utf-8"))
    swaps = dict(t.split("=", 1) for t in args.troca)
    out = build_argv(config, args.nome, swaps)
    print("train_student.py " + " ".join(out))
    if args.mostrar:
        return out
    import train_student

    train_student.main(out)
    return out


if __name__ == "__main__":
    main()
