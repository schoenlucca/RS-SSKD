"""Grava um professor com erro conhecido, no formato das copas do TEBAKA.

Parte das copas da referência do AgML e estraga cada imagem com
rsskd/noise.py. O resultado vai para uma pasta igual às de
generate_pseudolabels.py, e o train_student.py e o final_test.py a usam pelo
--copas como se fosse o TEBAKA. O experimento todo está em
docs/preregistro_ruido.md.

Uso:
    python scripts/make_noisy_teacher.py --modo aleatorio --taxa 0.4
    python scripts/make_noisy_teacher.py --modo sistematico --taxa 0.4
    python scripts/make_noisy_teacher.py --modo aleatorio --taxa 0     # professor perfeito

Saída padrão: data/pseudo/ruido/<modo>_<taxa>/ (train, val e test).
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rsskd.data import DEFAULT_DIR, AgmlTreeCrowns, mask_to_instances  # noqa: E402
from rsskd.evaluation import CrownMetrics  # noqa: E402
from rsskd.noise import MODES, corrupt  # noqa: E402
from rsskd.pseudolabels import PARAMS_FILE, PseudoLabelStore  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--modo", required=True, choices=MODES)
    ap.add_argument("--taxa", type=float, required=True)
    ap.add_argument("--semente", type=int, default=0, help="semente do ruído (não do treino)")
    ap.add_argument("--pasta", default=str(DEFAULT_DIR))
    ap.add_argument("--saida", default=None)
    ap.add_argument("--divisoes", nargs="+", default=["train", "val", "test"])
    args = ap.parse_args(argv)

    out = Path(args.saida or f"data/pseudo/ruido/{args.modo}_{args.taxa:g}")
    params = {"professor": {"tipo": "referência AgML com ruído", "modo": args.modo,
                            "taxa": args.taxa, "semente": args.semente},
              "criado_em": datetime.now().isoformat(timespec="seconds")}
    p = out / PARAMS_FILE
    if p.exists() and json.loads(p.read_text(encoding="utf-8"))["professor"] != params["professor"]:
        raise SystemExit(f"{out} já tem outro professor; use outra --saida.")
    out.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(params, indent=2, ensure_ascii=False), encoding="utf-8")
    store = PseudoLabelStore(out)

    offset = {"train": 0, "val": 100_000, "test": 200_000}   # ruído diferente por divisão
    for split in args.divisoes:
        ds = AgmlTreeCrowns(args.pasta, split=split)
        m = CrownMetrics()
        n_ref = n_noisy = 0
        for i in range(len(ds)):
            ref = mask_to_instances(ds[i].mask)
            noisy = corrupt(ref, args.modo, args.taxa, args.semente, offset.get(split, 0) + i)
            store.save(split, i, noisy)
            m.add(noisy, ref, index=i)
            n_ref += int(ref.max())
            n_noisy += int(noisy.max())
        s = m.summary()
        print(f"{split}: {len(ds)} imagens, {n_ref} copas na referência, {n_noisy} no professor; "
              f"F1 do professor contra a referência {s['f1']:.3f}")
    print(f"Professor com ruído em {out}/")


if __name__ == "__main__":
    main()
