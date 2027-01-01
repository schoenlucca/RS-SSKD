"""Previsões de um aluno treinado noutra escala, no formato de um conjunto de avaliação.

O conjunto de calibração (data/cerrado_v2, divisão test) está na escala 0,5:
as fotos de 1000 px viram 500 px, e os rótulos também. Um aluno treinado na
escala 1,0 (docs/preregistro_escala1.md) precisa ver a foto de 1000 px. Este
script, para cada imagem do conjunto:
  1. lê as bandas do mesmo disparo e da mesma região na escala do aluno;
  2. prevê as copas nessa escala;
  3. reduz as copas para a escala do conjunto (bloco f×f -> valor mais comum)
     e grava no formato do final_test.py (--extra).

    python3 scripts/predict_at_scale.py --run runs/dt2_x1_e1_s0 --pasta data/cerrado_v2 \\
        --escala 1.0 --saida previsoes_calibracao/dt2_x1_e1_s0

Gravando em <--previsoes do final_test.py>/<nome do treino>, o final_test.py
reaproveita estas previsões (o info.json diz o modelo e a divisão) em vez de
exportar de novo na escala do conjunto.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rsskd.cerrado import find_captures, read_capture  # noqa: E402
from rsskd.coco import downscale_labels  # noqa: E402
from rsskd.data import AgmlTreeCrowns  # noqa: E402
from rsskd.evaluation import predict_crowns  # noqa: E402
from rsskd.inputs import InputSpec  # noqa: E402
from rsskd.predictions import PredictionStore, split_manifest  # noqa: E402
from rsskd.train import load_checkpoint, pick_device  # noqa: E402


def region(meta: dict, scale: float) -> tuple[int, int, int, int]:
    """(y0, x0, lado, fator) da imagem do conjunto na escala `scale`."""
    f = scale / float(meta["escala"])
    if abs(f - round(f)) > 1e-6 or round(f) < 1:
        raise ValueError(f"A escala {scale} não é múltipla inteira da do conjunto ({meta['escala']}).")
    f = round(f)
    return int(meta["y0"]) * f, int(meta["x0"]) * f, int(meta["recorte"]) * f, f


def predict_dataset(predict, dataset, origin, scale, spec, log=print) -> list[np.ndarray]:
    """Copas na escala do conjunto; predict(imagem (C, H, W)) -> etiquetas (H, W)."""
    caps: dict[str, dict] = {}
    out = []
    for i in range(len(dataset)):
        meta = dataset[i].metadata
        voo, key = meta["voo"], meta["disparo"]
        if voo not in caps:
            caps[voo] = {c.key: c for c in find_captures(Path(origin) / voo)}
        y0, x0, t, f = region(meta, scale)
        bands = read_capture(caps[voo][key], scale)[:, y0:y0 + t, x0:x0 + t]
        image = torch.from_numpy(np.ascontiguousarray(spec(bands)))
        lab = predict(image)
        small = downscale_labels(lab, f) if f > 1 else lab
        if small.shape != dataset[i].mask.shape:
            raise ValueError(f"Imagem {i}: {small.shape} na saída, {dataset[i].mask.shape} no conjunto.")
        out.append(small)
        if (i + 1) % 10 == 0:
            log(f"  {i + 1}/{len(dataset)}")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--modelo", default="melhor")
    ap.add_argument("--pasta", default="data/cerrado_v2", help="conjunto de avaliação")
    ap.add_argument("--divisao", default="test")
    ap.add_argument("--origem", default="/mnt/sdb-seagate/graduacao/datasets/projeto_cerrado")
    ap.add_argument("--escala", type=float, required=True, help="escala em que o aluno treinou")
    ap.add_argument("--saida", required=True)
    ap.add_argument("--limiar-score", type=float, default=0.5)
    ap.add_argument("--dispositivo", default="auto")
    args = ap.parse_args(argv)

    device = pick_device(args.dispositivo)
    run = Path(args.run)
    model, cfg, ckpt = load_checkpoint(run / f"{args.modelo}.pt", device)
    model.eval()
    spec = InputSpec.load(cfg["entrada"])
    ds = AgmlTreeCrowns(args.pasta, split=args.divisao)
    labs = predict_dataset(lambda im: predict_crowns(model, im, device, args.limiar_score),
                           ds, args.origem, args.escala, spec)
    store = PredictionStore(args.saida)
    for i, lab in enumerate(labs):
        store.save(args.divisao, i, lab)
    store.write_info(metodo=f"aluno {run.name} ({args.modelo}.pt, época {ckpt['epoca']}), "
                            f"previsto na escala {args.escala} e reduzido",
                     modelo=args.modelo, limiar_score=args.limiar_score, escala=args.escala,
                     imagens={args.divisao: split_manifest(ds)})
    print(f"{len(labs)} imagens. Previsões em {store.root}/")
    return store.root


if __name__ == "__main__":
    main()
