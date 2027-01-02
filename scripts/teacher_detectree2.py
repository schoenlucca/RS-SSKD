"""Professor Detectree2: as copas do Detectree2 nos voos de treino, como pseudo-rótulos.

O RS-SSKD (aluno Mask R-CNN multiespectral, consistência e autodestilação)
não depende de qual professor gera as copas. Este script troca o TEBAKA pelo
Detectree2 (Ball et al., 2023), um Mask R-CNN pré-treinado em copas de
floresta tropical, em fotos RGB, sem nenhum rótulo do Cerrado
(docs/preregistro_professor_dt2.md).

Para cada imagem de um conjunto do prepare_cerrado.py (de preferência o de
foto inteira, data/cerrado_v2_500):
  1. lê a foto RGB do mesmo disparo (_D.JPG) e as bandas;
  2. roda o Detectree2 na foto RGB (escala e limiar escolhidos na calibração);
  3. leva as copas da foto RGB para as bandas (o deslocamento medido por
     correlação de fase, como na rotulagem), reduz para a escala do modelo e
     recorta como o recorte do conjunto;
  4. grava no formato das copas do TEBAKA, para o --copas do train_student.py.

Uso (no servidor, onde o Detectron2 está instalado):
    python3 scripts/teacher_detectree2.py --pasta data/cerrado_v2_500 \\
        --pesos modelos/detectree2.pth --reamostrar 1.0 --limiar-score 0.3 \\
        --saida data/pseudo/cerrado_dt2_500 --divisoes train val
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from import_predictions import shift_labels  # noqa: E402
from rsskd.cerrado import BAND_ORDER, find_captures, read_capture  # noqa: E402
from rsskd.coco import downscale_labels  # noqa: E402
from rsskd.data import AgmlTreeCrowns  # noqa: E402
from rsskd.labeling import load_rgb, rgb_offset  # noqa: E402
from rsskd.pseudolabels import PARAMS_FILE, PseudoLabelStore  # noqa: E402


def masks_to_labels(masks: np.ndarray, scores: np.ndarray, min_score: float,
                    max_score: float = np.inf) -> np.ndarray:
    """Etiquetas 1..N das máscaras com min_score <= score < max_score; onde
    duas se sobrepõem, fica a de score maior (a mais confiante)."""
    h, w = masks.shape[1:] if len(masks) else (0, 0)
    out = np.zeros((h, w), np.int32)
    k = 0
    for i in np.argsort(-scores):
        if scores[i] >= max_score:
            continue
        if scores[i] < min_score:
            break
        free = masks[i] & (out == 0)
        if free.any():
            k += 1
            out[free] = k
    return out


def predict_labels(predictor, rgb: np.ndarray, factor: float, min_score: float,
                   max_score: float = np.inf) -> np.ndarray:
    """Copas do Detectree2 na foto RGB (H, W, 3), no tamanho da foto."""
    import cv2

    h, w = rgb.shape[:2]
    bgr = rgb[..., ::-1].copy()                              # o Detectron2 espera BGR
    small = bgr if factor == 1 else cv2.resize(bgr, (round(w * factor), round(h * factor)),
                                               interpolation=cv2.INTER_AREA)
    inst = predictor(small)["instances"].to("cpu")
    if not len(inst):
        return np.zeros((h, w), np.int32)
    masks = inst.pred_masks.numpy()
    if factor != 1:
        masks = np.stack([cv2.resize(m.astype(np.uint8), (w, h),
                                     interpolation=cv2.INTER_NEAREST) > 0 for m in masks])
    return masks_to_labels(masks, inst.scores.numpy(), min_score, max_score)


def crop_tile(labels: np.ndarray, y0: int, x0: int, tile: int) -> np.ndarray:
    """O recorte (y0, x0, tile) das etiquetas, renumerado 1..N."""
    t = labels[y0:y0 + tile, x0:x0 + tile]
    ids = np.unique(t[t > 0])
    lut = np.zeros(int(labels.max()) + 1, np.int32)
    lut[ids] = np.arange(1, len(ids) + 1)
    return lut[t]


def generate(dataset_dir, out_dir, predictor, splits, origin, factor, min_score,
             min_area=10, info=None, log=print, max_score=np.inf) -> dict:
    """max_score finito: grava só as detecções incertas, com
    min_score <= score < max_score, para o --ignorar do train_student.py."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    params = {"professor": {"tipo": "Detectree2", **(info or {}), "reamostrar": factor,
                            "limiar_score": min_score}
                           | ({"limiar_score_max": max_score} if np.isfinite(max_score) else {}),
              "criado_em": datetime.now().isoformat(timespec="seconds")}
    p = out / PARAMS_FILE
    if p.exists():
        old = json.loads(p.read_text(encoding="utf-8"))["professor"]
        if old != params["professor"]:
            raise SystemExit(f"{out} já tem outro professor ({old}); use outra --saida.")
    p.write_text(json.dumps(params, indent=2, ensure_ascii=False), encoding="utf-8")
    store = PseudoLabelStore(out)
    gi = BAND_ORDER.index("G")
    counts = {}
    for split in splits:
        ds = AgmlTreeCrowns(dataset_dir, split=split)
        done = set(store.indices(split))
        caps: dict[str, dict] = {}
        cache: dict[str, np.ndarray] = {}                    # um disparo vira vários recortes
        n = 0
        for i in range(len(ds)):
            if i in done:
                continue
            meta = ds[i].metadata
            voo, key = meta["voo"], meta["disparo"]
            scale, tile = float(meta["escala"]), int(meta["recorte"])
            if key not in cache:
                if voo not in caps:
                    caps[voo] = {c.key: c for c in find_captures(Path(origin) / voo)}
                cap = caps[voo][key]
                bands = read_capture(cap, 1.0)
                rgb = load_rgb(cap, bands.shape[1:])
                dy, dx = rgb_offset(rgb, bands[gi])
                full = shift_labels(predict_labels(predictor, rgb, factor, min_score, max_score),
                                    dy, dx)
                cache = {key: downscale_labels(full, round(1 / scale), min_area)}
            lab = crop_tile(cache[key], int(meta["y0"]), int(meta["x0"]), tile)
            store.save(split, i, lab)
            n += 1
            if n % 25 == 0:
                log(f"  {split}: {n} imagens")
        counts[split] = n
        log(f"{split}: {len(ds)} imagens ({n} geradas agora)")
    return counts


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pasta", default="data/cerrado_v2_500", help="conjunto do prepare_cerrado.py")
    ap.add_argument("--origem", default="/mnt/sdb-seagate/graduacao/datasets/projeto_cerrado",
                    help="pasta dos voos")
    ap.add_argument("--divisoes", nargs="+", default=["train", "val"])
    ap.add_argument("--pesos", required=True)
    ap.add_argument("--reamostrar", type=float, default=1.0)
    ap.add_argument("--limiar-score", type=float, default=0.3)
    ap.add_argument("--saida", required=True)
    ap.add_argument("--dispositivo", default=None, help="cuda ou cpu; padrão: cuda se houver")
    ap.add_argument("--ignorar-abaixo-de", type=float, default=None, metavar="S",
                    help="grava só as copas incertas, com S <= score < --limiar-score, "
                         "para o --ignorar do train_student.py")
    ap.add_argument("--config-zoo", default="COCO-InstanceSegmentation/mask_rcnn_R_101_FPN_3x.yaml")
    args = ap.parse_args(argv)

    import torch
    from predict_detectron2 import build_predictor

    if args.dispositivo is None:
        args.dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Detectree2 em {args.dispositivo}, escala {args.reamostrar}, limiar {args.limiar_score}")

    low = args.ignorar_abaixo_de
    pred = build_predictor(SimpleNamespace(config_file=None, config_zoo=args.config_zoo,
                                           pesos=args.pesos,
                                           limiar_score=args.limiar_score if low is None else low,
                                           max_copas=500, dispositivo=args.dispositivo))
    if low is None:
        counts = generate(args.pasta, args.saida, pred, args.divisoes, args.origem,
                          args.reamostrar, args.limiar_score, info={"pesos": args.pesos})
    else:
        counts = generate(args.pasta, args.saida, pred, args.divisoes, args.origem,
                          args.reamostrar, low, info={"pesos": args.pesos},
                          max_score=args.limiar_score)
    print(f"Pronto: {counts}. Copas do professor Detectree2 em {args.saida}/")


if __name__ == "__main__":
    main()
