"""Roda um Mask R-CNN do Detectron2 (ex.: Detectree2) nas fotos rotuladas e grava as copas em COCO.

É o primeiro passo da comparação com os métodos de fora (docs/comparacao.md).
O Detectree2 (Ball et al., 2023) é um Mask R-CNN do Detectron2 treinado em
copas de floresta tropical, em fotos RGB; os pesos prontos ficam no "model
garden" do projeto. Este script não depende do pacote detectree2: carrega os
pesos no Detectron2 e roda foto por foto. A saída vai para o
scripts/import_predictions.py, que leva as copas para as bandas e para a
escala do teste.

Uso, no servidor (com o Detectron2 instalado):
    python3 scripts/predict_detectron2.py --imagens rotulagem/2025-01-28/imagens \\
        --pesos modelos/detectree2.pth --saida previsoes_externas/detectree2.json \\
        --reamostrar 0.6

--reamostrar muda o tamanho das fotos antes de prever, para a resolução no
chão ficar perto da que o modelo viu no treino (o Detectree2 foi treinado
perto de 10 cm por pixel); as copas voltam ao tamanho original da foto. O
redimensionamento interno do Detectron2 (INPUT.MIN_SIZE_TEST) fica desligado,
senão ele desfaria o --reamostrar.
Escolha o fator pelo tamanho do pixel no chão das fotos, nunca olhando o
resultado no teste.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

IMAGE_EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}


def mask_polygons(mask: np.ndarray, min_points: int = 3) -> list[list[float]]:
    """Polígonos COCO ([x1, y1, x2, y2, ...]) dos contornos externos de uma máscara."""
    import cv2

    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    polys = []
    for c in contours:
        if len(c) >= min_points:
            polys.append([float(v) for v in c.reshape(-1, 2).ravel()])
    return polys


def build_predictor(args):
    """DefaultPredictor do Detectron2 com os pesos dados (uma classe: copa)."""
    from detectron2 import model_zoo
    from detectron2.config import get_cfg
    from detectron2.engine import DefaultPredictor

    cfg = get_cfg()
    if args.config_file:
        cfg.merge_from_file(args.config_file)
    else:
        cfg.merge_from_file(model_zoo.get_config_file(args.config_zoo))
    cfg.MODEL.ROI_HEADS.NUM_CLASSES = 1
    cfg.MODEL.WEIGHTS = args.pesos
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = args.limiar_score
    cfg.TEST.DETECTIONS_PER_IMAGE = args.max_copas
    cfg.MODEL.DEVICE = args.dispositivo
    # O DefaultPredictor redimensiona toda imagem para o lado menor = MIN_SIZE_TEST
    # (800 px por padrão), o que desfaria o --reamostrar: com 0, a imagem entra no
    # tamanho em que chega, e a resolução no chão é a que --reamostrar escolheu.
    cfg.INPUT.MIN_SIZE_TEST = 0
    cfg.INPUT.MAX_SIZE_TEST = 100000
    return DefaultPredictor(cfg)


def predict_folder(predictor, folder: Path, factor: float = 1.0, log=print) -> dict:
    """COCO {images, annotations, categories} das copas previstas em cada foto.

    predictor(img_bgr) devolve {"instances"} como o DefaultPredictor; nos testes,
    qualquer função com essa saída serve.
    """
    import cv2

    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXT)
    if not files:
        raise SystemExit(f"Nenhuma foto em {folder}.")
    images, anns = [], []
    for k, f in enumerate(files, start=1):
        img = cv2.imread(str(f), cv2.IMREAD_COLOR)            # BGR, como o Detectron2 espera
        if img is None:
            raise SystemExit(f"Não consegui ler {f}.")
        h, w = img.shape[:2]
        small = img if factor == 1 else cv2.resize(img, (round(w * factor), round(h * factor)),
                                                   interpolation=cv2.INTER_AREA)
        inst = predictor(small)["instances"].to("cpu")
        masks = inst.pred_masks.numpy() if len(inst) else np.zeros((0,) + small.shape[:2], bool)
        scores = inst.scores.numpy() if len(inst) else np.zeros(0)
        images.append({"id": k, "file_name": f.name, "width": w, "height": h})
        for m, s in zip(masks, scores):
            if factor != 1:
                m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
            polys = mask_polygons(m)
            if polys:
                anns.append({"id": len(anns) + 1, "image_id": k, "category_id": 1,
                             "segmentation": polys, "score": float(s), "iscrowd": 0,
                             "area": int(m.sum())})
        if k % 10 == 0 or k == len(files):
            log(f"  {k}/{len(files)} fotos, {len(anns)} copas")
    return {"images": images, "annotations": anns,
            "categories": [{"id": 1, "name": "copa"}]}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--imagens", required=True, help="pasta das fotos exportadas para rotular")
    ap.add_argument("--pesos", required=True, help="arquivo .pth do modelo (ex.: Detectree2)")
    ap.add_argument("--saida", required=True, help="COCO de saída (.json)")
    ap.add_argument("--config-zoo", default="COCO-InstanceSegmentation/mask_rcnn_R_101_FPN_3x.yaml",
                    help="configuração do model zoo do Detectron2 (a do Detectree2)")
    ap.add_argument("--config-file", default=None, help="ou um .yaml próprio do modelo")
    ap.add_argument("--reamostrar", type=float, default=1.0,
                    help="fator de tamanho antes de prever (resolução no chão)")
    ap.add_argument("--limiar-score", type=float, default=0.3,
                    help="limiar do modelo; o import_predictions.py filtra de novo")
    ap.add_argument("--max-copas", type=int, default=500)
    ap.add_argument("--dispositivo", default="cuda")
    ap.add_argument("--nome", default="Detectree2")
    args = ap.parse_args(argv)

    predictor = build_predictor(args)
    coco = predict_folder(predictor, Path(args.imagens), args.reamostrar)
    coco["info"] = {"metodo": args.nome, "pesos": args.pesos, "reamostrar": args.reamostrar,
                    "limiar_score": args.limiar_score,
                    "criado_em": datetime.now().isoformat(timespec="seconds")}
    out = Path(args.saida)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(coco), encoding="utf-8")
    print(f"{len(coco['images'])} fotos, {len(coco['annotations'])} copas em {out}")


if __name__ == "__main__":
    sys.exit(main())
