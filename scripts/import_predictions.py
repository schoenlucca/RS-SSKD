"""Traz as previsões de outro método (SAM, Detectree2, OAM-TCD...) para o formato do teste.

Os métodos de fora rodam nas mesmas imagens que foram rotuladas à mão (as
fotos RGB de scripts/export_for_labeling.py), e devolvem copas em pixels
dessas fotos. Este script faz com elas exatamente o que o import_labels.py
fez com os rótulos: desloca da foto RGB para as bandas (o "desloc" medido na
exportação), reduz para a escala do modelo e grava na ordem do teste. Assim
os métodos de fora e os nossos são medidos pelo mesmo final_test.py, contra a
mesma referência, sem nenhuma conversão à parte.

Duas entradas possíveis:
  --coco PREV.json    COCO com uma anotação por copa prevista ("segmentation"
                      em polígonos; "score" opcional, filtrado por
                      --limiar-score). É o que scripts/predict_detectron2.py grava.
  --mascaras PASTA    uma imagem de etiquetas por foto (PNG de 16 bits ou .npy,
                      0 = fundo, 1..N = copas), com o mesmo nome da foto
                      exportada (a.png -> a.png ou a.npy), no tamanho da foto.

Uso, no servidor:
    python3 scripts/import_predictions.py --coco previsoes_externas/detectree2.json \\
        --pasta data/cerrado_v2 --divisao test --nome "Detectree2" \\
        --saida previsoes/detectree2_calib
    python3 scripts/final_test.py "Etapa 2=runs/cerrado_v3_kd_s*" \\
        --extra "Detectree2=previsoes/detectree2_calib" --pasta data/cerrado_v2 ...
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rsskd.coco import downscale_labels, original_name, rasterize  # noqa: E402
from rsskd.data import AgmlTreeCrowns  # noqa: E402
from rsskd.predictions import PredictionStore, split_manifest  # noqa: E402


def coco_predictions(path: str | Path, min_score: float) -> tuple[dict, dict]:
    """({nome da foto: [anotações]}, {nome: (altura, largura)}) de um COCO de previsões."""
    coco = json.loads(Path(path).read_text(encoding="utf-8"))
    names = {im["id"]: original_name(im["file_name"]) for im in coco["images"]}
    sizes = {original_name(im["file_name"]): (im["height"], im["width"]) for im in coco["images"]}
    anns: dict[str, list] = {n: [] for n in names.values()}
    for a in coco.get("annotations", []):
        if a.get("score", 1.0) >= min_score:
            anns[names[a["image_id"]]].append(a)
    return anns, sizes


def mask_file(folder: Path, name: str) -> Path | None:
    stem = Path(name).stem
    for cand in (folder / name, folder / f"{stem}.png", folder / f"{stem}.npy"):
        if cand.exists():
            return cand
    return None


def read_mask(path: Path) -> np.ndarray:
    if path.suffix == ".npy":
        return np.load(path).astype(np.int32)
    from PIL import Image

    return np.asarray(Image.open(path)).astype(np.int32)


def shift_labels(labels: np.ndarray, dy: float, dx: float) -> np.ndarray:
    """Etiquetas deslocadas por (dy, dx) pixels, arredondado, com zero nas bordas."""
    dy, dx = int(round(dy)), int(round(dx))
    out = np.zeros_like(labels)
    h, w = labels.shape
    ys, yd = (slice(0, h - dy), slice(dy, h)) if dy >= 0 else (slice(-dy, h), slice(0, h + dy))
    xs, xd = (slice(0, w - dx), slice(dx, w)) if dx >= 0 else (slice(-dx, w), slice(0, w + dx))
    out[yd, xd] = labels[ys, xs]
    return out


def to_model_scale(full: np.ndarray, size: int, scale: float, min_area: int) -> np.ndarray:
    """Do tamanho da foto exportada (size × size) para a escala do modelo."""
    if full.shape != (size, size):
        from PIL import Image

        full = np.asarray(Image.fromarray(full.astype(np.int32)).resize((size, size),
                                                                         Image.NEAREST))
    return downscale_labels(full, round(1 / scale), min_area)


def main(argv=None):
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--coco", help="COCO com as copas previstas (polígonos)")
    src.add_argument("--mascaras", help="pasta com uma imagem de etiquetas por foto")
    ap.add_argument("--pasta", default="data/cerrado_v2", help="conjunto com o teste rotulado")
    ap.add_argument("--divisao", default="test", choices=["val", "test"])
    ap.add_argument("--nome", required=True, help="nome do método (vai para o info.json)")
    ap.add_argument("--saida", required=True, help="pasta de previsões a criar")
    ap.add_argument("--limiar-score", type=float, default=0.5)
    ap.add_argument("--min-area", type=int, default=10,
                    help="copas menores que isso (px do modelo) saem, como nos rótulos")
    ap.add_argument("--sem-desloc", action="store_true",
                    help="as previsões já estão nas bandas (não vieram da foto RGB)")
    args = ap.parse_args(argv)

    ds = AgmlTreeCrowns(args.pasta, split=args.divisao)
    if args.coco:
        anns, sizes = coco_predictions(args.coco, args.limiar_score)
    store = PredictionStore(args.saida)
    missing, n_crowns = [], 0
    for i in range(len(ds)):
        meta = ds[i].metadata
        name = meta.get("arquivo")
        if not name:
            raise SystemExit(f"A imagem {i} de {args.pasta}:{args.divisao} não tem 'arquivo' nos "
                             "metadados: o teste não veio do import_labels.py.")
        scale = float(meta.get("escala", 0.5))
        size = int(round(meta["recorte"] / scale))         # lado da foto exportada
        dy, dx = (0.0, 0.0) if args.sem_desloc else tuple(meta.get("desloc_rgb") or (0.0, 0.0))
        if args.coco:
            if name not in anns:
                missing.append(name)
                continue
            h, w = sizes[name]
            full = rasterize(anns[name], size, size, (size / w, size / h), (dy, dx))
        else:
            f = mask_file(Path(args.mascaras), name)
            if f is None:
                missing.append(name)
                continue
            m = read_mask(f)
            if m.shape != (size, size):
                from PIL import Image

                m = np.asarray(Image.fromarray(m).resize((size, size), Image.NEAREST))
            full = shift_labels(m, dy, dx)
        lab = to_model_scale(full, size, scale, args.min_area)
        store.save(args.divisao, i, lab)
        n_crowns += int(lab.max())
    if missing:
        raise SystemExit(f"{len(missing)} imagens do teste sem previsão (ex.: {missing[:3]}). "
                         "O método precisa rodar em todas as fotos exportadas.")
    store.write_info(metodo=args.nome, fonte=str(args.coco or args.mascaras),
                     limiar_score=args.limiar_score if args.coco else None,
                     desloc_rgb=not args.sem_desloc,
                     imagens={args.divisao: split_manifest(ds)})
    print(f"{args.nome}: {len(ds)} imagens, {n_crowns} copas ({n_crowns / max(len(ds), 1):.1f} "
          f"por imagem) em {store.root}/")
    return store.root


if __name__ == "__main__":
    main()
