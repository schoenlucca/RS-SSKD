"""Confere se a referência à mão está no lugar certo das bandas.

Os rótulos do Cerrado foram desenhados na foto RGB (_D.JPG) e levados para as
bandas por um deslocamento só (dy, dx), medido na exportação. Isso basta se a
foto RGB e as bandas diferem só por uma translação. Se diferem também em
escala (a câmera RGB do Mavic 3M tem outro campo de visão e outra proporção)
ou em rotação, o deslocamento acerta o centro e erra as bordas, e a IoU de
todos os métodos cai junto, inclusive a do TEBAKA, que não depende do modelo.

Uso (no servidor, na raiz do repositório):
    python3 scripts/check_alignment.py --coco rotulagem/2025-01-28/rotulos.json \\
        --manifesto rotulagem/2025-01-28/manifesto.json --n 6

Para cada uma das n primeiras fotos do manifesto:
  1. mede o deslocamento RGB -> bandas em 3×3 janelas da foto (correlação de
     fase, como em rsskd/labeling.py);
  2. ajusta uma transformação afim a esses 9 deslocamentos e mostra a escala
     em x e em y, a rotação e o erro que sobra;
  3. grava saidas/alinhamento/<foto>.png: falsa cor das bandas com o contorno
     da referência (amarelo), como ela entrou no teste.

Se as escalas saírem perto de 1,000 e os 9 deslocamentos parecidos (±2 px), o
alinhamento está bom e a causa da IoU baixa é outra. Se a escala passar de
1,01 ou os deslocamentos crescerem do centro para as bordas, é preciso
registrar a foto RGB com uma afim, não só com uma translação.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rsskd.cerrado import BAND_ORDER, find_captures, read_capture  # noqa: E402
from rsskd.coco import load_coco  # noqa: E402
from rsskd.labeling import MANIFEST, false_color, load_manifest, load_rgb, rgb_path  # noqa: E402


def grid_offsets(rgb_g: np.ndarray, band_g: np.ndarray, k: int = 3):
    """[(yc, xc, dy, dx)] em k×k janelas: ponto na foto RGB + (dy, dx) = ponto nas bandas.

    As janelas têm metade do lado da foto, centradas em 1/6, 3/6 e 5/6 (k=3),
    com janela de Hann para que as bordas do recorte não puxem a correlação.
    """
    from skimage.registration import phase_cross_correlation

    h, w = band_g.shape
    wh, ww = h // 2, w // 2
    hann = np.outer(np.hanning(wh), np.hanning(ww))
    out = []
    for i in range(k):
        for j in range(k):
            yc, xc = h * (2 * i + 1) / (2 * k), w * (2 * j + 1) / (2 * k)
            y0 = int(np.clip(yc - wh / 2, 0, h - wh))
            x0 = int(np.clip(xc - ww / 2, 0, w - ww))
            a = band_g[y0:y0 + wh, x0:x0 + ww].astype(np.float64)
            b = rgb_g[y0:y0 + wh, x0:x0 + ww].astype(np.float64)
            if a.std() < 1 or b.std() < 1:
                continue
            (dy, dx), _, _ = phase_cross_correlation((a - a.mean()) * hann, (b - b.mean()) * hann,
                                                     upsample_factor=10)
            out.append((y0 + wh / 2, x0 + ww / 2, float(dy), float(dx)))
    return out


def fit_affine(points, tol: float = 2.0):
    """Afim que leva (y, x) da RGB para as bandas, por mínimos quadrados, tirando
    uma a uma as janelas que erram mais de `tol` px (correlação que falhou).
    Retorna (escala_y, escala_x, rotação em graus, resíduo RMS em px)."""
    pts = list(points)
    while True:
        src = np.array([(y, x) for y, x, _, _ in pts])
        dst = src + np.array([(dy, dx) for _, _, dy, dx in pts])
        A = np.hstack([src, np.ones((len(src), 1))])
        M, *_ = np.linalg.lstsq(A, dst, rcond=None)  # dst = A @ M, M é 3×2
        err = np.sqrt(np.sum((A @ M - dst) ** 2, axis=1))
        if err.max() <= tol or len(pts) <= 4:
            break
        pts.pop(int(err.argmax()))
    lin = M[:2].T                                     # lin[r, c] = d dst_r / d src_c
    sy, sx = np.hypot(lin[0, 0], lin[1, 0]), np.hypot(lin[0, 1], lin[1, 1])
    rot = np.degrees(np.arctan2(lin[1, 0], lin[0, 0]))
    return float(sy), float(sx), float(rot), float(np.sqrt(np.mean(err ** 2)))


def overlay(bands: np.ndarray, labels: np.ndarray, path: Path):
    from PIL import Image
    from skimage.segmentation import find_boundaries

    img = false_color(bands).copy()
    edge = find_boundaries(labels, mode="inner")
    img[edge] = (255, 230, 0)
    Image.fromarray(img).save(path)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--coco", required=True)
    ap.add_argument("--manifesto", default=f"rotulagem/{MANIFEST}")
    ap.add_argument("--origem", default=None, help="pasta das fotos (padrão: a do manifesto)")
    ap.add_argument("--n", type=int, default=6, help="quantas fotos conferir")
    ap.add_argument("--saida", default="saidas/alinhamento")
    args = ap.parse_args(argv)

    source, crops = load_manifest(args.manifesto)
    source = Path(args.origem or source)
    crops = crops[: args.n]
    labels = load_coco(args.coco, crops[0].tamanho, {c.arquivo: c.desloc for c in crops if c.desloc})
    out = Path(args.saida)
    out.mkdir(parents=True, exist_ok=True)
    gi = BAND_ORDER.index("G")
    captures: dict[str, dict] = {}

    print("foto | RGB original | bandas | desloc manifesto | escala y | escala x | rotação | "
          "resíduo | faixa dy | faixa dx")
    for c in crops:
        if c.voo not in captures:
            captures[c.voo] = {k.key: k for k in find_captures(source / c.voo)}
        cap = captures[c.voo][c.disparo]
        bands = read_capture(cap, 1.0)
        from PIL import Image

        with Image.open(rgb_path(cap)) as im:
            rgb_size = im.size
        rgb = load_rgb(cap, bands.shape[1:])
        pts = grid_offsets(rgb[..., 1], bands[gi])
        sy, sx, rot, res = fit_affine(pts) if len(pts) >= 3 else (np.nan,) * 4
        dys, dxs = [p[2] for p in pts], [p[3] for p in pts]
        d = c.desloc or [0, 0]
        print(f"{c.arquivo} | {rgb_size[0]}×{rgb_size[1]} | {bands.shape[2]}×{bands.shape[1]} | "
              f"({d[0]:+.1f}, {d[1]:+.1f}) | {sy:.3f} | {sx:.3f} | {rot:+.2f}° | {res:.1f} px | "
              f"{min(dys):+.1f}..{max(dys):+.1f} | {min(dxs):+.1f}..{max(dxs):+.1f}")
        if c.arquivo in labels:
            y0, x0, t = c.y0, c.x0, c.tamanho
            overlay(bands[:, y0:y0 + t, x0:x0 + t], labels[c.arquivo],
                    out / (Path(c.arquivo).stem + ".png"))
    print(f"Sobreposições em {out}/ (contorno amarelo = referência, já nas bandas).")


if __name__ == "__main__":
    main()
