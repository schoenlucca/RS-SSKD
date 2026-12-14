"""Recortes para rotular à mão (a referência do Cerrado).

A referência é feita em recortes das fotos do Mavic 3M, na **resolução
original**, para quem rotula ver todo o detalhe. Cada recorte de rotulação
corresponde a exatamente um recorte do modelo:

    recorte de rotulação: 512×512 pixels da foto original
    recorte do modelo:    256×256 pixels da foto reduzida pela metade

Depois, os polígonos são reduzidos pelo mesmo fator (rsskd/coco.py) e caem
pixel a pixel sobre a entrada do modelo. A imagem mostrada a quem rotula é
a falsa cor (NIR, vermelho, verde: vegetação em vermelho), com as bandas do
próprio Mavic 3M. A foto RGB não serve: vem de outra câmera e fica
desalinhada de 0,3 a 2,6 pixels.

Escolha dos recortes:
  - só de voos que não entram no treino nem na validação (a referência é o
    teste; ver scripts/export_for_labeling.py);
  - fotos seguidas de um voo se sobrepõem (a mesma árvore aparece em
    várias). Por isso os disparos escolhidos ficam a pelo menos `gap`
    números de distância uns dos outros, e cada disparo dá um recorte só;
  - a posição do recorte na foto é sorteada (múltipla de 1/escala, para a
    redução cair na grade do modelo). Tudo com semente fixa: a mesma
    escolha sai igual em qualquer máquina.

Duas variantes (scripts/export_for_labeling.py):
  - uniforme: em vez de sortear, os disparos são escolhidos a intervalos
    iguais ao longo do voo (com 350 disparos e n = 50, um a cada 7). Cobre o
    voo inteiro sem deixar trechos de fora;
  - foto inteira: o recorte é a foto toda (o maior quadrado múltiplo de
    1/escala que cabe nela; nas fotos de 1000×1000 do Mavic 3M, a foto toda).

Rotular na foto colorida (rgb=True em export_crops): a imagem mostrada é a
foto RGB do disparo (o _D.JPG), mais natural de ver, mas ela vem de outra
câmera e fica deslocada de alguns pixels em relação às bandas. O
deslocamento é medido foto a foto (correlação de fase entre o canal verde
da foto e a banda verde, com precisão de 0,1 pixel) e gravado no manifesto;
na importação (scripts/import_labels.py), os polígonos são movidos por ele e
caem sobre as bandas, que são o que o modelo vê.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .cerrado import BAND_ORDER, Capture, find_captures, read_capture

MANIFEST = "manifesto.json"


@dataclass
class Crop:
    """Um recorte de rotulação, em pixels da foto original."""
    arquivo: str                 # nome da imagem gerada para rotular
    voo: str
    disparo: str                 # "<data e hora>_<número>"
    y0: int
    x0: int
    tamanho: int                 # lado, em pixels da foto original
    escala: float                # redução do modelo (0,5: 512 -> 256)
    fonte: str = "falsa_cor"     # imagem mostrada a quem rotula: "falsa_cor" ou "rgb"
    desloc: list[float] | None = None   # (dy, dx): ponto na foto RGB + desloc = ponto nas bandas


def _uniform(candidates: list[Capture], n: int, gap: int) -> list[Capture]:
    """`n` disparos a intervalos iguais, voo a voo (n dividido entre os voos
    na proporção dos disparos de cada um)."""
    by_flight: dict[str, list[Capture]] = {}
    for c in candidates:
        by_flight.setdefault(c.flight, []).append(c)
    total = len(candidates)
    flights = sorted(by_flight)
    shares = [round(n * len(by_flight[f]) / total) for f in flights]
    shares[-1] += n - sum(shares)                 # o arredondamento fecha em n
    chosen = []
    for f, k in zip(flights, shares):
        caps = sorted(by_flight[f], key=lambda c: int(c.number))
        if k <= 0:
            continue
        stride = len(caps) / k
        picked = [caps[int(i * stride)] for i in range(k)]
        nums = [int(c.number) for c in picked]
        if any(b - a < gap for a, b in zip(nums, nums[1:])):
            raise ValueError(f"No voo {f}, {k} disparos uniformes ficam a menos de {gap} números "
                             f"uns dos outros ({len(caps)} disparos no voo); diminua --n ou "
                             "--espaco.")
        chosen += picked
    return chosen


def choose_crops(source: str | Path, flights: list[str], n: int, size: int = 512,
                 scale: float = 0.5, gap: int = 10, seed: int = 0, uniform: bool = False,
                 whole: bool = False) -> list[Crop]:
    """`n` recortes dos voos, um por disparo, com disparos a pelo menos `gap`
    números de distância dentro de cada voo.

    uniform: disparos a intervalos iguais ao longo de cada voo, em vez de
    sorteados. whole: o recorte é a foto inteira (`size` é ignorado).
    """
    rng = np.random.default_rng(seed)
    step = round(1 / scale)
    if not whole and size % step:
        raise ValueError(f"O tamanho {size} precisa ser múltiplo de {step} (1/escala).")
    candidates: list[Capture] = []
    for f in flights:
        candidates += find_captures(Path(source) / f)
    if uniform:
        chosen = _uniform(candidates, n, gap)
    else:
        order = rng.permutation(len(candidates))
        chosen = []
        for i in order:
            c = candidates[int(i)]
            if all(o.flight != c.flight or abs(int(o.number) - int(c.number)) >= gap
                   for o in chosen):
                chosen.append(c)
            if len(chosen) == n:
                break
    if len(chosen) < n:
        raise ValueError(f"Só cabem {len(chosen)} disparos com distância {gap} nesses voos; "
                         "diminua --espaco ou --n, ou acrescente voos.")
    crops = []
    for c in sorted(chosen, key=lambda c: (c.flight, c.key)):
        from PIL import Image

        with Image.open(c.paths["NIR"]) as im:
            w, h = im.size
        side = (min(w, h) // step) * step if whole else size
        if min(w, h) < side:
            raise ValueError(f"Foto {c.key} ({w}×{h}) menor que o recorte de {side}.")
        y0 = int(rng.integers(0, (h - side) // step + 1)) * step
        x0 = int(rng.integers(0, (w - side) // step + 1)) * step
        crops.append(Crop(f"{c.flight}_{c.key}_{y0}_{x0}.png", c.flight, c.key, y0, x0, side,
                          scale))
    return crops


def false_color(bands: np.ndarray) -> np.ndarray:
    """(H, W, 3) uint8: NIR, vermelho, verde, cada banda esticada entre os
    percentis 1 e 99 do recorte (só para ver melhor; não muda os dados)."""
    idx = [BAND_ORDER.index(b) for b in ("NIR", "R", "G")]
    out = []
    for i in idx:
        c = bands[i].astype(np.float32)
        lo, hi = np.percentile(c, [1, 99])
        out.append(np.clip((c - lo) / max(hi - lo, 1e-6) * 255, 0, 255))
    return np.dstack(out).astype(np.uint8)


def rgb_path(capture: Capture) -> Path:
    """A foto RGB (_D.JPG) do mesmo disparo, achada pelo número (o horário
    no nome pode diferir em 1 segundo do das bandas)."""
    folder = capture.paths["NIR"].parent
    found = [f for f in folder.iterdir()
             if f.name.upper().endswith(f"_{capture.number}_D.JPG")]
    if not found:
        raise FileNotFoundError(f"Não achei a foto RGB (_D.JPG) do disparo {capture.key} "
                                f"em {folder}.")
    return sorted(found)[0]


def load_rgb(capture: Capture, shape: tuple[int, int]) -> np.ndarray:
    """(H, W, 3) uint8 da foto RGB, no tamanho das bandas (redimensionada se preciso)."""
    from PIL import Image

    with Image.open(rgb_path(capture)) as im:
        im = im.convert("RGB")
        if im.size != (shape[1], shape[0]):
            im = im.resize((shape[1], shape[0]), Image.BILINEAR)
        return np.asarray(im)


def rgb_offset(rgb: np.ndarray, green_band: np.ndarray) -> tuple[float, float]:
    """(dy, dx) que leva um ponto da foto RGB para as bandas: correlação de
    fase entre o canal verde da foto e a banda verde, a 0,1 pixel."""
    from skimage.registration import phase_cross_correlation

    shift = phase_cross_correlation(green_band.astype(np.float64),
                                    rgb[..., 1].astype(np.float64), upsample_factor=10)[0]
    return float(shift[0]), float(shift[1])


def export_crops(source: str | Path, crops: list[Crop], out_dir: str | Path,
                 notes: dict | None = None, rgb: bool = False) -> Path:
    """Grava as imagens (falsa cor, ou a foto RGB com rgb=True) e o
    manifesto.json com a origem de cada uma (e `notes`, se houver, como
    "observacoes"). Com rgb=True, cada recorte guarda o deslocamento da
    foto RGB em relação às bandas (campo desloc)."""
    from PIL import Image

    out_dir = Path(out_dir)
    (out_dir / "imagens").mkdir(parents=True, exist_ok=True)
    by_flight: dict[str, dict[str, Capture]] = {}
    for crop in crops:
        if crop.voo not in by_flight:
            by_flight[crop.voo] = {c.key: c for c in find_captures(Path(source) / crop.voo)}
        capture = by_flight[crop.voo][crop.disparo]
        bands = read_capture(capture, scale=1.0)
        window = (slice(crop.y0, crop.y0 + crop.tamanho), slice(crop.x0, crop.x0 + crop.tamanho))
        if rgb:
            photo = load_rgb(capture, bands.shape[1:])
            dy, dx = rgb_offset(photo, bands[BAND_ORDER.index("G")])
            if max(abs(dy), abs(dx)) > 10:
                print(f"Aviso: deslocamento grande na foto {capture.key} ({dy:.1f}, {dx:.1f} px); "
                      "confira o alinhamento.")
            crop.fonte, crop.desloc = "rgb", [round(dy, 2), round(dx, 2)]
            Image.fromarray(np.ascontiguousarray(photo[window])).save(
                out_dir / "imagens" / crop.arquivo)
        else:
            piece = bands[(slice(None),) + window]
            Image.fromarray(false_color(piece)).save(out_dir / "imagens" / crop.arquivo)
    manifest = {"origem": str(source), "recortes": [asdict(c) for c in crops]}
    if notes:
        manifest["observacoes"] = notes
    path = out_dir / MANIFEST
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def load_manifest(path: str | Path) -> tuple[str, list[Crop]]:
    """(pasta de origem das fotos, recortes) de um manifesto.json."""
    m = json.loads(Path(path).read_text(encoding="utf-8"))
    return m["origem"], [Crop(**c) for c in m["recortes"]]
