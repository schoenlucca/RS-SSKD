"""Altura de voo e tamanho do pixel no chão (GSD) das fotos de um voo do Mavic 3M.

A comparação com Detectree2 e OAM-TCD (docs/comparacao.md) precisa das fotos
na resolução em que esses modelos foram treinados (perto de 10 cm por
pixel). O DJI grava a altura de voo no XMP de cada foto
(drone-dji:RelativeAltitude); daí sai o GSD:

    GSD (cm/px) = largura do sensor (mm) × altura (m) × 100 / (focal (mm) × largura da foto (px))

Os padrões são os da câmera RGB do Mavic 3M (sensor 4/3, 17,3 mm de largura,
focal real 12,29 mm, 5280 px de largura). Se as fotos do laboratório foram
recortadas ou reduzidas depois (as "processed-" têm 1000 px), o GSD delas é o
da foto original × (largura original / largura processada), considerando o
recorte: confira com quem processou.

Uso:
    python3 scripts/flight_gsd.py /mnt/sdb-seagate/graduacao/datasets/projeto_cerrado/2025-01-28
"""

from __future__ import annotations

import argparse
import re
import statistics
import sys
from pathlib import Path

_ALT = re.compile(rb'drone-dji:RelativeAltitude="?([+-]?[0-9.]+)')
_ALT_TAG = re.compile(rb"<drone-dji:RelativeAltitude>([+-]?[0-9.]+)<")


def relative_altitude(path: Path, head: int = 256 * 1024) -> float | None:
    """Altura relativa ao ponto de decolagem (m), lida do XMP; None se não houver."""
    with open(path, "rb") as f:
        data = f.read(head)
    m = _ALT.search(data) or _ALT_TAG.search(data)
    return float(m.group(1)) if m else None


def gsd_cm(altitude_m: float, sensor_mm: float, focal_mm: float, width_px: int) -> float:
    return sensor_mm * altitude_m * 100.0 / (focal_mm * width_px)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("voo", help="pasta com as fotos do voo")
    ap.add_argument("--padrao", default="*_D.JPG", help="fotos lidas (padrão: as RGB do DJI)")
    ap.add_argument("--sensor-mm", type=float, default=17.3)
    ap.add_argument("--focal-mm", type=float, default=12.29)
    ap.add_argument("--largura-px", type=int, default=5280,
                    help="largura da foto a que o GSD se refere")
    args = ap.parse_args(argv)

    files = sorted(Path(args.voo).rglob(args.padrao))
    if not files:
        raise SystemExit(f"Nenhuma foto {args.padrao} em {args.voo}.")
    alts = [a for a in (relative_altitude(f) for f in files) if a is not None]
    if not alts:
        raise SystemExit("Nenhuma foto com RelativeAltitude no XMP (fotos reprocessadas perdem "
                         "os metadados): procure as fotos originais do DJI.")
    med = statistics.median(alts)
    g = gsd_cm(med, args.sensor_mm, args.focal_mm, args.largura_px)
    print(f"{len(alts)} de {len(files)} fotos com altura; mediana {med:.1f} m "
          f"(de {min(alts):.1f} a {max(alts):.1f} m)")
    print(f"GSD na foto de {args.largura_px} px: {g:.2f} cm/px")
    print(f"Para chegar a 10 cm/px: --reamostrar {g / 10:.2f} (sobre a foto de "
          f"{args.largura_px} px; ajuste se a foto usada tiver outra largura)")


if __name__ == "__main__":
    sys.exit(main())
