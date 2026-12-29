"""Conjuntos com k fotos rotuladas à mão, para o experimento de eficiência de rótulos.

Pergunta (docs/preregistro_rotulos.md): quantas fotos rotuladas à mão valem
as copas do professor sem rótulo? Para isso, treina-se o Mask R-CNN só com k
fotos rotuladas (supervisionado) e, nas mesmas k fotos, ajusta-se o aluno que
aprendeu do professor. Este script monta os conjuntos.

Das fotos rotuladas de --origem (o conjunto de calibração, por padrão o teste
de data/cerrado_v2, com os rótulos do Lucca):
  - --val fotos sorteadas uma vez ficam como validação de todos os conjuntos
    (escolha do melhor modelo, sempre contra rótulos humanos);
  - as outras formam o reservatório. Em cada repetição r, o reservatório é
    embaralhado, e o conjunto k pega as k primeiras: os conjuntos são
    aninhados (o de 5 fotos está dentro do de 10, que está dentro do de 25),
    o que diminui a variação entre tamanhos.

Cada foto vira recortes de --recorte pixels (os mesmos 256 do aluno), com
sobreposição pequena para cobrir a foto toda. Cada conjunto vai para
<saida>/k<k>_r<r>/, com train.parquet, val.parquet e as copas no formato do
professor em copas/ (para o --copas do train_student.py). Com --teste, o
conjunto do teste final é ligado como test.parquet em todos.

Uso:
    python3 scripts/make_labeled_subsets.py --k 5 10 25 35 --repeticoes 3
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from import_labels import png16  # noqa: E402
from rsskd.data import AgmlTreeCrowns, mask_to_instances  # noqa: E402
from rsskd.pseudolabels import PARAMS_FILE, PseudoLabelStore  # noqa: E402


def tile_positions(n: int, tile: int) -> list[int]:
    """Inícios dos recortes que cobrem 0..n com o menor número de recortes."""
    if n <= tile:
        return [0]
    k = math.ceil(n / tile)
    return sorted({int(round(v)) for v in np.linspace(0, n - tile, k)})


def relabel(labels: np.ndarray, min_area: int) -> np.ndarray:
    """1..N sem buracos, sem as lascas de copa menores que min_area."""
    ids, counts = np.unique(labels[labels > 0], return_counts=True)
    keep = ids[counts >= min_area]
    lut = np.zeros(int(labels.max()) + 1, np.int32)
    lut[keep] = np.arange(1, len(keep) + 1)
    return lut[labels]


def tiles(sample, tile: int, min_area: int):
    """[(bandas do recorte, copas do recorte, metadados)] de uma foto rotulada."""
    ref = mask_to_instances(sample.mask)
    _, h, w = sample.bands.shape
    meta = sample.metadata if isinstance(sample.metadata, dict) else {}
    out = []
    for y in tile_positions(h, tile):
        for x in tile_positions(w, tile):
            b = np.ascontiguousarray(sample.bands[:, y:y + tile, x:x + tile])
            lab = relabel(ref[y:y + tile, x:x + tile], min_area)
            out.append((b, lab, {**meta, "recorte_y": y, "recorte_x": x}))
    return out


def split_photos(n: int, n_val: int, seed: int):
    """(validação, reservatório): índices das fotos, sorteados uma vez."""
    perm = np.random.default_rng(seed).permutation(n)
    return sorted(perm[:n_val].tolist()), sorted(perm[n_val:].tolist())


def subset(pool: list[int], k: int, rep: int, seed: int) -> list[int]:
    """As k primeiras fotos do reservatório embaralhado na repetição rep."""
    perm = np.random.default_rng([seed, 1000 + rep]).permutation(pool)
    return sorted(perm[:k].tolist())


def write_split(out: Path, store: PseudoLabelStore, split: str, ds, photos, tile, min_area,
                band_order) -> int:
    import pandas as pd

    rows = []
    for p in photos:
        for b, lab, meta in tiles(ds[p], tile, min_area):
            store.save(split, len(rows), lab)
            rows.append({"bands": b.tobytes(), "bands_shape": list(b.shape),
                         "bands_dtype": str(b.dtype), "band_metadata": json.dumps(meta),
                         "band_order": band_order, "mask": png16(lab), "rgb": None,
                         "split": split})
    pd.DataFrame(rows).to_parquet(out / f"{split}.parquet", index=False)
    return len(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--origem", default="data/cerrado_v2", help="conjunto com as fotos rotuladas")
    ap.add_argument("--divisao", default="test", help="divisão de --origem com os rótulos")
    ap.add_argument("--k", type=int, nargs="+", default=[5, 10, 25, 35])
    ap.add_argument("--repeticoes", type=int, default=3)
    ap.add_argument("--val", type=int, default=15, help="fotos de validação (fixas)")
    ap.add_argument("--semente", type=int, default=0)
    ap.add_argument("--recorte", type=int, default=256)
    ap.add_argument("--area-minima", type=int, default=30,
                    help="lascas de copa cortadas pela borda do recorte, em px")
    ap.add_argument("--teste", default=None,
                    help="pasta com o test.parquet do teste final (ligado em cada conjunto)")
    ap.add_argument("--saida", default="data/rotulos_k")
    args = ap.parse_args(argv)

    ds = AgmlTreeCrowns(args.origem, split=args.divisao)
    n = len(ds)
    val, pool = split_photos(n, args.val, args.semente)
    if max(args.k) > len(pool):
        raise SystemExit(f"k = {max(args.k)} > {len(pool)} fotos no reservatório.")
    order = ds.df["band_order"].iloc[0] if "band_order" in ds.df else None
    root = Path(args.saida)
    plan = {"origem": f"{args.origem}:{args.divisao}", "fotos": n, "validacao": val,
            "reservatorio": pool, "semente": args.semente, "recorte": args.recorte,
            "criado_em": datetime.now().isoformat(timespec="seconds"), "conjuntos": {}}
    for r in range(args.repeticoes):
        for k in sorted(args.k):
            if k == len(pool) and r > 0:        # todas as fotos: uma repetição basta
                continue
            name = f"k{k}_r{r}"
            out = root / name
            if out.exists():
                shutil.rmtree(out)
            out.mkdir(parents=True)
            copas = out / "copas"
            copas.mkdir()
            (copas / PARAMS_FILE).write_text(json.dumps(
                {"professor": {"tipo": "rótulos à mão", "origem": plan["origem"], "k": k,
                               "repeticao": r}}, indent=2, ensure_ascii=False), encoding="utf-8")
            store = PseudoLabelStore(copas)
            photos = subset(pool, k, r, args.semente)
            nt = write_split(out, store, "train", ds, photos, args.recorte, args.area_minima, order)
            nv = write_split(out, store, "val", ds, val, args.recorte, args.area_minima, order)
            if args.teste:
                shutil.copy(Path(args.teste) / "test.parquet", out / "test.parquet")
            plan["conjuntos"][name] = {"fotos": photos, "recortes_treino": nt,
                                       "recortes_val": nv}
            print(f"{name}: {k} fotos, {nt} recortes de treino, {nv} de validação")
    (root / "plano.json").write_text(json.dumps(plan, indent=2, ensure_ascii=False),
                                     encoding="utf-8")
    print(f"Conjuntos em {root}/ (plano em {root}/plano.json)")


if __name__ == "__main__":
    main()
