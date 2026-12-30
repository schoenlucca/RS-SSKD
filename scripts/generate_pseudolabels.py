"""Gera as copas do professor TEBAKA (pseudo-rótulos) e grava no disco.

Uso:
    python scripts/generate_pseudolabels.py
    python scripts/generate_pseudolabels.py --divisoes train --processos 4

Por padrão, roda o professor em todas as imagens das três divisões (train,
val e test) do conjunto AgML, com os parâmetros de configs/agml_teacher.json,
e grava em data/pseudo/agml/ (ignorada pelo git).

As copas do treino são as que o aluno vai usar como alvo. As de validação e
teste servem para comparar o professor com o aluno nas mesmas imagens; o
aluno nunca é avaliado contra elas, e sim contra as máscaras de referência.

Se a geração for interrompida, rodar de novo continua de onde parou: as
imagens que já têm copas gravadas são puladas.

Professor estocástico (docs/preregistro_estocastico.md): com --versoes K e
um ou mais --sortear, grava K versões em <saida>/v0 ... v<K-1>. Em cada
versão, cada imagem tem os parâmetros sorteados (uniforme na faixa; inteiros
se as duas pontas forem inteiras). Vários parâmetros antes do "=" recebem o
mesmo valor:
    python scripts/generate_pseudolabels.py --saida data/pseudo/agml_est \
        --divisoes train --versoes 6 --sortear min_distance=12:27 \
        --sortear th1,th2=-0.47:-0.37
O sorteio de cada imagem fica em <saida>/v<k>/sorteio.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rsskd.data import DEFAULT_DIR, AgmlTreeCrowns  # noqa: E402
from rsskd.pseudolabels import PARAMS_FILE, PseudoLabelStore  # noqa: E402
from rsskd.teacher import TebakaTeacher  # noqa: E402

DEFAULT_OUT = Path("data") / "pseudo" / "agml"


def _run_teacher(args):
    """Roda o professor numa imagem. Fica fora do main para poder ser
    executada em outro processo (com --processos maior que 1)."""
    teacher, index, bands = args
    return index, teacher(bands)["instances"]


def generate(dataset_dir, out_dir, config, splits, processes=1, log=print):
    """Gera e grava as copas. Devolve quantas imagens foram geradas por divisão."""
    teacher = TebakaTeacher.from_config(config)
    store = PseudoLabelStore(out_dir, teacher)   # confere os parâmetros
    generated = {}

    for split in splits:
        ds = AgmlTreeCrowns(dataset_dir, split=split)
        done = set(store.indices(split))
        todo = [i for i in range(len(ds)) if i not in done]
        log(f"{split}: {len(ds)} imagens, {len(done)} já geradas, "
            f"{len(todo)} a gerar")
        if not todo:
            generated[split] = 0
            continue

        start = time.time()
        jobs = ((teacher, i, ds[i].bands) for i in todo)
        if processes > 1:
            # Vários processos rodam o professor em imagens diferentes ao
            # mesmo tempo. Cada imagem é independente, então é seguro.
            with ProcessPoolExecutor(max_workers=processes) as pool:
                results = pool.map(_run_teacher, jobs, chunksize=4)
                for n, (i, inst) in enumerate(results, 1):
                    store.save(split, i, inst)
                    if n % 50 == 0 or n == len(todo):
                        log(f"  {n}/{len(todo)} ({time.time() - start:.0f} s)")
        else:
            for n, job in enumerate(jobs, 1):
                i, inst = _run_teacher(job)
                store.save(split, i, inst)
                if n % 50 == 0 or n == len(todo):
                    log(f"  {n}/{len(todo)} ({time.time() - start:.0f} s)")
        generated[split] = len(todo)
    return generated


def parse_ranges(specs) -> list[tuple[list[str], float, float, bool]]:
    """["min_distance=12:27", "th1,th2=-0.47:-0.37"] -> [(nomes, lo, hi, inteiro)]."""
    out = []
    for spec in specs or []:
        names, _, rng = spec.partition("=")
        lo, sep, hi = rng.rpartition(":") if rng.count(":") == 1 else ("", "", "")
        if not names or not sep:
            raise ValueError(f"--sortear {spec!r}: use nome=min:max")
        integer = all(x.strip().lstrip("-").isdigit() for x in (lo, hi))
        lo_v, hi_v = float(lo), float(hi)
        if lo_v > hi_v:
            raise ValueError(f"--sortear {spec!r}: min maior que max")
        out.append(([n.strip() for n in names.split(",")], lo_v, hi_v, integer))
    return out


def sample_params(ranges, seed: int, version: int, split: str, index: int) -> dict:
    """Parâmetros sorteados de uma imagem; o mesmo (semente, versão, divisão,
    índice) dá sempre o mesmo sorteio."""
    split_id = {"train": 0, "val": 1, "test": 2}.get(split, 3)
    rng = np.random.default_rng([seed, version, split_id, index])
    params = {}
    for names, lo, hi, integer in ranges:
        v = int(rng.integers(int(lo), int(hi) + 1)) if integer else float(rng.uniform(lo, hi))
        for n in names:
            params[n] = v
    return params


def generate_versions(dataset_dir, out_dir, config, splits, versions, ranges, seed=0,
                      processes=1, log=print):
    """K versões do professor estocástico em out_dir/v0 ... v<K-1>."""
    base = TebakaTeacher.from_config(config)
    fields = set(asdict(base))
    for names, *_ in ranges:
        bad = [n for n in names if n not in fields]
        if bad:
            raise ValueError(f"O TEBAKA não tem o parâmetro {bad}; há {sorted(fields)}")
    generated = {}
    for k in range(versions):
        vdir = Path(out_dir) / f"v{k}"
        vdir.mkdir(parents=True, exist_ok=True)
        info = {"professor": {**PseudoLabelStore._teacher_params(base),
                              "estocastico": {"versao": k, "semente": seed,
                                              "faixas": [[n, lo, hi] for n, lo, hi, _ in ranges]}}}
        p = vdir / PARAMS_FILE
        if p.exists() and json.loads(p.read_text(encoding="utf-8"))["professor"] != info["professor"]:
            raise ValueError(f"{vdir} já tem outro professor; use outra --saida.")
        p.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
        store = PseudoLabelStore(vdir)
        draws_path = vdir / "sorteio.json"
        draws = json.loads(draws_path.read_text(encoding="utf-8")) if draws_path.exists() else {}
        for split in splits:
            ds = AgmlTreeCrowns(dataset_dir, split=split)
            done = set(store.indices(split))
            todo = [i for i in range(len(ds)) if i not in done]
            log(f"v{k} {split}: {len(ds)} imagens, {len(todo)} a gerar")
            per = {i: sample_params(ranges, seed, k, split, i) for i in todo}
            draws.setdefault(split, {}).update({str(i): v for i, v in per.items()})
            jobs = ((replace(base, **per[i]), i, ds[i].bands) for i in todo)
            if processes > 1:
                with ProcessPoolExecutor(max_workers=processes) as pool:
                    for i, inst in pool.map(_run_teacher, jobs, chunksize=4):
                        store.save(split, i, inst)
            else:
                for job in jobs:
                    i, inst = _run_teacher(job)
                    store.save(split, i, inst)
            generated[f"v{k}/{split}"] = len(todo)
        draws_path.write_text(json.dumps(draws, indent=1), encoding="utf-8")
    return generated


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pasta", default=str(DEFAULT_DIR),
                    help="pasta do conjunto AgML baixado")
    ap.add_argument("--saida", default=str(DEFAULT_OUT),
                    help="pasta onde as copas são gravadas")
    ap.add_argument("--config", default="configs/agml_teacher.json")
    ap.add_argument("--divisoes", nargs="+", default=["train", "val", "test"])
    ap.add_argument("--processos", type=int, default=1,
                    help="quantos processos em paralelo (ex.: 4)")
    ap.add_argument("--versoes", type=int, default=0,
                    help="professor estocástico: quantas versões gravar (com --sortear)")
    ap.add_argument("--sortear", action="append", default=[], metavar="NOME=MIN:MAX",
                    help="parâmetro do TEBAKA sorteado por imagem; repetível")
    ap.add_argument("--semente-sorteio", type=int, default=0)
    args = ap.parse_args(argv)

    if args.versoes or args.sortear:
        if not (args.versoes and args.sortear):
            raise SystemExit("O professor estocástico pede --versoes e --sortear juntos.")
        generated = generate_versions(args.pasta, args.saida, args.config, args.divisoes,
                                      args.versoes, parse_ranges(args.sortear),
                                      args.semente_sorteio, args.processos)
        print(f"Pronto. Geradas agora: {generated}. Versões em {args.saida}/v*")
        return generated
    generated = generate(args.pasta, args.saida, args.config, args.divisoes,
                         args.processos)
    print(f"Pronto. Geradas agora: {generated}. Copas em {args.saida}")
    return generated


if __name__ == "__main__":
    main()
