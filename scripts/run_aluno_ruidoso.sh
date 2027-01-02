#!/usr/bin/env bash
# Aluno ruidoso (docs/preregistro_aluno_ruidoso.md): a Etapa 1 do aluno Dt2
# (runs/dt2_e1_s*) com os mesmos parâmetros, trocando só
#   A  = --aumento forte
#   B  = --ignorar (copas incertas do Detectree2, score 0,1 a 0,3)
#   AB = os dois.
#   bash scripts/run_aluno_ruidoso.sh 0   # GPU 0: A s0-s2, depois AB s0 e s1
#   bash scripts/run_aluno_ruidoso.sh 1   # GPU 1: B s0-s2, depois AB s2
# A GPU 1 espera as copas incertas (teacher_detectree2.py --ignorar-abaixo-de).
set -euo pipefail
GPU="$1"
IGN=data/pseudo/cerrado_dt2_500_ignorar
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128
mkdir -p logs

completo() {
    python3 - "$1" <<'P'
import json, sys
from pathlib import Path
d = Path(sys.argv[1])
try:
    n = len((d / "historico.csv").read_text().strip().splitlines()) - 1
    e = json.loads((d / "config.json").read_text())["epocas"]
except (OSError, KeyError, ValueError):
    sys.exit(1)
sys.exit(0 if n >= e else 1)
P
}

treino() {  # variante semente
    local v="$1" r="$2" nome="dt2${1,,}_e1_s$2"; shift 2
    local trocas=()
    [[ "$v" == *A* ]] && trocas+=(--troca "aumento=forte")
    if [[ "$v" == *B* ]]; then
        until [ -f "$IGN/parametros.json" ] && [ -f "$IGN/.pronto" ]; do
            echo "esperando $IGN"; sleep 120; done
        trocas+=(--troca "ignorar=$IGN")
    fi
    if completo "runs/$nome"; then echo "$nome já completo"; return; fi
    echo "== $nome ($(date +%H:%M))"
    CUDA_VISIBLE_DEVICES="$GPU" python3 scripts/repeat_run.py --base "runs/dt2_e1_s$r" \
        --nome "$nome" "${trocas[@]}" > "logs/$nome.log" 2>&1
}

if [ "$GPU" = 0 ]; then
    for r in 0 1 2; do treino A "$r"; done
    for r in 0 1; do treino AB "$r"; done
else
    for r in 0 1 2; do treino B "$r"; done
    treino AB 2
fi
echo "pronto ($(date +%H:%M))"
