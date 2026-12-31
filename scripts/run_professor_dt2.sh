#!/usr/bin/env bash
# RS-SSKD com o Detectree2 como professor (docs/preregistro_professor_dt2.md).
# Repete os treinos do aluno final (runs/cal_inteiro_s* e runs/cal_inteiro_kd_s*)
# com os mesmos parâmetros, trocando só as copas do professor.
#   bash scripts/run_professor_dt2.sh 0   # GPU 0: Etapa 1 s0; Etapa 2 s0 e s2
#   bash scripts/run_professor_dt2.sh 1   # GPU 1: Etapa 1 s1 e s2; Etapa 2 s1
set -euo pipefail
GPU="$1"
COPAS=data/pseudo/cerrado_dt2_500
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128
[ -f "$COPAS/parametros.json" ] || { echo "Falta $COPAS: rode antes o teacher_detectree2.py"; exit 1; }

completo() {  # o treino tem todas as épocas no historico.csv?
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

treino() {  # base nome [trocas...]
    local base="$1" nome="$2"; shift 2
    if completo "runs/$nome"; then echo "$nome já completo"; return; fi
    echo "== $nome ($(date +%H:%M))"
    CUDA_VISIBLE_DEVICES="$GPU" python3 scripts/repeat_run.py --base "$base" --nome "$nome" \
        --troca "copas=$COPAS" "$@" > "logs/$nome.log" 2>&1
}

etapa2() {  # semente
    local r="$1" prof novo
    prof=$(python3 -c "import json;print(json.load(open('runs/cal_inteiro_kd_s$r/config.json'))['professor'])")
    novo="${prof/cal_inteiro_s/dt2_e1_s}"
    until completo "$(dirname "$novo")"; do echo "esperando $(dirname "$novo")"; sleep 300; done
    treino "runs/cal_inteiro_kd_s$r" "dt2_e2_s$r" --troca "professor=$prof:$novo"
}

mkdir -p logs
# 3 treinos em cada GPU; a Etapa 2 espera o seu professor (Etapa 1) terminar.
if [ "$GPU" = 0 ]; then E1="0"; E2="0 2"; else E1="1 2"; E2="1"; fi
for r in $E1; do treino "runs/cal_inteiro_s$r" "dt2_e1_s$r"; done
for r in $E2; do etapa2 "$r"; done
echo "pronto ($(date +%H:%M))"
