#!/usr/bin/env bash
# Aluno Dt2, Etapa 1, na escala 1,0 (docs/preregistro_escala1.md): os mesmos
# parâmetros de runs/dt2_e1_s*, trocando só o conjunto e as copas; depois, as
# previsões na calibração, reduzidas para a escala 0,5 dos rótulos.
#   bash scripts/run_dt2_escala1.sh 0   # GPU 0: sementes 0 e 2
#   bash scripts/run_dt2_escala1.sh 1   # GPU 1: semente 1
set -euo pipefail
GPU="$1"
PASTA=data/cerrado_v2_1000
COPAS=data/pseudo/cerrado_dt2_1000
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128
[ -f "$COPAS/parametros.json" ] || { echo "Falta $COPAS: rode antes o teacher_detectree2.py"; exit 1; }
mkdir -p logs
if [ "$GPU" = 0 ]; then SEM="0 2"; else SEM="1"; fi
for r in $SEM; do
    nome="dt2_x1_e1_s$r"
    if [ ! -f "previsoes_calibracao/$nome/info.json" ]; then
        echo "== $nome ($(date +%H:%M))"
        CUDA_VISIBLE_DEVICES="$GPU" python3 scripts/repeat_run.py --base "runs/dt2_e1_s$r" \
            --nome "$nome" --troca "pasta=$PASTA" --troca "copas=$COPAS" > "logs/$nome.log" 2>&1
        CUDA_VISIBLE_DEVICES="$GPU" python3 scripts/predict_at_scale.py --run "runs/$nome" \
            --pasta data/cerrado_v2 --escala 1.0 --saida "previsoes_calibracao/$nome" \
            >> "logs/$nome.log" 2>&1
    fi
done
echo "pronto ($(date +%H:%M))"
