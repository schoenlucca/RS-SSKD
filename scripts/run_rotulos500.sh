#!/usr/bin/env bash
# Experimento de eficiência de rótulos com foto inteira (docs/preregistro_rotulos.md, desvio de 31/12/2026).
# Uso, no servidor, dentro do tmux, uma GPU por chamada:
#     bash scripts/run_rotulos500.sh 0     # GPU 0: metade dos treinos
#     bash scripts/run_rotulos500.sh 1     # GPU 1: a outra metade
# Cada GPU faz 5 treinos supervisionados e 5 de aluno + ajuste (cerca de 1.000 passos cada).
# Os conjuntos (data/rotulos_k500) são montados na primeira chamada, se não existirem.
set -euo pipefail
GPU="${1:?diga a GPU: 0 ou 1}"
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128

if [ ! -f data/rotulos_k500/plano.json ]; then
    if [ "$GPU" = "0" ]; then
        python3 scripts/make_labeled_subsets.py --k 5 10 25 35 --repeticoes 3 --recorte 500 \
            --saida data/rotulos_k500
    else
        echo "Esperando a GPU 0 montar data/rotulos_k500..."
        while [ ! -f data/rotulos_k500/plano.json ]; do sleep 30; done
    fi
fi

B="--entrada configs/cerrado_entrada.json --paciencia 0 --peso-consistencia 0 --amp --lote 1"
epocas() { case "$1" in 5) echo 200;; 10) echo 100;; 25) echo 40;; 35) echo 29;; esac; }

if [ "$GPU" = "0" ]; then CONJ="5:0 5:1 5:2 10:0 35:0"; else CONJ="10:1 10:2 25:0 25:1 25:2"; fi

for c in $CONJ; do
    k="${c%%:*}"; r="${c##*:}"; e="$(epocas "$k")"; d="data/rotulos_k500/k${k}_r${r}"
    for cond in sup aj; do
        nome="${cond}500_k${k}_r${r}"
        h="runs/$nome/historico.csv"
        if [ -f "$h" ] && [ $(( $(wc -l < "$h") - 1 )) -ge "$e" ]; then
            echo "== $nome já terminou, pulando"; continue
        fi
        extra=""
        [ "$cond" = "aj" ] && extra="--iniciar-de runs/cal_inteiro_kd_s${r}/melhor.pt"
        echo "== $nome (k=$k, repetição $r, $e épocas) $(date '+%H:%M')"
        CUDA_VISIBLE_DEVICES="$GPU" python3 scripts/train_student.py --nome "$nome" --semente "$r" \
            --pasta "$d" --copas "$d/copas" --epocas "$e" $B $extra
    done
done
echo "GPU $GPU: pronto $(date '+%H:%M')"
