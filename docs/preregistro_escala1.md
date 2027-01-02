# Pré-registro (exploratório): aluno Dt2 na escala 1,0

Registrado em 01/01/2027, antes de gerar o conjunto e de treinar.

## Motivação

Com o Detectree2 como professor (`docs/preregistro_professor_dt2.md`), o
aluno fica igual ao professor em F1 (0,301 contra 0,316, IC da diferença
cruzando zero), erra menos a contagem e a área, mas perde nos contornos finos:
F1 com IoU 0,75 de 0,033 contra 0,060. O aluno vê a foto na escala 0,5
(500 px); o Detectree2, na de 1000 px. A hipótese é que metade da resolução
limita o contorno e, com ele, o F1.

## A mudança: só a escala

- Conjunto `data/cerrado_v2_1000`: os mesmos voos (treino 2025-01-27 voo1,
  validação voo2), foto inteira, escala 1,0 (1000 px).
- Copas do mesmo Detectree2 (escala 1,0, limiar 0,3), agora sem reduzir
  (`data/pseudo/cerrado_dt2_1000`).
- Aluno: os parâmetros de `runs/dt2_e1_s0..2` (Etapa 1), pelo
  `repeat_run.py`, trocando só `--pasta` e `--copas`. Só a Etapa 1: a Etapa 2
  não acrescentou nada (+0,003) e dobraria a memória.
- Avaliação: as mesmas 50 fotos de calibração. O aluno prevê na foto de 1000
  px e as copas são reduzidas para a escala 0,5 dos rótulos
  (`scripts/predict_at_scale.py`).

**Declarado:** é exploratório. O conjunto de calibração já foi usado várias
vezes; esta é a última comparação nele antes do teste do Felipe.

## Hipótese e regra, fixadas agora

- **H:** o aluno na escala 1,0 tem F1 maior que o aluno Dt2 E2 atual
  (`runs/dt2_e2_s0..2`, F1 0,301), com IC de 95 % acima de zero.
- Se H se confirmar, o aluno na escala 1,0 substitui o atual no teste do
  Felipe (e, então, também é comparado com o Detectree2). Se não, o aluno atual
  fica, e esta tentativa entra no artigo como resultado negativo.
- Se faltar memória na GPU, a tentativa é registrada e abandonada, sem outras
  variações.
- Prazo: se não estiver rodando até 02/01 à noite, é abandonada.

## Comandos (servidor)

```
python3 scripts/prepare_cerrado.py --saida data/cerrado_v2_1000 --treino 2025-01-27-voo1 \
    --val 2025-01-27-voo2 --escala 1.0 --recorte 1000 --sobreposicao 0
~/envs/dt2/bin/python scripts/teacher_detectree2.py --pasta data/cerrado_v2_1000 \
    --pesos modelos/detectree2_230103.pth --reamostrar 1.0 --limiar-score 0.3 \
    --saida data/pseudo/cerrado_dt2_1000 --divisoes train val
bash scripts/run_dt2_escala1.sh 0      # e, em paralelo, bash scripts/run_dt2_escala1.sh 1
python3 scripts/final_test.py "Aluno Dt2 E2=runs/dt2_e2_s*" "Aluno Dt2 x1=runs/dt2_x1_e1_s*" \
    --extra "Detectree2=previsoes_externas/dt2_calib_1.0_s0.3" \
    --comparar "Aluno Dt2 x1" "Aluno Dt2 E2" --comparar "Aluno Dt2 x1" "Detectree2" \
    --pasta data/cerrado_v2 --copas data/pseudo/cerrado_v3 --previsoes previsoes_calibracao \
    --saida saidas/calib_escala1 --motivo "aluno Dt2 na escala 1,0 (preregistro_escala1.md)"
```

## Resultado (02/01/2027): abandonado por falta de memória

O primeiro treino na escala 1,0 (`dt2_x1_e1_s0`, GPU 0) parou com
`CUDA out of memory` (7,8 GB da RTX 2080; faltaram 308 MB na cabeça de
máscara), mesmo com lote 1, precisão mista e
`PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128`. Pela regra fixada, a
tentativa é registrada e abandonada, sem outras variações (recortes menores,
congelar camadas ou outra GPU mudariam mais de uma coisa ao mesmo tempo).

Fica o aluno Dt2 E2 na escala 0,5 (`runs/dt2_e2_s0..2`) para o teste do
Felipe. No artigo, a diferença nos contornos finos (F1 com IoU 0,75) é
atribuída, como hipótese, à resolução do aluno, e a escala 1,0 fica como
trabalho futuro, limitada pela memória da GPU.
