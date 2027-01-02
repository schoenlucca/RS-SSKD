# Pré-registro (exploratório): aluno ruidoso e copas incertas

Registrado em 02/01/2027, antes de rodar os treinos e de ver qualquer
resultado deles.

## Motivação

Com o Detectree2 como professor, o aluno empata com ele na calibração (F1
0,301 contra 0,316; −0,015 [−0,037; 0,008]). O experimento de ruído no AgML
mostrou que o aluno supera o professor quando os erros do professor são
aleatórios e herda os sistemáticos. Dois erros sistemáticos prováveis do
treino atual:

1. **O aluno copia o professor porque vê a mesma imagem que ele.** Hoje o
   único aumento de dados são as 8 orientações exatas. No auto-treino com
   "aluno ruidoso" (Xie et al., 2020), o aluno só supera o professor quando
   aprende com entradas perturbadas.
2. **O que o professor não marca vira fundo.** O Detectree2 tem revocação de
   0,32 no Cerrado: cerca de 2/3 das copas da referência não têm copa do
   professor e entram no treino como fundo. É um erro de omissão, sistemático.

## As variantes (Etapa 1, 3 sementes cada)

Base: `runs/dt2_e1_s0..2` (aluno Dt2, Etapa 1, F1 0,299). Cada variante repete
os parâmetros do `config.json` da base pelo `repeat_run.py`, trocando só:

- **A, aumento forte** (`--aumento forte`, `rsskd/augment.py::StrongAugment`):
  as 8 orientações + um ganho por banda e um brilho comum, sorteados em
  [0,8; 1,2], + ruído gaussiano de 5 % do desvio de cada banda, sobre as
  bandas brutas (antes do NDVI).
- **B, copas incertas ignoradas** (`--ignorar`, `rsskd/ignore.py`): as
  detecções do mesmo Detectree2 (escala 1,0) com score de 0,1 até 0,3 ficam
  fora da perda. Âncoras do RPN e propostas do ROI de fundo com IoU ≥ 0,5 com
  uma delas são descartadas. As copas do professor (score ≥ 0,3) são as
  mesmas de `data/pseudo/cerrado_dt2_500`.
- **AB:** as duas juntas.

Só a Etapa 1: a Etapa 2 acrescentou +0,003 (não significativo) com esse
professor.

## Hipóteses e regra, fixadas agora

Na calibração (as 50 fotos do Lucca), bootstrap pareado por imagem, sementes
juntas:

- **H_A, H_B, H_AB:** a variante tem F1 maior que a base (`dt2_e1`).
- São três comparações: a significância exigida é p < 0,0167 (Bonferroni,
  0,05 / 3).
- **Regra:** se uma ou mais variantes passarem, a de maior F1 substitui o
  aluno Dt2 E2 no teste do Felipe, e o artigo relata as três. Se nenhuma
  passar, fica o aluno Dt2 E2 e as três entram como resultado negativo, em
  uma frase.
- **Secundária (descritiva):** a variante escolhida contra o Detectree2, com as
  métricas do `--comparar`.
- Nada mais é testado na calibração depois disto. É o último uso desse
  conjunto antes do teste do Felipe.

## Comandos (servidor)

```
# GPU 1: as copas incertas (cerca de 50 min), depois os treinos B e AB s2
CUDA_VISIBLE_DEVICES=1 ~/envs/dt2/bin/python scripts/teacher_detectree2.py \
    --pasta data/cerrado_v2_500 --pesos modelos/detectree2_230103.pth --reamostrar 1.0 \
    --limiar-score 0.3 --ignorar-abaixo-de 0.1 --saida data/pseudo/cerrado_dt2_500_ignorar \
    --divisoes train val && touch data/pseudo/cerrado_dt2_500_ignorar/.pronto
bash scripts/run_aluno_ruidoso.sh 1
# GPU 0, em paralelo: A, depois AB s0 e s1
bash scripts/run_aluno_ruidoso.sh 0
# Avaliação
python3 scripts/final_test.py "Aluno Dt2 E1=runs/dt2_e1_s*" "A forte=runs/dt2a_e1_s*" \
    "B ignora=runs/dt2b_e1_s*" "AB=runs/dt2ab_e1_s*" \
    --extra "Detectree2=previsoes_externas/dt2_calib_1.0_s0.3" \
    --comparar "A forte" "Aluno Dt2 E1" --comparar "B ignora" "Aluno Dt2 E1" \
    --comparar "AB" "Aluno Dt2 E1" --comparar "AB" "Detectree2" \
    --comparar "A forte" "Detectree2" --comparar "B ignora" "Detectree2" \
    --pasta data/cerrado_v2 --copas data/pseudo/cerrado_v3 --previsoes previsoes_calibracao \
    --saida saidas/calib_aluno_ruidoso --motivo "aluno ruidoso (preregistro_aluno_ruidoso.md)"
```
