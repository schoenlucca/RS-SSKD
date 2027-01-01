# Pré-registro: Detectree2 como professor do RS-SSKD

Registrado em 31/12/2026, antes de gerar as copas e de treinar.

## Motivação

Na calibração (`saidas/calib_detectree2/teste_final.md`), o Detectree2
pré-treinado (Ball et al., 2023; Mask R-CNN R101-FPN treinado em copas de
floresta tropical, em RGB) chega a F1 ≈ 0,32 nas 50 fotos do Lucca. O TEBAKA
chega a 0,108, e o nosso aluno final, a 0,128 (+0,020 sobre o TEBAKA). O
Detectree2 também erra menos a área das copas que todos acertam (erro relativo
0,12 a 0,15, contra 0,28 do aluno).

O experimento de ruído no AgML (`docs/preregistro_ruido.md`) mostrou que o
aluno filtra erros aleatórios do professor e amplifica os sistemáticos. O
teto do aluno é o professor. Com o TEBAKA no dossel fechado do Cerrado, o
teto é baixo.

## A mudança: só o professor

- **Professor:** o Detectree2 congelado, na configuração de maior F1 na
  calibração: escala 1,0, limiar de score 0,3. Roda na foto RGB (`_D.JPG`) de
  cada disparo dos voos de treino e validação (2025-01-27 voo1 e voo2). As
  copas vão para as bandas com o mesmo registro por correlação de fase da
  rotulagem e para a escala do modelo (0,5). Onde duas máscaras se sobrepõem,
  fica a de score maior. Nenhum rótulo do Cerrado é usado.
- **Aluno:** o RS-SSKD exatamente como no aluno final. Mesmos parâmetros de
  `runs/cal_inteiro_s0..2` (Etapa 1) e `runs/cal_inteiro_kd_s0..2` (Etapa 2,
  autodestilação), copiados do `config.json` de cada um pelo
  `scripts/repeat_run.py`. Só `--copas` muda (e o caminho do professor da
  Etapa 2, que passa a ser a Etapa 1 nova). Entrada multiespectral (4 bandas
  + NDVI), foto inteira, 3 sementes.

**Declarado:** a escala e o limiar do Detectree2 foram escolhidos no conjunto
de calibração, a mesma regra usada para escolher o nosso método. O teste do
Felipe (voo de 28/08/2024) continua intocado e é usado uma vez, com todos os
métodos.

## Hipóteses (na calibração, 3 sementes, bootstrap pareado por imagem)

- **H1:** o aluno da Etapa 2 com o Detectree2 como professor tem F1 maior
  que o do próprio Detectree2. Aceita se o IC de 95 % da diferença ficar
  acima de zero.
- **H2:** o aluno com o Detectree2 supera o aluno com o TEBAKA
  (`cal_inteiro_kd_s*`, F1 0,128).
- **H3 (exploratória):** a Etapa 2 supera a Etapa 1 com o novo professor.

## Regra de decisão, fixada agora

O aluno da Etapa 2 com o Detectree2 (`runs/dt2_e2_s0..2`) entra no teste do
Felipe qualquer que seja o resultado, ao lado do aluno com o TEBAKA, do
TEBAKA, do Detectree2 e do SAM. Nada mais é ajustado depois de ver a
calibração.

- Se H1 se confirmar: o resultado central do artigo é que o RS-SSKD supera o
  professor também quando o professor é um modelo pré-treinado em outro
  bioma e outro sensor.
- Se H1 falhar e H2 se confirmar: o artigo relata que o RS-SSKD transfere o
  conhecimento do Detectree2 (RGB) para um aluno multiespectral sem rótulos,
  e diz quanto fica abaixo dele.
- Os dois resultados são relatados, com o experimento de ruído explicando o
  que se observa.

## Comandos (servidor)

```
python3 scripts/teacher_detectree2.py --pasta data/cerrado_v2_500 \
    --pesos modelos/detectree2.pth --reamostrar 1.0 --limiar-score 0.3 \
    --saida data/pseudo/cerrado_dt2_500 --divisoes train val
python3 scripts/summarize_pseudolabels.py data/pseudo/cerrado_dt2_500
bash scripts/run_professor_dt2.sh 0     # numa janela do tmux
bash scripts/run_professor_dt2.sh 1     # noutra
```

Avaliação na calibração (as previsões do Detectree2 já importadas em
`previsoes/` na calibração anterior entram com `--extra`):

```
python3 scripts/final_test.py "Aluno TEBAKA=runs/cal_inteiro_kd_s*" \
    "Aluno Dt2 E1=runs/dt2_e1_s*" "Aluno Dt2 E2=runs/dt2_e2_s*" \
    --extra "Detectree2=<pasta das previsões x1.0 s0.3>" \
    --comparar "Aluno Dt2 E2" "Detectree2" --comparar "Aluno Dt2 E2" "Aluno TEBAKA" \
    --comparar "Aluno Dt2 E2" "Aluno Dt2 E1" \
    --pasta data/cerrado_v2 --copas data/pseudo/cerrado_v3 --previsoes previsoes_calibracao \
    --saida saidas/calib_professor_dt2 --motivo "professor Detectree2 (preregistro_professor_dt2.md)"
```

## Resultado na calibração (01/01/2027)

`saidas/calib_professor_dt2/teste_final.md`, 50 fotos do Lucca, sem TTA, 3
sementes (os 6 treinos levaram cerca de 9 min cada). As copas do Detectree2
nos voos de treino: 30,1 copas por foto no treino e 25,9 na validação (28,2
na calibração).

| Método | P | R | F1 | F1 (IoU 0,25) | F1 (IoU 0,75) | Erro contagem | KL área | Erro de área (55 copas comuns) |
|---|---|---|---|---|---|---|---|---|
| TEBAKA | 0,09 | 0,14 | 0,108 | 0,448 | 0,009 | 14,0 | 0,12 | 0,295 |
| Detectree2 (professor) | 0,31 | 0,32 | 0,316 | 0,556 | 0,060 | 6,6 | 0,11 | 0,207 |
| Aluno TEBAKA (Etapa 2) | 0,11 | 0,16 | 0,128 ± 0,002 | 0,453 | 0,009 | 14,5 | 0,11 | 0,257 |
| Aluno Dt2, Etapa 1 | 0,30 | 0,30 | 0,299 ± 0,005 | 0,570 | 0,031 | 5,8 | 0,10 | 0,199 |
| Aluno Dt2, Etapa 2 | 0,30 | 0,30 | 0,301 ± 0,004 | 0,567 | 0,033 | 5,6 | 0,10 | 0,193 |

Diferenças de F1 (bootstrap pareado por imagem, sementes juntas):

- Aluno Dt2 E2 − Detectree2: −0,015 [−0,037; 0,008], p = 0,20 (**H1 não confirmada**)
- Aluno Dt2 E2 − Aluno TEBAKA: +0,173 [0,147; 0,199], p < 0,001 (**H2 confirmada**)
- Aluno Dt2 E2 − Aluno Dt2 E1: +0,003 [−0,006; 0,010], p = 0,51 (H3 não confirmada)

**Leitura, pela regra fixada:** o aluno multiespectral, sem rótulos, fica
estatisticamente igual ao professor RGB em F1 (diferença dentro de ±0,04).
Conta melhor as copas (erro 5,6 contra 6,6), erra menos a área das copas
comuns (0,193 contra 0,207) e tem F1 um pouco maior com IoU 0,25 (0,567
contra 0,556). Perde com IoU 0,75 (0,033 contra 0,060): os contornos do aluno
são mais grosseiros, o que é esperado, porque ele prevê na escala 0,5 (500
px) e o Detectree2 na foto de 1000 px. A autodestilação (Etapa 2) não
acrescenta nada com esse professor, como já tinha sido quase nula com o TEBAKA.

O aluno Dt2 E2 (`runs/dt2_e2_s0..2`) entra no teste do Felipe, como fixado.
Tudo o que for testado daqui para a frente na calibração é exploratório, num
conjunto já usado várias vezes.

Nota técnica: o `export_predictions.py` exigia as copas do professor na
divisão avaliada, embora não as use para prever. Para esta avaliação, as
copas de teste do TEBAKA foram ligadas em `data/pseudo/cerrado_dt2_500/test`
só para passar essa checagem. Depois disso, o script foi corrigido para ler só
as bandas.
