# Calibração do aluno no Cerrado

Registrado em 30/12/2026, antes de rodar. Escolhe, no conjunto de calibração
(as 50 fotos do Lucca, voo de 28/01/2025, em `data/cerrado_v2`, divisão
`test`), qual mudança no aluno entra no teste final (as 50 fotos do Felipe).
Nada aqui olha o teste do Felipe.

## O problema que as mudanças atacam

Com o professor recalibrado, o aluno empata com ele (F1 0,109 contra 0,108)
e fragmenta mais o dossel: erra a contagem em 26 copas por foto, contra 14 do
professor. O experimento de ruído explica: o erro do TEBAKA no Cerrado é
sistemático (partir copas grandes), e o aluno amplia erro sistemático.

## As três mudanças

| Nome | Mudança | Por quê |
|---|---|---|
| `cal_inteiro` | Treinar com a foto inteira (500 × 500 px na escala do modelo) em vez de recortes de 256 px | Num recorte de 256, as copas grandes aparecem cortadas na borda, e o aluno aprende copas menores do que são |
| `cal_regra_peq` | Regra de área espelhada (`--regra-lado pequenas`, `--mu-max 0.3`, área de referência = mediana das caixas do TEBAKA no treino) | A regra 1 de Harmon pune copas **grandes** demais; o espelho pune os **fragmentos**, o erro medido no Cerrado. É conhecimento a priori, sem rótulo |
| `cal_consist` | Consistência ligada (`--peso-consistencia 1`) | Todos os treinos do Cerrado usaram 0; a consistência entre rotações e espelhamentos é a parte autossupervisionada do RS-SSKD |

A referência é o `cerrado_v3_l0` já treinado (Etapa 1, recortes de 256,
professor recalibrado, sem regra, sem consistência).

## Regra de escolha (fixada agora)

1. Uma semente (0) de cada mudança. Medida: F1 com IoU 0,5 contra os
   rótulos do Lucca, sem TTA, pelo `final_test.py` com
   `--saida saidas/calibracao`.
2. Entra no teste final a mudança com o maior F1 que supere a referência
   (`cerrado_v3_l0_s0`) em pelo menos 0,01. Se nenhuma superar, o aluno final
   é a referência.
3. A escolhida é treinada com as sementes 1 e 2, e entra também a Etapa 2
   (autodestilação) com a mesma mudança, como no resto do projeto.

O conjunto de calibração já foi olhado várias vezes; por isso ele serve para
escolher, e o teste do Felipe, nunca visto, é que mede.

## Comandos (servidor)

Foto inteira, uma vez:

```
python3 scripts/prepare_cerrado.py --saida data/cerrado_v2_500 --treino 2025-01-27-voo1 \
    --val 2025-01-27-voo2 --recorte 500 --sobreposicao 0
cp data/cerrado_v2/test.parquet data/cerrado_v2_500/
python3 scripts/generate_pseudolabels.py --pasta data/cerrado_v2_500 \
    --config configs/cerrado_teacher.json --saida data/pseudo/cerrado_v3_500 \
    --divisoes train val test --processos 8
```

Treinos (`C` como nos treinos do Cerrado):

```
C="--entrada configs/cerrado_entrada.json --epocas 4 --paciencia 0 --amp"
python3 scripts/train_student.py --nome cal_inteiro_s0 --semente 0 --pasta data/cerrado_v2_500 \
    --copas data/pseudo/cerrado_v3_500 --lote 1 --peso-consistencia 0 $C
python3 scripts/train_student.py --nome cal_regra_peq_s0 --semente 0 --pasta data/cerrado_v2 \
    --copas data/pseudo/cerrado_v3 --peso-consistencia 0 --mu-max 0.3 --regra-lado pequenas $C
python3 scripts/train_student.py --nome cal_consist_s0 --semente 0 --pasta data/cerrado_v2 \
    --copas data/pseudo/cerrado_v3 --peso-consistencia 1 $C
```

Avaliação na calibração:

```
python3 scripts/final_test.py "Referência=runs/cerrado_v3_l0_s0" "Foto inteira=runs/cal_inteiro_s0" \
    "Regra espelhada=runs/cal_regra_peq_s0" "Consistência=runs/cal_consist_s0" \
    --pasta data/cerrado_v2 --copas data/pseudo/cerrado_v3 --previsoes previsoes_calibracao \
    --saida saidas/calibracao --motivo "calibracao no conjunto do Lucca (calibracao_cerrado.md)"
```

## Resultado

(a preencher)
