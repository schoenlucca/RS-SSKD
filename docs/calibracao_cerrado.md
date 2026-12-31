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

## Resultado (31/12/2026)

`saidas/calibracao/teste_final.md`, conjunto de calibração (50 fotos do Lucca),
uma semente, sem TTA:

| Método | P | R | F1 | F1 (IoU 0,25) | Erro contagem | KL área | Erro de área (copas comuns) |
|---|---|---|---|---|---|---|---|
| TEBAKA | 0,09 | 0,14 | 0,108 | 0,448 | 14,0 | 0,12 | 0,279 |
| Referência (`cerrado_v3_l0_s0`) | 0,08 | 0,16 | 0,106 | 0,382 | 27,1 | 0,24 | 0,264 |
| Foto inteira | 0,10 | 0,15 | **0,121** | 0,445 | 15,8 | 0,13 | 0,241 |
| Regra espelhada | 0,08 | 0,16 | 0,105 | 0,371 | 30,0 | 0,27 | 0,263 |
| Consistência | 0,08 | 0,16 | 0,109 | 0,387 | 26,9 | 0,28 | 0,242 |

Diferença de F1 para o TEBAKA: foto inteira +0,012 [0,002; 0,023] (p = 0,022);
referência −0,002; regra espelhada −0,004; consistência +0,001 (os três com IC
cruzando zero).

**Escolha, pela regra fixada:** a foto inteira supera a referência em 0,015
(≥ 0,01) e é a única que supera o TEBAKA com IC acima de zero. Entra no teste
final. A regra espelhada e a consistência não ajudaram o F1.

**Leitura:** com a foto inteira, o erro de contagem do aluno cai de 27 para
16 copas por foto e o KL de áreas de 0,24 para 0,13: o aluno deixa de
fragmentar mais que o professor. Isso confirma que parte da fragmentação vinha
das copas cortadas na borda dos recortes de 256 px. Ressalva: uma semente, num
conjunto já olhado várias vezes; o efeito tem de se manter nas sementes 1 e 2
e, depois, no teste do Felipe.

**Próximo passo (regra 3):** sementes 1 e 2 da foto inteira e a Etapa 2
(autodestilação) com a foto inteira, sementes 0 a 2, professor `cal_inteiro_s0`.

## Resultado com 3 sementes (31/12/2026)

`saidas/calibracao_3s/teste_final.md`, conjunto de calibração, sem TTA. Os
treinos da Etapa 2 com foto inteira precisaram de
`PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128` (sem isso, faltava memória na
validação, com professor e aluno na mesma GPU); o treino não muda.

| Método | P | R | F1 | F1 (IoU 0,25) | Erro contagem | KL área | Erro de área (copas comuns) |
|---|---|---|---|---|---|---|---|
| TEBAKA | 0,09 | 0,14 | 0,108 | 0,448 | 14,0 | 0,12 | 0,282 |
| Referência (recortes de 256) | 0,08 | 0,16 | 0,106 ± 0,003 | 0,383 | 27,3 | 0,26 | 0,266 |
| Etapa 1, foto inteira | 0,10 | 0,16 | 0,125 ± 0,004 | 0,443 | 15,5 | 0,12 | 0,244 |
| Etapa 2, foto inteira | 0,11 | 0,16 | **0,128 ± 0,002** | 0,453 | 14,5 | 0,11 | 0,248 |

Diferenças de F1 (bootstrap pareado, sementes juntas):

- Etapa 1, foto inteira − TEBAKA: +0,016 [0,006; 0,027], p = 0,002
- Etapa 2, foto inteira − TEBAKA: +0,020 [0,009; 0,030], p < 0,001
- Etapa 1, foto inteira − referência: +0,018 [0,012; 0,025], p < 0,001
- Referência − TEBAKA: −0,002 [−0,011; 0,007]

**Conclusão da calibração:** o efeito da foto inteira se mantém nas três
sementes. O aluno final é a **Etapa 2 com foto inteira**
(`runs/cal_inteiro_kd_s0..2`), congelado a partir de agora para o teste do
Felipe e para o "aluno + ajuste" (`docs/preregistro_rotulos.md`).

