# Pré-registro: quantos rótulos à mão vale o professor (Cerrado)

Registrado em 29/12/2026, antes de qualquer treino deste experimento e antes
de os rótulos do teste final (Felipe, voo de 28/08/2024) existirem. Mudanças
depois desta data entram em "Desvios", com data e motivo.

## Pergunta

O aluno aprende com o professor TEBAKA, sem nenhum rótulo à mão. Quanto isso
vale em fotos rotuladas? Duas formas de usar k fotos rotuladas:

- **Supervisionado:** Mask R-CNN treinado só com as k fotos (pesos iniciais do
  ImageNet, como o aluno).
- **Aluno + ajuste:** o aluno já treinado com o professor, ajustado com as
  mesmas k fotos.

## Dados

- **Fotos rotuladas para treinar:** as 50 fotos do Lucca (voo de 28/01/2025),
  o conjunto de calibração. `scripts/make_labeled_subsets.py --semente 0`
  separa 15 fotos fixas para validação (escolha do melhor modelo, contra os
  rótulos) e deixa 35 no reservatório. Para k = 5, 10, 25, três repetições
  (r = 0, 1, 2) sorteiam fotos diferentes, aninhadas (as 5 estão dentro das
  10, que estão dentro das 25). k = 35 (o reservatório inteiro) tem uma
  repetição. Cada foto vira 4 recortes de 256 px.
- **Teste final:** as 50 fotos do Felipe (voo de 28/08/2024, estação seca),
  com o protocolo de rotulagem completa. Usado uma vez, para tudo junto.

## Treinos

Os mesmos parâmetros do aluno (`train_student.py`: lote 2, lr 0,005,
aquecimento de 200 passos), sem consistência e sem parada antecipada. O
número de épocas iguala os passos (~1.000) entre os tamanhos: k = 5: 100
épocas; k = 10: 50; k = 25: 20; k = 35: 15. A semente do treino é a da
repetição. O modelo avaliado é o `melhor.pt`, pelo F1 contra os rótulos da
validação. Sem TTA.

- Supervisionado: `--copas <conjunto>/copas`, pesos do ImageNet.
- Aluno + ajuste: o mesmo, com `--iniciar-de` no aluno final, escolhido na
  calibração antes do teste (anotar aqui qual, com data, antes de rodar).

Referências na mesma tabela: o TEBAKA e o aluno sem ajuste (k = 0).

## Medidas

- **Principal:** F1 por copa com IoU ≥ 0,5 no teste final.
- Para cada k: diferença (aluno + ajuste) − (supervisionado), com bootstrap
  pareado nas imagens (repetições juntas, 10.000 sorteios) e IC 95%.
- **Equivalência:** o menor k em que o supervisionado alcança o aluno sem
  ajuste (k = 0), interpolando entre os k testados: "o professor vale cerca de
  k fotos rotuladas".
- **Secundárias:** F1 com IoU 0,25 e 0,75, erro de contagem, KL de áreas.

## Hipóteses

- **H3:** com k = 5 e k = 10, o aluno + ajuste supera o supervisionado (IC 95%
  acima de zero).
- **H4:** a diferença diminui à medida que k cresce.

Se H3 falhar, os pseudo-rótulos do professor não ajudam quando há algumas
fotos rotuladas, e isso será relatado.

## Comandos

```
python3 scripts/make_labeled_subsets.py --k 5 10 25 35 --repeticoes 3 --teste <pasta do teste do Felipe>
```

## Desvios

**31/12/2026, antes de qualquer avaliação no teste final.** A calibração do
Cerrado (`docs/calibracao_cerrado.md`) mostrou que treinar com a foto inteira
(500 px na escala do modelo) é melhor que com recortes de 256 px, e o aluno
final passou a ser a Etapa 2 com foto inteira (`runs/cal_inteiro_kd_s*`).
Para a comparação não ficar injusta a favor do aluno, as duas condições deste
experimento passam a usar a foto inteira também:

- Conjuntos: `make_labeled_subsets.py --recorte 500 --saida data/rotulos_k500`
  (as mesmas fotos, a mesma semente, uma imagem por foto em vez de 4 recortes).
- Lote 1 (memória), e as épocas recalculadas para os mesmos ~1.000 passos:
  k = 5: 200 épocas; k = 10: 100; k = 25: 40; k = 35: 29.
- Aluno + ajuste: `--iniciar-de runs/cal_inteiro_kd_s<r>/melhor.pt`, a semente
  r do aluno final para a repetição r.
- Os treinos supervisionados com recortes de 256 (`runs/sup_k*`) ficam
  guardados e são relatados como estão, sem entrar na comparação principal.
- Comandos: `scripts/run_rotulos500.sh`.
