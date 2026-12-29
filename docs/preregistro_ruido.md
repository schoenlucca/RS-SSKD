# Pré-registro: experimento de ruído do professor (AgML)

Registrado em 29/12/2026, antes de qualquer treino deste experimento. Mudanças
depois desta data entram na seção "Desvios", com data e motivo; nada é
apagado.

## Pergunta

O aluno (Mask R-CNN treinado só com as copas do professor) corrige os erros do
professor? De que tipo de erro?

Nos dados do Cerrado, o aluno empatou com o professor recalibrado. A
explicação proposta: o aluno aprende o padrão comum a milhares de recortes, e
por isso descarta erros que mudam de imagem para imagem (ruído), mas herda os
erros que se repetem sempre do mesmo jeito (viés). Este experimento testa
isso com professores de erro conhecido, fabricados a partir da referência do
AgML, que é completa.

## Professores

`scripts/make_noisy_teacher.py` estraga as copas da referência
(`rsskd/noise.py`), com a semente de ruído 0:

| Modo | Erro | Taxas |
|---|---|---|
| `aleatorio` | cada copa, com probabilidade = taxa, é apagada, partida em duas por uma reta ao acaso ou fundida com a vizinha mais próxima (um terço cada) | 0; 0,2; 0,4; 0,6 |
| `sistematico` | em toda imagem, a fração = taxa das maiores copas é partida ao meio, sempre na vertical | 0,2; 0,4 |

A taxa 0 é o professor perfeito: o teto do aluno com esta receita de treino.

## Aluno

O mesmo da Etapa 1 do artigo: Mask R-CNN com ResNet-101 + FPN, 5 bandas +
NDVI, 4 épocas, sem consistência e sem parada antecipada. Os parâmetros são os
de `runs/curto_l0_s0/config.json` (o treino curto do artigo da disciplina),
trocando só o `--copas`. Três sementes de treino (0, 1, 2) por professor. O
modelo avaliado é o `melhor.pt`, escolhido pela concordância com o próprio
professor com ruído na validação, sem olhar a referência. Sem TTA.

## Medidas

- **Principal:** F1 por copa com IoU ≥ 0,5, contra a referência, no teste do
  AgML (60 imagens). O ganho do aluno é F1(aluno) − F1(professor), com
  bootstrap pareado nas imagens (sementes juntas, 10.000 sorteios) e IC 95%.
- **Secundárias:** F1 com IoU 0,25 e 0,75, erro de contagem, KL da
  distribuição de áreas.

## Hipóteses

- **H1 (ruído):** com erro aleatório, o ganho do aluno é positivo (IC 95%
  acima de zero) para as taxas 0,2, 0,4 e 0,6, e maior com taxa maior.
- **H2 (viés):** com erro sistemático, o ganho do aluno é menor que com erro
  aleatório na mesma taxa (0,2 e 0,4), e o IC 95% inclui zero ou fica abaixo
  dele.

Se H1 falhar, a lógica professor-aluno não corrige nem o ruído nesta
configuração, e isso será relatado. Se H2 falhar (o aluno corrige também o
viés), a explicação do resultado do Cerrado está errada, e isso também será
relatado.

## Uso do teste

O teste do AgML já foi usado no artigo da disciplina. Aqui ele mede um efeito
controlado, não escolhe configuração: nada do aluno é ajustado depois de ver
estes resultados. Cada professor tem um `final_test.py` com
`--saida saidas/ruido/<modo>_<taxa>`, que guarda o próprio registro. Todos os
seis professores são relatados, dê o resultado que der.

## Comandos

No servidor, na raiz do repositório:

```
for t in 0 0.2 0.4 0.6; do python3 scripts/make_noisy_teacher.py --modo aleatorio --taxa $t; done
for t in 0.2 0.4; do python3 scripts/make_noisy_teacher.py --modo sistematico --taxa $t; done
```

Treinos (`$C` = os parâmetros do `curto_l0_s0`, sem `--copas` e sem `--nome`):

```
python3 scripts/run_seeds.py --nome ruido_aleatorio_0.4 --sementes 0 1 2 -- $C --copas data/pseudo/ruido/aleatorio_0.4
```

Avaliação, um professor por vez, e o resumo:

```
python3 scripts/final_test.py "Aluno=runs/ruido_aleatorio_0.4_s*" --copas data/pseudo/ruido/aleatorio_0.4 --saida saidas/ruido/aleatorio_0.4 --motivo "experimento de ruido (preregistro_ruido.md)"
python3 scripts/summarize_noise.py
```

## Desvios

(nenhum até agora)
