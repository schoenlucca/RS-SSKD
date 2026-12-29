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

(nenhum: o experimento rodou como registrado, em 29/12/2026)

## Resultado (29/12/2026)

`scripts/summarize_noise.py`, teste do AgML (60 imagens), F1 com IoU ≥ 0,5,
três sementes por professor:

| Erro | Taxa | Professor | Aluno (média ± dp) | Ganho do aluno [IC 95%] | p |
|---|---|---|---|---|---|
| aleatório | 0 | 1,000 | 0,817 ± 0,009 | −0,183 [−0,205; −0,163] | 0,000 |
| aleatório | 0,2 | 0,887 | 0,790 ± 0,004 | −0,097 [−0,127; −0,068] | 0,000 |
| aleatório | 0,4 | 0,756 | 0,760 ± 0,008 | +0,003 [−0,029; 0,033] | 0,826 |
| aleatório | 0,6 | 0,634 | 0,674 ± 0,014 | +0,041 [0,007; 0,073] | 0,015 |
| sistemático | 0,2 | 0,910 | 0,706 ± 0,035 | −0,206 [−0,231; −0,182] | 0,000 |
| sistemático | 0,4 | 0,833 | 0,443 ± 0,067 | −0,398 [−0,421; −0,376] | 0,000 |

- **H1: confirmada só em parte.** O ganho é positivo com taxa 0,6 (IC acima
  de zero), nulo com 0,4 e negativo com 0,2. O ganho cresce com a taxa, como
  previsto, mas não é positivo nas três.
- **H2: confirmada.** Com erro sistemático, o ganho é menor que com erro
  aleatório na mesma taxa (0,2: −0,206 contra −0,097; 0,4: −0,398 contra
  +0,003), e os dois IC ficam abaixo de zero.

**Falha do desenho.** H1 não levou em conta o teto do aluno: com o professor
perfeito, o aluno desta receita (4 épocas) chega a F1 0,817, não a 1. Abaixo
desse teto, o ganho bruto mistura a capacidade do aluno com a correção do
erro do professor.

## Análise exploratória (não registrada antes)

Para separar as duas coisas, a perda de cada um em relação ao seu próprio
ponto sem erro (taxa 0): professor 1,000, aluno 0,817.

| Erro | Taxa | Perda do professor | Perda do aluno |
|---|---|---|---|
| aleatório | 0,2 | −0,113 | −0,027 |
| aleatório | 0,4 | −0,244 | −0,057 |
| aleatório | 0,6 | −0,366 | −0,143 |
| sistemático | 0,2 | −0,090 | −0,111 |
| sistemático | 0,4 | −0,167 | −0,374 |

Com erro aleatório, o aluno perde de um quarto a dois quintos do que o
professor perde: absorve a maior parte do ruído. Com erro sistemático, perde
mais que o professor, mais que o dobro com taxa 0,4: generaliza o viés para
copas que o professor deixava inteiras. Esta leitura foi feita depois de ver
os resultados e entra no artigo como exploratória.
