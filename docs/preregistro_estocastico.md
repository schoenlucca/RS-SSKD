# Pré-registro: professor estocástico (AgML)

Registrado em 30/12/2026, antes de qualquer treino deste experimento. Mudanças
depois desta data entram em "Desvios", com data e motivo.

## Motivação

O experimento de ruído (`docs/preregistro_ruido.md`) mostrou que o aluno
filtra erros aleatórios do professor, mas herda e amplia erros sistemáticos.
Um professor de parâmetros fixos erra sempre do mesmo jeito. A proposta é
sortear os parâmetros do TEBAKA por imagem e por leitura, para que o erro mude
de exemplo para exemplo e vire o tipo de erro que o aluno filtra.

Trabalho próximo, a citar e de que nos diferenciamos: Yang et al., "On the
Importance of Diversity When Training Deep Learning Segmentation Models with
Error-Prone Pseudo-Labels", Applied Sciences 14(12):5156, 2024. Eles sorteiam
o pseudo-rótulo a partir das probabilidades de um gerador treinado, em
segmentação semântica. Aqui o gerador é um professor por regras, sem treino,
o sorteio é nos parâmetros dele, a tarefa é segmentação por instância de
copas, e a motivação vem de um experimento controlado de viés contra ruído.

## Professores

- **Fixo:** o TEBAKA de `configs/agml_teacher.json` (distância mínima 18 px,
  limiares de NDVI −0,42), as copas de `data/pseudo/agml`.
- **Estocástico:** 6 versões das copas do treino, cada imagem com parâmetros
  sorteados por versão (semente 0), uniformes em:
  - distância mínima: 12 a 27 px (±50% em torno de 18);
  - limiares de NDVI (os dois iguais): −0,47 a −0,37 (±0,05 em torno de −0,42).

  A cada leitura de uma imagem no treino, o aluno recebe uma das 6 versões ao
  acaso. A validação (escolha do `melhor.pt`) usa o professor fixo nos dois
  casos.

As faixas foram escolhidas antes de qualquer resultado, como a vizinhança do
ponto calibrado; não serão ajustadas olhando o teste.

## Aluno

A mesma receita da Etapa 1 e do experimento de ruído: Mask R-CNN ResNet-101 +
FPN, 5 bandas + NDVI, 4 épocas, sem consistência, sem parada antecipada, sem
AMP, parâmetros padrão do `train_student.py`. Três sementes (0, 1, 2) para cada
professor, os dois grupos treinados no mesmo servidor. Sem TTA.

## Medidas

- **Principal:** F1 por copa com IoU ≥ 0,5 contra a referência, no teste do
  AgML (60 imagens); diferença (aluno estocástico) − (aluno fixo) com
  bootstrap pareado nas imagens (sementes juntas, 10.000 sorteios) e IC 95%
  (`final_test.py --comparar`).
- **Secundárias:** F1 com IoU 0,25 e 0,75, erro de contagem, KL de áreas; e o
  F1 das versões do professor estocástico na validação, para medir quanto o
  sorteio varia o professor.

## Hipóteses

- **H5:** o aluno estocástico supera o aluno fixo no F1 principal (IC 95% acima
  de zero).
- **H6:** o aluno estocástico erra menos a contagem e a distribuição de áreas
  (erro de contagem e KL menores).

Se H5 falhar, sortear os parâmetros do professor não ajuda nesta configuração,
e isso será relatado. Um resultado nulo também é informativo: indicaria que o
viés do TEBAKA não muda dentro da faixa sorteada.

## Uso do teste

O teste do AgML já foi usado no artigo da disciplina e no experimento de
ruído. Aqui ele compara duas formas de treinar fixadas antes de olhar; nada é
escolhido depois. O `final_test.py` vai com
`--saida saidas/estocastico --motivo "professor estocastico (preregistro_estocastico.md)"`.

## Comandos

```
python3 scripts/generate_pseudolabels.py --saida data/pseudo/agml_est --divisoes train val \
    --versoes 6 --sortear min_distance=12:27 --sortear th1,th2=-0.47:-0.37 --processos 8
C="--epocas 4 --paciencia 0 --peso-consistencia 0"
python3 scripts/run_seeds.py --nome est_fixo --sementes 0 1 2 -- $C --copas data/pseudo/agml
python3 scripts/run_seeds.py --nome est_estoc --sementes 0 1 2 -- $C --copas data/pseudo/agml \
    --copas-versoes data/pseudo/agml_est/v0 data/pseudo/agml_est/v1 data/pseudo/agml_est/v2 \
    data/pseudo/agml_est/v3 data/pseudo/agml_est/v4 data/pseudo/agml_est/v5
python3 scripts/final_test.py "Aluno fixo=runs/est_fixo_s*" "Aluno estocástico=runs/est_estoc_s*" \
    --comparar "Aluno estocástico" "Aluno fixo" --saida saidas/estocastico \
    --motivo "professor estocastico (preregistro_estocastico.md)"
```

## Desvios

(nenhum: o experimento rodou como registrado, em 30/12/2026)

## Resultado (30/12/2026)

`saidas/estocastico/teste_final.md`, teste do AgML (60 imagens), 3 sementes por
grupo, sem TTA:

| Método | P | R | F1 | F1 (IoU 0,25) | F1 (IoU 0,75) | Erro contagem | KL área |
|---|---|---|---|---|---|---|---|
| TEBAKA (fixo) | 0,53 | 0,50 | 0,516 | 0,724 | 0,082 | 3,6 | 0,44 |
| Aluno fixo | 0,44 | 0,55 | 0,485 ± 0,004 | 0,663 | 0,097 | 5,3 | 0,10 |
| Aluno estocástico | 0,41 | 0,53 | 0,460 ± 0,008 | 0,638 | 0,088 | 6,3 | 0,14 |

Aluno estocástico − aluno fixo: −0,025 [−0,036; −0,014], p < 0,001.

- **H5: rejeitada, no sentido oposto.** O aluno estocástico é pior que o fixo.
- **H6: rejeitada.** Erro de contagem (6,3 contra 5,3) e KL (0,14 contra 0,10)
  pioram.

**Leitura.** O professor fixo está no ponto calibrado na validação; sortear
parâmetros em volta dele dá, em média, professores piores, e o aluno aprende
essa média. A precisão cai (0,44 → 0,41): as versões com distância mínima
pequena partem copas, e o aluno passa a prever copas a mais. Com o professor
já calibrado, o erro que sobra no AgML não muda de sinal dentro da faixa
sorteada, e o sorteio só soma ruído. O resultado é relatado como está.
