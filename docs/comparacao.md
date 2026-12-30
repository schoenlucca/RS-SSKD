# Comparação com outros métodos

Registrado em 30/12/2026. Todos os métodos são medidos pelo mesmo
`final_test.py`, no mesmo teste (as 50 fotos do Felipe, voo de 28/08/2024),
com as mesmas métricas, e separados pelo que usam de rótulos do Cerrado.

| Bloco | Método | Entrada | Como entra |
|---|---|---|---|
| Sem rótulos do Cerrado | TEBAKA recalibrado | multiespectral | `--copas` |
| | Nosso aluno (Etapa 1 e 2) | multiespectral | `runs/...` |
| | SAM (Felipe) | RGB | COCO ou máscaras → `import_predictions.py` |
| | Detectree2 pré-treinado (Ball et al., 2023) | RGB | `predict_detectron2.py` → `import_predictions.py` |
| | Modelo de instância do OAM-TCD (Veitch-Michaelis et al., 2024) | RGB | o mesmo caminho, se o modelo for do Detectron2; senão, máscaras |
| | DeepForest (só caixas) | RGB | `run_deepforest.py` e `evaluate_boxes.py` |
| Com k fotos rotuladas | Mask R-CNN supervisionado, k = 5 a 35 | multiespectral | `runs/sup_k*` |
| | Aluno + ajuste, mesmas k fotos | multiespectral | `--iniciar-de` |
| Teto | Lucca contra Felipe (10 fotos) | — | `compare_annotators.py` |

## Regras para ser justo

- **Mesmas fotos:** os métodos RGB rodam nas fotos exportadas para rotular
  (`rotulagem/<voo>/imagens`), as mesmas em que os humanos desenharam. O
  `import_predictions.py` leva as copas para as bandas com o mesmo
  deslocamento e a mesma redução que os rótulos passaram.
- **Resolução:** Detectree2 e OAM-TCD viram fotos perto de 10 cm por pixel no
  treino. O fator de `--reamostrar` sai do GSD das fotos
  (`scripts/flight_gsd.py`), nunca do resultado.
- **Limiar de score:** 0,5 para todos, como no nosso aluno.
- **Bandas:** os métodos RGB não veem o infravermelho; a tabela do artigo diz
  isso. É uma vantagem do nosso método, e uma diferença de condição.
- **Uma vez só:** tudo roda no teste do Felipe numa única chamada do
  `final_test.py`, depois da calibração.

## Comandos (servidor)

Detectree2 (pesos do "model garden" do projeto Detectree2; Detectron2 instalado):

```
python3 scripts/flight_gsd.py /mnt/sdb-seagate/graduacao/datasets/projeto_cerrado/2024-08-28
python3 scripts/predict_detectron2.py --imagens rotulagem/2024-08-28/imagens \
    --pesos modelos/detectree2.pth --reamostrar <fator do GSD> \
    --saida previsoes_externas/detectree2_teste.json
python3 scripts/import_predictions.py --coco previsoes_externas/detectree2_teste.json \
    --pasta <conjunto do teste do Felipe> --nome "Detectree2" --saida previsoes/detectree2_teste
```

SAM do Felipe: grava um COCO (polígonos, com "score") ou uma máscara de
etiquetas por foto, com o nome da foto exportada, e passa pelo mesmo
`import_predictions.py`.

Teste final (todos juntos):

```
python3 scripts/final_test.py "Aluno=runs/<aluno final>_s*" "Supervisionado k=35=runs/sup_k35_r0" ... \
    --extra "SAM=previsoes/sam_teste" "Detectree2=previsoes/detectree2_teste" \
    --pasta <conjunto do teste do Felipe> --copas <copas do TEBAKA nele> \
    --comparar "Aluno" "SAM" --comparar "Aluno" "Detectree2" \
    --saida saidas/teste_felipe --motivo "teste final, uma vez"
```

## O que ainda falta

- Confirmar com o Felipe o que está nas pastas `dt2_output_*`.
- Baixar os pesos do Detectree2 e confirmar o formato do modelo de instância
  do OAM-TCD.
- O GSD das fotos (altura de voo no XMP das fotos originais do DJI).
