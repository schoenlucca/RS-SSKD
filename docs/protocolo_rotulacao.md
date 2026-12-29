# Protocolo de rotulação das copas (Cerrado)

Para Lucca e Felipe rotularem do mesmo jeito: os dois métodos (o aluno RS-SSKD
e o SAM) serão medidos contra esta referência. Os itens marcados **[a definir]**
ficam para a reunião.

## O material

- `rotulagem/<voo>/imagens/`: as **fotos inteiras** (1000×1000), coloridas
  (a foto RGB do disparo, opção `--rgb`). A foto RGB vem de outra câmera e fica
  deslocada de alguns pixels das bandas: o deslocamento é medido foto a foto na
  exportação e desfeito na importação. Sem `--rgb`, as imagens saem em **falsa
  cor** (NIR em vermelho, vermelho em verde, verde em azul; vegetação em
  vermelho ou rosa, solo em azul-claro, sombra em preto), já alinhadas.
- `rotulagem/<voo>/manifesto.json`: de onde veio cada imagem e o deslocamento
  da foto RGB. **Não apague nem edite**; ele é necessário para importar os
  rótulos.
- Quantidade: **50 fotos por voo**, escolhidas a intervalos iguais ao longo do
  voo (`--uniforme`), a pelo menos 5 disparos umas das outras (conferido: a
  essa distância as fotos não se sobrepõem). Lucca rotula o voo de 28/01/2025
  (chuvoso); Felipe, o de 28/08/2024 (seco).
- O voo de 28/01/2025 está no treino do aluno (`--permitir-treino`): as fotos
  rotuladas que forem para validação ou teste precisam sair do treino antes de
  avaliar, e o aluno é retreinado.
- Rotular **à mão**, sem a segmentação automática (SAM) da ferramenta: a
  referência não pode favorecer um dos métodos comparados.

## As regras

0. **Rotulagem completa (decidido em 26/12/2026):** marque **todas** as copas
   visíveis da foto, inclusive as encostadas umas nas outras e as duvidosas
   quanto à fronteira. Não deixe dossel arbóreo sem rótulo: na avaliação, toda
   copa prevista onde não há rótulo conta como erro do método. Uma foto
   rotulada só nas copas mais fáceis não serve como referência.
1. **Uma copa = um polígono**, com a classe `copa`. Não use pincel nem máscara:
   a importação só lê polígonos.
2. **O que é copa:** a copa de uma árvore ou arvoreta, vista de cima. Não entram
   capim, chão, sombra entre copas nem estrada. Arbustos: **[a definir]**
   (sugestão: entram se tiverem mais de ~15 pixels de diâmetro na imagem).
3. **Copas claras ou sem folha também são copas.** Copas rosa-claro,
   esbranquiçadas ou com galhos aparentes entram. O professor (TEBAKA) costuma
   perdê-las, e a referência precisa contá-las, senão o erro dele não aparece.
4. **Copas que se tocam:** separe pela linha de sombra ou pela mudança de textura
   ou de cor entre elas. Se não der para decidir, divida onde a fronteira
   parecer mais provável; se nem isso, desenhe uma copa só.
4b. **Sem polígono dentro de polígono:** cada pixel pertence a uma copa só. Se
   uma árvore aparece sob a copa de outra, marque só a de cima.
5. **Copas na borda do recorte:** rotule a parte visível, até a borda.
6. **Contorno:** acompanhe a borda da copa com folga de 1 ou 2 pixels. Não precisa
   seguir cada folha; o critério de acerto é IoU ≥ 0,5.
7. **Na dúvida se é árvore** (e não na dúvida de onde fica a fronteira): não
   rotule, e anote o nome da imagem numa lista de dúvidas.

## Papéis dos conjuntos (29/12/2026)

- **Lucca, voo de 28/01/2025:** conjunto de **calibração**. Já foi usado para
  diagnosticar e comparar versões, então é nele que se escolhem as
  configurações (escala de previsão, tamanho do recorte, consistência).
- **Felipe, voo de 28/08/2024:** conjunto de **teste final**, usado uma vez só,
  depois de tudo escolhido. Ninguém avalia nada nele antes disso.

## Concordância entre vocês

**10 fotos do conjunto do Lucca** (uma a cada 5, em ordem alfabética) são
rotuladas também pelo Felipe, sem ver os rótulos do Lucca: só os PNGs, sem os
`.json` do X-AnyLabeling. A concordância entre vocês é o teto realista do F1 e
vai para o artigo:

```
python3 scripts/compare_annotators.py rotulagem/lucca.json rotulagem/felipe.json --nomes Lucca Felipe
```

Anotem também o tempo gasto, para descrever o esforço no artigo.

## A ferramenta

**CVAT** (cvat.ai, gratuito):
1. Crie uma tarefa com as imagens de `rotulagem/imagens/` e um rótulo `copa`
   do tipo polígono.
2. Rotule com a ferramenta de polígono (tecla N).
3. Exporte em **COCO 1.0**, que gera um arquivo `instances_default.json`.
   Renomeie para `<seu nome>.json`.

**Roboflow:**
1. Crie um projeto do tipo *Instance Segmentation* e suba as imagens.
2. Rotule com polígonos (*Smart Polygon* ajuda, mas confira cada contorno).
3. Gere a versão **sem pré-processamento e sem aumentos** e exporte em
   **COCO Segmentation**.

A importação desfaz a renomeação e o redimensionamento que o Roboflow faz, mas
é melhor evitá-los.

## Depois de rotular

```
python3 scripts/import_labels.py --coco rotulagem/lucca.json --rotulador Lucca
```

Se cada um exportar o seu arquivo, junte os dois antes ou importe um só.
**[a definir]**: quem consolida o arquivo final.
