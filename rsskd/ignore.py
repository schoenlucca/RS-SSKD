"""Regiões ignoradas no treino do aluno (docs/preregistro_aluno_ruidoso.md).

O Detectree2 deixa de marcar cerca de 2/3 das copas do Cerrado (revocação
0,32 na calibração). No treino normal, tudo o que o professor não marca é
fundo: o aluno aprende que essas copas são fundo, um erro sistemático que ele
herda. Aqui, as detecções do professor com confiança baixa (score entre 0,1
e o limiar de 0,3) viram "não sei": nem copa nem fundo. Âncoras do RPN e
propostas do ROI que caem nelas e que não casam com nenhuma copa do professor
ficam fora da perda, como no `ignore` de outros detectores.

Uso: `enable_ignore(model)` uma vez depois de montar o aluno; cada alvo pode
levar `"ignore_boxes"` (K, 4). Sem essa chave, ou com K = 0, o treino é o de
sempre. Supõe que o GeneralizedRCNNTransform não redimensiona a imagem no
treino (min_size = max_size = tamanho da imagem, como em build_student):
as caixas ignoradas não são reescaladas.
"""

from __future__ import annotations

import types

import torch
from torchvision.ops import box_iou

IOU_IGNORE = 0.5       # uma âncora ou proposta de fundo com IoU >= 0,5 com uma região ignorada sai da perda


def _ignored(boxes: torch.Tensor, ignore: torch.Tensor | None) -> torch.Tensor:
    if ignore is None or ignore.numel() == 0 or boxes.numel() == 0:
        return torch.zeros(len(boxes), dtype=torch.bool, device=boxes.device)
    return box_iou(boxes, ignore.to(boxes.device, boxes.dtype)).max(dim=1).values >= IOU_IGNORE


def enable_ignore(model) -> None:
    """Liga as regiões ignoradas no RPN e no ROI do Mask R-CNN do torchvision."""
    rpn, heads = model.rpn, model.roi_heads
    if getattr(rpn, "_ignora", False):
        return
    rpn_assign = rpn.assign_targets_to_anchors
    roi_select = heads.select_training_samples

    def assign_targets_to_anchors(self, anchors, targets):
        labels, matched = rpn_assign(anchors, targets)
        out = []
        for lab, anc, t in zip(labels, anchors, targets):
            drop = _ignored(anc, t.get("ignore_boxes")) & (lab == 0)
            lab = lab.clone()
            lab[drop] = -1.0                     # -1: o amostrador do RPN descarta
            out.append(lab)
        return out, matched

    def select_training_samples(self, proposals, targets):
        props, matched, labels, regs = (list(x) for x in roi_select(proposals, targets))
        for i, t in enumerate(targets):
            drop = _ignored(props[i], t.get("ignore_boxes")) & (labels[i] == 0)
            if drop.any():
                keep = ~drop
                props[i], matched[i] = props[i][keep], matched[i][keep]
                labels[i], regs[i] = labels[i][keep], regs[i][keep]
        return props, matched, labels, regs

    rpn.assign_targets_to_anchors = types.MethodType(assign_targets_to_anchors, rpn)
    heads.select_training_samples = types.MethodType(select_training_samples, heads)
    rpn._ignora = True
