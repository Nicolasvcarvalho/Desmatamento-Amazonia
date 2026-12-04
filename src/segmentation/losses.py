import torch
import torch.nn.functional as F

from src.config import CLASS_DEFORESTATION, IGNORE_INDEX


def prepare_targets(logits, mask):
    logits = logits.squeeze(1)
    valid = (mask != IGNORE_INDEX).float()
    target = (mask == CLASS_DEFORESTATION).float()
    return logits, target, valid


def masked_bce_with_logits(logits, mask):
    logits, target, valid = prepare_targets(logits, mask)
    per_pixel = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    return (per_pixel * valid).sum() / valid.sum().clamp_min(1.0)


def masked_dice_loss(logits, mask, eps=1.0):
    logits, target, valid = prepare_targets(logits, mask)
    prob = torch.sigmoid(logits) * valid
    target = target * valid
    inter = (prob * target).sum()
    denom = prob.sum() + target.sum()
    return 1.0 - (2.0 * inter + eps) / (denom + eps)


def masked_bce_dice_loss(logits, mask, bce_weight=0.5, dice_weight=0.5):
    bce = masked_bce_with_logits(logits, mask)
    dice = masked_dice_loss(logits, mask)
    return bce_weight * bce + dice_weight * dice