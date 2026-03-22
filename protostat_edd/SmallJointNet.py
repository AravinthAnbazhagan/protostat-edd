"""
ProtoStat-EDD — Small Baseline Model
======================================
Identical architecture to the Student model but trained WITHOUT the teacher.
No knowledge distillation — only hard ground-truth labels.

Purpose:
  Ablation experiment. Proves distillation helps.
  If Student >> Small: distillation added genuine value.
  If Student ≈ Small:  distillation added nothing (architecture is the bottleneck).

Architecture: same DriftTypeFNN + DriftPointFNN as StudentJointNet.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from config import args
from StudentJointNet import DriftPointFNN, _cal_loc_r2


class Small_Prediction(nn.Module):
    """
    Small baseline: same architecture as student, no distillation.
    Trained only on hard ground-truth labels.
    """

    def __init__(self, use_gpu, Data_Vector_Length):
        super(Small_Prediction, self).__init__()
        self.use_gpu            = use_gpu
        self.Data_Vector_Length = Data_Vector_Length

        hidden = Data_Vector_Length * 3
        self.DriftTypeFNN  = nn.Sequential(
            nn.Linear(Data_Vector_Length, hidden),
            nn.ReLU(),
            nn.Linear(hidden, args.Nc),
        )
        self.DriftPointFNN = DriftPointFNN(Data_Vector_Length)

    def forward(self, datax, datay, locy):
        """
        No teacher inputs — hard labels only.
        """
        # Type
        type_logits = self.DriftTypeFNN(datax)
        type_preds  = type_logits.argmax(dim=1)
        type_acc    = (type_preds == datay).float().mean()
        type_loss   = F.cross_entropy(type_logits, datay)

        # Location (masked)
        loc_pred   = self.DriftPointFNN(datax)
        drift_mask = (datay != 3).float().unsqueeze(1)
        n_drift    = drift_mask.sum().clamp(min=1)
        smooth_l1  = F.smooth_l1_loss(loc_pred, locy, reduction="none", beta=1.0)
        loc_loss   = (drift_mask * smooth_l1).sum() / n_drift
        loc_r2     = _cal_loc_r2(loc_pred, locy, drift_mask)

        total_loss = type_loss + loc_loss
        return total_loss, type_acc, loc_r2
