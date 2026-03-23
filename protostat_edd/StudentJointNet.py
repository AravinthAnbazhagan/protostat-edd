"""
ProtoStat-EDD — Student Model
===============================
Lightweight version of the teacher, trained via knowledge distillation.

Architecture:
  DriftTypeFNN  : 2-layer FNN (375 → 1125 → 4) — direct classification
  DriftPointFNN : skip-connection network for location regression

Distillation losses (FIXED):
  Type : λ * CrossEntropy(pred, hard_label)
         + (1-λ) * KL(softmax(teacher_logits/T), softmax(student_logits/T))
         λ = distillation_type_alpha = 0.25, T = distillation_T = 1

  Loc  : SmoothL1(pred, true_label)  — hard label only, no L_CW or L_CT

WHY L_CW AND L_CT WERE REMOVED:
  L_CW forced student output-layer weights toward teacher output-layer weights.
  Teacher DriftPointNet.out receives (v_x + r_x) where both paths use the
  centroid embedding as input. Student DriftPointFNN.out receives a completely
  different activation — no embedding, no centroid. Same weight shape, totally
  different meaning. Copying them destabilised training (LocR2 crashed to -26000
  repeatedly in the broken version).

  L_CT = -log(|L_S - L_T| + 1) is also removed — it added noise without benefit
  once L_CW is gone.

  The clean distillation signal comes from the type soft labels alone.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from config import args


class Sub_Joint_Prediction(nn.Module):
    """
    Student model. Two direct FNN heads — no prototypical learning at inference.
    At inference time: one forward pass, no support set needed.
    """

    def __init__(self, use_gpu, Data_Vector_Length):
        super(Sub_Joint_Prediction, self).__init__()
        self.use_gpu            = use_gpu
        self.Data_Vector_Length = Data_Vector_Length

        hidden = Data_Vector_Length * 3   # 375 * 3 = 1125
        self.DriftTypeFNN = nn.Sequential(
            nn.Linear(Data_Vector_Length, hidden),
            nn.ReLU(),
            nn.Linear(hidden, args.Nc),   # 4 classes
        )
        self.DriftPointFNN = DriftPointFNN(Data_Vector_Length)

    def forward(self, datax, datay, locy,
                teacher_type_logits=None):
        """
        datax               : FloatTensor (batch, 375)
        datay               : LongTensor  (batch,)
        locy                : FloatTensor (batch, 1)
        teacher_type_logits : FloatTensor (batch, 4) — teacher soft type logits
                              These are proper softmax-normalised logits covering
                              ALL 40 samples in the batch (not just query samples).

        Returns: total_loss, type_acc, loc_r2
        """
        # ── Type classification ───────────────────────────────────────────────
        type_logits = self.DriftTypeFNN(datax)          # (batch, 4)
        type_preds  = type_logits.argmax(dim=1)
        type_acc    = (type_preds == datay).float().mean()

        hard_type_loss = F.cross_entropy(type_logits, datay)

        if teacher_type_logits is not None:
            T   = args.distillation_T           # 1
            lam = args.distillation_type_alpha  # 0.25

            # Soft targets: teacher probability distribution over 4 classes.
            # These are already softmax probabilities (computed in train_student.py).
            # Student log-probabilities for KL divergence.
            soft_S = F.log_softmax(type_logits / T, dim=1)
            soft_T = teacher_type_logits          # already softmax probabilities

            # KL(P_teacher || P_student) — standard Hinton distillation
            kl_loss   = F.kl_div(soft_S, soft_T, reduction="batchmean") * (T * T)
            type_loss = lam * hard_type_loss + (1 - lam) * kl_loss
        else:
            type_loss = hard_type_loss

        # ── Location prediction ───────────────────────────────────────────────
        loc_pred   = self.DriftPointFNN(datax)          # (batch, 1)
        drift_mask = (datay != 3).float().unsqueeze(1)
        n_drift    = drift_mask.sum().clamp(min=1)

        # CLEAN: only hard SmoothL1 loss — no L_CW, no L_CT
        smooth_l1 = F.smooth_l1_loss(loc_pred, locy, reduction="none", beta=1.0)
        loc_loss  = (drift_mask * smooth_l1).sum() / n_drift
        loc_r2    = _cal_loc_r2(loc_pred, locy, drift_mask)

        total_loss = type_loss + loc_loss
        return total_loss, type_acc, loc_r2


class DriftPointFNN(nn.Module):
    """
    Student location head — skip-connection FNN, takes raw datax only.
    No embedding, no centroid input (unlike teacher DriftPointNet).
    This is why weight copying from teacher is meaningless and was removed.
    """

    def __init__(self, Data_Vector_Length):
        super(DriftPointFNN, self).__init__()
        self.Embedding = nn.Linear(Data_Vector_Length, 800)
        self.mlp1      = nn.Linear(Data_Vector_Length, 800)
        self.mlp2      = nn.Linear(800, 800)
        self.out       = nn.Linear(800, 1)

    def forward(self, x):
        v_x  = F.relu(self.Embedding(x))
        j2_x = F.relu(self.mlp1(x))
        r_x  = F.relu(self.mlp2(j2_x))
        z_x  = v_x + r_x
        return self.out(z_x)   # unbounded — Smooth L1 handles stability


def _cal_loc_r2(pred, locy, drift_mask):
    """Masked R² over drift streams only."""
    if drift_mask is not None and drift_mask.sum() > 0:
        mask = drift_mask.bool().squeeze(1)
        p, t = pred[mask], locy[mask]
    else:
        p, t = pred, locy
    if len(p) == 0:
        return torch.tensor(0.0)
    u = torch.sum((t - p) ** 2)
    v = torch.sum((t - torch.mean(t)) ** 2)
    if v == 0:
        return torch.tensor(0.0)
    return 1 - u / v
    