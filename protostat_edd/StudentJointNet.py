"""
ProtoStat-EDD — Student Model
===============================
A lightweight version of the teacher, trained via knowledge distillation.

Architecture:
  DriftTypeFNN  : 2-layer FNN for drift type classification (4 classes)
  DriftPointFNN : same skip-connection architecture as teacher DriftPointNet

Why smaller/faster:
  Teacher uses prototypical episodic learning (expensive at inference —
  needs Ns support streams per prediction). Student uses a direct FNN
  classifier — one forward pass per stream, no support set needed.

Training losses:
  Type task  : λ * CrossEntropy(pred, hard_label)
               + (1-λ) * KL(teacher_soft/τ, student_soft/τ)
               λ=0.25, τ=1 (from config distillation_type_alpha, distillation_T)

  Point task : (1/3) * (L_CW + L_CT + L_S)
               L_S  = SmoothL1(pred_S, true_label)       hard label loss
               L_CT = -log(|L_S - L_T| + 1)              copy output distillation
               L_CW = mean((W_S - W_T)^2)                copy weight distillation
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from config import args


class Sub_Joint_Prediction(nn.Module):
    """
    Student model: two direct FNN heads, no prototypical learning.
    Faster at inference because classification is a direct forward pass.
    """

    def __init__(self, use_gpu, Data_Vector_Length):
        super(Sub_Joint_Prediction, self).__init__()
        self.use_gpu            = use_gpu
        self.Data_Vector_Length = Data_Vector_Length

        # Type classifier: 2-layer FNN (paper: Linear(d,3d) → Linear(3d,4))
        hidden = Data_Vector_Length * 3   # 375 * 3 = 1125
        self.DriftTypeFNN = nn.Sequential(
            nn.Linear(Data_Vector_Length, hidden),
            nn.ReLU(),
            nn.Linear(hidden, args.Nc),   # Nc=4 classes
        )

        # Location predictor: same skip-connection design as teacher
        self.DriftPointFNN = DriftPointFNN(Data_Vector_Length)

    def forward(self, datax, datay, locy,
                teacher_type_logits=None,
                teacher_loc_pred=None,
                teacher_loc_weights=None):
        """
        datax               : FloatTensor (batch, 375)
        datay               : LongTensor  (batch,)
        locy                : FloatTensor (batch, 1)
        teacher_type_logits : FloatTensor (batch, 4)  — teacher raw type output
        teacher_loc_pred    : FloatTensor (batch, 1)  — teacher loc prediction
        teacher_loc_weights : list of FloatTensor     — teacher out layer weights

        Returns: total_loss, type_acc, loc_r2
        """
        # ── Type classification ───────────────────────────────────────────────
        type_logits = self.DriftTypeFNN(datax)   # (batch, 4)
        type_preds  = type_logits.argmax(dim=1)
        type_acc    = (type_preds == datay).float().mean()

        # Hard label loss
        hard_type_loss = F.cross_entropy(type_logits, datay)

        if teacher_type_logits is not None:
            # Soft distillation: KL(teacher_soft, student_soft)
            T   = args.distillation_T
            lam = args.distillation_type_alpha   # 0.25

            soft_T = F.softmax(teacher_type_logits / T, dim=1)
            soft_S = F.log_softmax(type_logits / T, dim=1)
            kl_loss = F.kl_div(soft_S, soft_T, reduction="batchmean") * (T * T)

            type_loss = lam * hard_type_loss + (1 - lam) * kl_loss
        else:
            type_loss = hard_type_loss

        # ── Location prediction ───────────────────────────────────────────────
        loc_pred = self.DriftPointFNN(datax)   # (batch, 1)

        # Mask normal streams (type=3) from location loss
        drift_mask    = (datay != 3).float().unsqueeze(1)
        n_drift       = drift_mask.sum().clamp(min=1)
        smooth_l1_all = F.smooth_l1_loss(loc_pred, locy, reduction="none", beta=1.0)
        L_S           = (drift_mask * smooth_l1_all).sum() / n_drift

        if teacher_loc_pred is not None and teacher_loc_weights is not None:
            # Copy output distillation: L_CT = -log(|L_S - L_T| + 1)
            smooth_l1_T = F.smooth_l1_loss(
                teacher_loc_pred.detach(), locy, reduction="none", beta=1.0
            )
            L_T  = (drift_mask * smooth_l1_T).sum() / n_drift
            L_CT = -torch.log(torch.abs(L_S - L_T) + 1.0)

            # Copy weight distillation: L_CW = mean((W_S - W_T)^2)
            student_w = list(self.DriftPointFNN.out.parameters())
            teacher_w = teacher_loc_weights
            L_CW = torch.mean(
                torch.stack([
                    torch.mean((ws - wt.detach()) ** 2)
                    for ws, wt in zip(student_w, teacher_w)
                ])
            )
            loc_loss = (L_CW + L_CT + L_S) / 3.0
        else:
            loc_loss = L_S

        # ── Combined loss ─────────────────────────────────────────────────────
        total_loss = type_loss + loc_loss
        loc_r2     = _cal_loc_r2(loc_pred, locy, drift_mask)

        return total_loss, type_acc, loc_r2


class DriftPointFNN(nn.Module):
    """
    Student location head.
    Same skip-connection design as teacher DriftPointNet but takes only
    raw datax (no embedding) — simpler, faster.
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
    """Masked R2 over drift streams only."""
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
