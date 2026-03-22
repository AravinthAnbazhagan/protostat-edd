"""
ProtoStat-EDD — Joint Prediction Model (Teacher)
=================================================
Adapted from Type-LDD's JointNetDrift.py.

What changed vs the base paper:
  - Data_Vector_Length : 50  → 360  (set via config, no code change)
  - centord_Vector_Length: 30 → 64  (set via config, no code change)
  - FAN hidden: 50*3=150 → 360*2=720  (rule already correct for 360>50)
  - DriftPointNet mlp1: Linear(80→800) → Linear(424→800)  (auto from args)

Everything else — prototypical_loss, AutomaticWeightedLoss,
euclidean_dist, cal_loc_acc — is identical to the base paper.

Architecture summary (with our dimensions):
  FAN encoder:
    Input  (batch, 360)
    attn:  Linear(360→720) → softmax
    W_s:   Linear(360→720) → relu
    cat:   (batch, 1440)
    out:   Linear(1440→64)
    Output (batch, 64)   ← embedding e_i

  DriftPointNet:
    embedding (batch, 64)  +  datax (batch, 360)
    Embedding: Linear(360→800)  → v_x
    mlp1:      Linear(424→800)  → j2_x   [424 = 360+64]
    mlp2:      Linear(800→800)  → r_x
    skip:      v_x + r_x        → z_x
    out:       Linear(800→1)    → predicted location ∈ [0,1]

  AutomaticWeightedLoss:
    L = type_loss/(2σ1²) + loc_loss/(2σ2²) + log(σ1·σ2)
    σ1, σ2 are learnable — self-regulate the balance between tasks
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from config import args


class Joint_Prediction(nn.Module):
    """
    Joint model combining:
      1. PrototypicalNet  — drift type classification via metric learning
      2. DriftPointNet    — drift point regression
    Both tasks share the FAN encoder and are trained jointly with
    AutomaticWeightedLoss.
    """

    def __init__(self, use_gpu, Data_Vector_Length, ModelSelect):
        super(Joint_Prediction, self).__init__()
        self.use_gpu           = use_gpu
        self.Ns                = args.Ns
        self.Nc                = args.Nc
        self.Nq                = args.Nq
        self.Data_Vector_Length = Data_Vector_Length
        self.ModelSelect       = ModelSelect
        self.loc_loss_fun      = nn.MSELoss()

        self.PrototypicalNet   = PrototypicalNet(
            use_gpu            = self.use_gpu,
            Data_Vector_Length = self.Data_Vector_Length,
            ModelSelect        = self.ModelSelect
        )
        self.DriftPointNet     = DriftPointNet(
            use_gpu            = self.use_gpu,
            Data_Vector_Length = self.Data_Vector_Length
        )
        self.AutomaticWeightedLoss = AutomaticWeightedLoss(2)

    def forward(self, datax, datay, locy, phase=2):
        """
        datax : FloatTensor (batch, 360)  — flattened St vectors
        datay : LongTensor  (batch,)      — drift type labels 0-3
        locy  : FloatTensor (batch, 1)    — normalised location [0, 1]
        phase : int  1 = type-only   2 = location-only

        TWO-PHASE TRAINING — why:
          In the previous single-phase approach, the type task converged
          in ~14 episodes and then starved the location head of gradient
          for the remaining 586 episodes via AutomaticWeightedLoss.

          Phase 1 (episodes 1-50):
            - Train PrototypicalNet + FAN encoder ONLY
            - DriftPointNet weights are frozen (requires_grad=False)
            - Loss = class_loss only
            - Encoder builds solid type-discriminative representations

          Phase 2 (episodes 51-600):
            - Train DriftPointNet ONLY
            - PrototypicalNet weights are frozen (requires_grad=False)
            - Loss = loc_loss only (full gradient budget for location)
            - Location head has 550 uncontested training episodes
        """
        # Encode: (batch, 360) → (batch, 64)
        embedding = self.PrototypicalNet(datax)

        # Type classification — always computed for metrics
        class_loss, class_acc, centroid_matrix = self.prototypical_loss(
            embedding, datay, self.Ns
        )

        # Location prediction: (batch, 1) — unbounded output (no sigmoid)
        pre_loc_y = self.DriftPointNet(embedding, datax)

        # Mask: exclude normal streams (type=3) from location loss.
        drift_mask    = (datay != 3).float().unsqueeze(1)
        n_drift       = drift_mask.sum().clamp(min=1)

        # Smooth L1 loss (Huber loss, beta=1.0):
        #   |error| < 1  →  0.5 × error²   (quadratic, precise near zero)
        #   |error| >= 1 →  |error| - 0.5  (linear, won't explode for large errors)
        # This replaces MSE. MSE explodes when output is unbounded (no sigmoid).
        # Smooth L1 is stable AND gives stronger gradient signal than sigmoid+MSE.
        smooth_l1     = F.smooth_l1_loss(pre_loc_y, locy, reduction='none', beta=1.0)
        loc_loss      = (drift_mask * smooth_l1).sum() / n_drift
        loc_acc       = self.cal_loc_acc(pre_loc_y, locy, drift_mask)

        # Phase-controlled loss:
        #   Phase 1 → only class_loss flows back (location frozen)
        #   Phase 2 → only loc_loss flows back  (encoder frozen)
        if phase == 1:
            loss = class_loss
        else:
            loss = loc_loss

        return loss, class_acc, loc_acc, centroid_matrix

    def cal_loc_acc(self, pre_loc_y, locy, drift_mask=None):
        """
        Masked R² score — only computed over drift streams, not normal.
        R² = 1 - SS_res / SS_tot
        """
        if drift_mask is not None and drift_mask.sum() > 0:
            mask   = drift_mask.bool().squeeze(1)
            p      = pre_loc_y[mask]
            t      = locy[mask]
        else:
            p, t   = pre_loc_y, locy

        if len(p) == 0:
            return torch.tensor(0.0)
        u = torch.sum((t - p) ** 2)
        v = torch.sum((t - torch.mean(t)) ** 2)
        if v == 0:
            return torch.tensor(0.0)
        return 1 - u / v

    def prototypical_loss(self, input, target, n_support):
        """
        Prototypical network loss.

        For each class, average the embeddings of n_support samples
        to form a prototype. Then classify query samples by their
        distance to each prototype using softmax(-distances).

        Returns: loss, accuracy, prototype matrix
        """
        target_cpu = target.to('cpu')
        input_cpu  = input.to('cpu')

        def supp_idxs(c):
            return target_cpu.eq(c).nonzero()[:n_support].squeeze(1)

        classes   = torch.unique(target_cpu)
        n_classes = len(classes)
        n_query   = target_cpu.eq(classes[0].item()).sum().item() - n_support

        support_idxs = list(map(supp_idxs, classes))
        prototypes   = torch.stack(
            [input_cpu[idx_list].mean(0) for idx_list in support_idxs]
        )

        query_idxs = torch.stack(
            list(map(lambda c: target_cpu.eq(c).nonzero()[n_support:], classes))
        ).view(-1)

        query_samples = input.to('cpu')[query_idxs]
        dists         = euclidean_dist(query_samples, prototypes)

        log_p_y = F.log_softmax(-dists, dim=1).view(n_classes, n_query, -1)

        target_inds = torch.arange(0, n_classes).view(n_classes, 1, 1)
        target_inds = target_inds.expand(n_classes, n_query, 1).long()

        loss_val    = -log_p_y.gather(2, target_inds).squeeze().view(-1).mean()
        _, y_hat    = log_p_y.max(2)
        acc_val     = y_hat.eq(target_inds.squeeze()).float().mean()

        return loss_val, acc_val, prototypes


# ─────────────────────────────────────────────────────────────────────────────
# Encoder wrapper
# ─────────────────────────────────────────────────────────────────────────────

class PrototypicalNet(nn.Module):
    """Wraps the chosen encoder architecture."""

    def __init__(self, use_gpu=True, Data_Vector_Length=360, ModelSelect='FAN'):
        super(PrototypicalNet, self).__init__()
        self.gpu = use_gpu

        if   ModelSelect == 'FNN': self.f = FNN(Data_Vector_Length)
        elif ModelSelect == 'FAN': self.f = FAN(Data_Vector_Length)
        elif ModelSelect == 'FCN': self.f = FCN(Data_Vector_Length)
        elif ModelSelect == 'RNN': self.f = LSTM(Data_Vector_Length)
        else:                      self.f = FQN(Data_Vector_Length)

        if self.gpu:
            self.f = self.f.cuda()

    def forward(self, datax):
        return self.f(datax)


# ─────────────────────────────────────────────────────────────────────────────
# Encoder architectures
# ─────────────────────────────────────────────────────────────────────────────

class FAN(nn.Module):
    """
    Feed-Attention Network — default encoder, best performer in the paper.

    Computes soft attention weights over the input, multiplies element-wise
    with a linear projection, concatenates, and projects to embedding dim.

    With Data_Vector_Length=360:
      hidden = 360 * 2 = 720   (since 360 > 50)
      attn:         Linear(360 → 720) → softmax
      W_s:          Linear(360 → 720) → relu
      attn_applied: attn_weights × q_s    (element-wise)
      combine:      cat([q_s, attn_applied]) → (1440,)
      output:       Linear(1440 → 64)
    """

    def __init__(self, Data_Vector_Length):
        super(FAN, self).__init__()
        if Data_Vector_Length > 50:
            self.hidden_size = Data_Vector_Length * 2   # 720
        else:
            self.hidden_size = Data_Vector_Length * 3

        self.attn        = nn.Linear(Data_Vector_Length, self.hidden_size)
        self.W_s         = nn.Linear(Data_Vector_Length, self.hidden_size)
        self.attn_combine = nn.Linear(
            self.hidden_size * 2, args.centord_Vector_Length
        )

    def forward(self, x):
        attn_weights  = F.softmax(self.attn(x), dim=-1)
        q_s           = F.relu(self.W_s(x))
        attn_applied  = torch.mul(attn_weights, q_s)
        combine       = torch.cat((q_s, attn_applied), dim=1)
        return self.attn_combine(combine)


class FNN(nn.Module):
    """Standard 4-layer feed-forward network."""

    def __init__(self, Data_Vector_Length):
        super(FNN, self).__init__()
        self.fc1 = nn.Linear(Data_Vector_Length, 250)
        self.fc2 = nn.Linear(250, 250)
        self.fc3 = nn.Linear(250, 250)
        self.fc4 = nn.Linear(250, args.centord_Vector_Length)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        return self.fc4(x)


class FQN(nn.Module):
    """Feed-Query Network with encoded mask."""

    def __init__(self, Data_Vector_Length):
        super(FQN, self).__init__()
        self.Enbedding = nn.Linear(Data_Vector_Length, Data_Vector_Length)
        self.W_s       = nn.Linear(Data_Vector_Length, Data_Vector_Length * 2)
        self.out       = nn.Linear(Data_Vector_Length * 2, args.centord_Vector_Length)

    def forward(self, x):
        enbed_x      = F.relu(self.Enbedding(x))
        q_s          = torch.tanh(self.W_s(enbed_x))
        encoded_mask = torch.ones_like(q_s) * -100
        return self.out(q_s + encoded_mask)


class LSTM(nn.Module):
    """Bidirectional LSTM encoder."""

    def __init__(self, Data_Vector_Length):
        super(LSTM, self).__init__()
        self.Data_Vector_Length = Data_Vector_Length
        self.rnn = nn.LSTM(
            input_size   = 1,
            hidden_size  = 32,
            num_layers   = 2,
            bidirectional = True,
            batch_first  = True,
        )
        self.out = nn.Linear(32 * 2, args.centord_Vector_Length)

    def forward(self, x):
        m_t = x.reshape(-1, self.Data_Vector_Length, 1)
        r_out, _ = self.rnn(m_t, None)
        return self.out(r_out[:, -1, :])


class FCN(nn.Module):
    """1D Convolutional network encoder."""

    def __init__(self, Data_Vector_Length):
        super(FCN, self).__init__()
        stride = 1
        conv_k = 5
        pool_k = 2
        self.conv1     = nn.Conv1d(1, 16, conv_k, stride)
        self.pool1     = nn.MaxPool1d(pool_k)
        self.conv2     = nn.Conv1d(16, 32, conv_k, stride)
        self.pool2     = nn.MaxPool1d(pool_k)
        self.conv3     = nn.Conv1d(32, 64, conv_k, stride)
        self.pool3     = nn.MaxPool1d(pool_k)
        self.dropout   = nn.Dropout()

        # Compute output length after conv/pool stack
        def _out(l, k, s, p):
            return int(((l - k) / s) + 1)
        def _pool(l, k):
            return int(l / k)

        l1 = _pool(_out(Data_Vector_Length, conv_k, stride, 0), pool_k)
        l2 = _pool(_out(l1, conv_k, stride, 0), pool_k)
        l3 = _pool(_out(l2, conv_k, stride, 0), pool_k)
        self.flat_size = 64 * l3
        self.linear    = nn.Linear(self.flat_size, args.centord_Vector_Length)

    def forward(self, x):
        x = F.relu(self.conv1(x.unsqueeze(1)))
        x = self.pool1(x)
        x = F.relu(self.conv2(x))
        x = self.pool2(x)
        x = F.relu(self.conv3(x))
        x = self.pool3(x)
        x = self.dropout(x.view(-1, self.flat_size))
        return self.linear(x)


# ─────────────────────────────────────────────────────────────────────────────
# Drift Point Locator
# ─────────────────────────────────────────────────────────────────────────────

class DriftPointNet(nn.Module):
    """
    Predicts the normalised window index where drift occurred.

    Architecture (skip-connection design):
      v_x  = ReLU(Embedding(datax))       — encode raw stream
      j_x  = cat([datax, embedding])      — fuse with type prototype
      j2_x = ReLU(mlp1(j_x))
      r_x  = ReLU(mlp2(j2_x))
      z_x  = v_x + r_x                   — skip connection
      out  = Linear(z_x)                  → scalar ∈ [0, 1]

    The skip connection re-injects the raw stream features at the
    final stage, which stabilises training when type and location
    losses are optimised jointly.

    With our dimensions:
      Embedding : Linear(360 → 800)
      mlp1      : Linear(360+64=424 → 800)
      mlp2      : Linear(800 → 800)
      out       : Linear(800 → 1)
    """

    def __init__(self, use_gpu=True, Data_Vector_Length=360):
        super(DriftPointNet, self).__init__()
        self.centord_Vector_Length = args.centord_Vector_Length  # 64

        self.Embedding = nn.Linear(Data_Vector_Length, 800)
        self.mlp1      = nn.Linear(
            Data_Vector_Length + self.centord_Vector_Length, 800
        )  # 360 + 64 = 424
        self.mlp2      = nn.Linear(800, 800)
        self.out       = nn.Linear(800, 1)

    def forward(self, centroid, datax):
        v_x   = F.relu(self.Embedding(datax))
        j_x   = torch.cat((datax, centroid), dim=1)
        j2_x  = F.relu(self.mlp1(j_x))
        r_x   = F.relu(self.mlp2(j2_x))
        z_x   = v_x + r_x
        # NO sigmoid activation.
        # Sigmoid was preventing learning because:
        #   1. Output saturated near 0.037 (linear bias ≈ -3.26 after frozen init)
        #   2. Gradient through sigmoid at 0.037 = 0.037×0.963 = 0.036 → 28× slower
        #   3. sigmoid(0)=0.5 = mean(labels) → near-zero gradient at natural init point
        # With no sigmoid, the output is unbounded. Explosion is prevented by
        # using Smooth L1 (Huber) loss in Joint_Prediction.forward instead of MSE.
        return self.out(z_x)


# ─────────────────────────────────────────────────────────────────────────────
# Multi-task loss weighting
# ─────────────────────────────────────────────────────────────────────────────

class AutomaticWeightedLoss(nn.Module):
    """
    Learnable uncertainty-based multi-task loss weighting.

    Formula: L = Σ_i [ loss_i / (2σ_i²) + log(1 + σ_i²) ]

    σ_i are learnable parameters. A task with higher uncertainty
    naturally gets a larger σ_i, which reduces its gradient
    contribution and prevents one task from dominating.

    Both σ parameters must be in the optimizer — they are registered
    as nn.Parameters via self.params.
    """

    def __init__(self, num=2):
        super(AutomaticWeightedLoss, self).__init__()
        self.params = nn.Parameter(torch.ones(num, requires_grad=True))

    def forward(self, *x):
        loss_sum = 0
        for i, loss in enumerate(x):
            loss_sum += (
                0.5 / (self.params[i] ** 2) * loss
                + torch.log(1 + self.params[i] ** 2)
            )
        return loss_sum


# ─────────────────────────────────────────────────────────────────────────────
# Utility
# ─────────────────────────────────────────────────────────────────────────────

def euclidean_dist(x, y):
    """
    Pairwise squared Euclidean distance between two sets of vectors.

    x : (N, D)
    y : (M, D)
    returns : (N, M)  — distance from each x_i to each y_j
    """
    n, m, d = x.size(0), y.size(0), x.size(1)
    x = x.unsqueeze(1).expand(n, m, d)
    y = y.unsqueeze(0).expand(n, m, d)
    return torch.pow(x - y, 2).sum(2)
    