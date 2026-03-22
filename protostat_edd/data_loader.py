"""
ProtoStat-EDD — Data Loading and Preprocessing
================================================
Replaces Type-LDD's preprocessing.py + init_dataset() + init_dataloader().

What this file does vs what Type-LDD's preprocessing does:
─────────────────────────────────────────────────────────────
Type-LDD preprocessing.py:
  - Reads raw CSVs (accuracy, is_drift_point)
  - Computes gap = (acc[j+1] - acc[j]) / acc[j]      ← transform step
  - Transposes so each stream = 1 row of gap values
  - Stacks all streams into a single DataFrame
  - Assigns type label from folder, location from CSV

Our data_loader.py:
  - Reads CSVs (s0..s23 already computed, drift_label already stored)
  - No gap computation needed — St vectors are the ready features
  - Flattens (15, 24) → (360,) so FAN encoder receives flat input
  - Normalises location label to [0, 1] range
  - Applies StandardScaler (they don't need this; our 24 signals
    have very different natural scales so scaling is essential)
  - Performs 80/20 train/test split
  - Wraps in episodic PrototypicalBatchSampler (identical to theirs)
─────────────────────────────────────────────────────────────
"""

import os
import sys
import numpy as np
import pandas as pd
import joblib
import torch
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import StandardScaler

# Add data_generator to path so we can import load_all_streams
_THIS_DIR    = os.path.dirname(os.path.abspath(__file__))
_DATA_GEN    = os.path.join(_THIS_DIR, '..', 'data_generator')
if _DATA_GEN not in sys.path:
    sys.path.insert(0, _DATA_GEN)

from protostat_datagen import load_all_streams
from prototypical_batch_sampler import PrototypicalBatchSampler
from config import args

# ── Constants matching the generation script ──────────────────────────────────
N_WINDOWS    = 15    # windows per stream
SIGNAL_DIM   = 24   # 8 signals × 3 scales
POS_DIM      = 1    # positional encoding channel (window index / 14)
NEW_DIM      = SIGNAL_DIM + POS_DIM   # 25 per window
FLAT_DIM     = N_WINDOWS * NEW_DIM    # 375 — model input dimension


def _normalise_location(point_label):
    """
    Convert window index to a normalised float in [0, 1].

    Matches Type-LDD's assign_network_arameters() convention exactly:
      drift streams: window_index / (N_WINDOWS - 1)  → [0.07, 1.0]
      normal streams (point_label = -1): 0.0
      (normal streams are masked out of the location loss entirely
       in JointNetDrift.py — this value is never used in loss computation)
    """
    if point_label >= 0:
        return float(point_label) / float(N_WINDOWS - 1)
    else:
        return 0.0


def init_dataset(data_dir=None):
    """
    Load all generated CSVs, preprocess, and split into train/test.

    Steps (in order):
      1. Load raw St sequences via load_all_streams()
      2. Flatten each (15, 24) matrix → (360,) vector
      3. Normalise location labels → [0, 1]
      4. Shuffle deterministically
      5. 80 / 20 train / test split
      6. Fit StandardScaler on train only, apply to both
      7. Clip NaN / Inf (mirrors their init_dataset safety check)
      8. Save fitted scaler for later use in evaluation

    Returns
    -------
    train_x, train_y, train_locy, test_x, test_y, test_locy
    All as numpy float32 / int64 arrays.
    """
    if data_dir is None:
        data_dir = os.path.join(
            _THIS_DIR, '..', 'data_generator',
            'input', 'Data', args.DATA_FILE
        )

    print(f"\nLoading data from: {data_dir}")
    St_sequences, type_labels, point_labels = load_all_streams(data_dir)

    total_streams = len(St_sequences)
    print(f"Total streams loaded: {total_streams:,}")

    # ── Step 1: Add positional encoding then flatten ──────────────────────
    # WHY POSITIONAL ENCODING:
    #   Our data is (15 windows × 24 signals) flattened to a 375-dim vector.
    #   After StandardScaler, all 375 values are z-scores.
    #   Without positional encoding, the model has NO WAY to know that
    #   positions [0:24] are window 0 (early stream) and positions [336:359]
    #   are window 14 (late stream).
    #
    #   Drift LOCATION is fundamentally a temporal problem:
    #   "At which window did the distribution change?"
    #   Without knowing window index, the location head is guessing blindly.
    #
    # HOW IT WORKS:
    #   We add a 25th signal to each window whose value = window_index / 14.
    #   Window 0 gets 0.0, window 7 gets 0.5, window 14 gets 1.0.
    #   After flattening: shape = (15 × 25) = 375.
    #
    #   This encoding is added BEFORE StandardScaler so it gets normalised
    #   along with everything else — the positional values stay in [0,1]
    #   after scaling because they are consistent across all streams.
    #
    # RESULT: The model can now learn rules like:
    #   "If signals change sharply at positions where pos > 0.5, drift is late"

    pos_encoding = np.linspace(0.0, 1.0, N_WINDOWS)  # [0/14, 1/14, ..., 14/14]

    X_list = []
    for st in St_sequences:
        # st shape: (15, 24)
        # Add pos column: (15, 1) → concat → (15, 25)
        pos_col = pos_encoding.reshape(-1, 1)           # (15, 1)
        st_with_pos = np.concatenate([st, pos_col], axis=1)  # (15, 25)
        X_list.append(st_with_pos.flatten())            # (375,)

    X = np.array(X_list, dtype=np.float32)   # shape: (N, 375)

    # ── Step 2: Type labels (0=abrupt, 1=gradual, 2=incremental, 3=normal)
    y = type_labels.astype(np.int64)   # shape: (N,)

    # ── Step 3: Location labels normalised to [0, 1] ──────────────────────
    locy = np.array(
        [_normalise_location(p) for p in point_labels],
        dtype=np.float32
    )   # shape: (N,)

    # ── Step 4: Enforce per-class sample cap ──────────────────────────────
    # Type-LDD uses DATA_SAMPLE_NUM streams per class.
    # We respect the same limit to keep class balance.
    sample_num = args.DATA_SAMPLE_NUM
    mask = np.zeros(total_streams, dtype=bool)
    for cls in range(4):
        cls_idx = np.where(y == cls)[0]
        chosen  = cls_idx[:sample_num]
        mask[chosen] = True
    X, y, locy = X[mask], y[mask], locy[mask]
    print(f"After sample cap ({sample_num}/class): {len(X):,} streams")

    # ── Step 5: Shuffle ───────────────────────────────────────────────────
    # Identical to their np.random.shuffle on the full matrix.
    idx = np.random.permutation(len(X))
    X, y, locy = X[idx], y[idx], locy[idx]

    # ── Step 6: Train / test split at Train_Ratio ─────────────────────────
    split     = int(len(X) * args.Train_Ratio)
    train_x   = X[:split];    test_x   = X[split:]
    train_y   = y[:split];    test_y   = y[split:]
    train_locy= locy[:split]; test_locy= locy[split:]

    print(f"Train: {len(train_x):,}  |  Test: {len(test_x):,}")

    # ── Step 7: Validate class count ──────────────────────────────────────
    # Mirrors their n_classes check in init_dataset().
    all_y     = np.hstack([train_y, test_y])
    n_classes = len(np.unique(all_y))
    if n_classes < args.Nc:
        raise RuntimeError(
            f"Only {n_classes} classes found but Nc={args.Nc} required. "
            f"Reduce --Nc or check data generation."
        )

    # ── Step 8: StandardScaler — fit on train only ────────────────────────
    # Our 24 signals span very different scales (KL: 0-15, Corr: 0-0.05).
    # Without scaling, large-scale signals dominate the loss and the model
    # ignores the novel correlation / MI signals entirely.
    # The scaler is saved so evaluation on real datasets uses identical scaling.
    scaler   = StandardScaler()
    train_x  = scaler.fit_transform(train_x)
    test_x   = scaler.transform(test_x)

    checkpoint_dir = os.path.join(_THIS_DIR, 'checkpoints')
    os.makedirs(checkpoint_dir, exist_ok=True)
    scaler_path = os.path.join(checkpoint_dir, 'st_scaler.pkl')
    joblib.dump(scaler, scaler_path)
    print(f"Scaler saved: {scaler_path}")

    # ── Step 9: NaN / Inf cleanup ─────────────────────────────────────────
    # Mirrors their init_dataset() safety check.
    for arr in [train_x, test_x]:
        arr[np.isnan(arr)] = 0.0
        arr[np.isinf(arr)] = 0.0

    train_x = train_x.astype(np.float32)
    test_x  = test_x.astype(np.float32)

    return train_x, train_y, train_locy, test_x, test_y, test_locy


def init_sampler(labels):
    """
    Build a PrototypicalBatchSampler for episodic training.
    Identical to their init_sampler() — no changes.

    Each batch = Nc classes × (Ns support + Nq query) samples.
    With defaults: 4 × (5+5) = 40 samples per batch.
    """
    return PrototypicalBatchSampler(
        labels      = labels,
        classes_per_it = args.Nc,
        num_samples    = args.Ns + args.Nq,
        iterations     = args.iterations
    )


def init_dataloader(data_dir=None):
    """
    Full pipeline: load → preprocess → wrap in DataLoaders.

    Returns
    -------
    train_dataloader, test_dataloader
    Each yields batches of (datax, datay, locy) tensors.

    Tensor shapes per batch (with defaults Nc=4, Ns=5, Nq=5):
      datax : FloatTensor  (40, 360)
      datay : LongTensor   (40,)
      locy  : FloatTensor  (40, 1)
    """
    train_x, train_y, train_locy, \
    test_x,  test_y,  test_locy  = init_dataset(data_dir)

    # Build episodic samplers
    train_sampler = init_sampler(train_y)
    test_sampler  = init_sampler(test_y)

    # TensorDatasets — identical structure to their init_dataloader()
    Train_DS = TensorDataset(
        torch.FloatTensor(train_x),
        torch.LongTensor(train_y),
        torch.unsqueeze(torch.FloatTensor(train_locy), 1)
    )
    Test_DS = TensorDataset(
        torch.FloatTensor(test_x),
        torch.LongTensor(test_y),
        torch.unsqueeze(torch.FloatTensor(test_locy), 1)
    )

    train_dataloader = DataLoader(Train_DS, batch_sampler=train_sampler)
    test_dataloader  = DataLoader(Test_DS,  batch_sampler=test_sampler)

    print(f"\nDataLoaders ready.")
    print(f"  Train batches per episode : {len(train_dataloader)}")
    print(f"  Test  batches per episode : {len(test_dataloader)}")
    print(f"  Batch size                : {args.Nc * (args.Ns + args.Nq)} "
          f"(Nc={args.Nc} × Ns+Nq={args.Ns+args.Nq})")

    return train_dataloader, test_dataloader
    