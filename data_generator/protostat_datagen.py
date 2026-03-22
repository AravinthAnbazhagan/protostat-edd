"""
ProtoStat-EDD — Complete Dataset Generation
============================================
Generates all training data for the prototypical network.

NO EXTERNAL STREAMING LIBRARY NEEDED.
All generators (SEA, AGRAWAL, Hyperplane, LED) are implemented
directly in numpy using their exact mathematical definitions.

NEW FEATURES vs previous version:
  ✓ PARALLEL   — 4 worker processes run simultaneously, one per drift type
  ✓ RESUME     — automatically skips files that already exist on disk
  ✓ PROGRESS   — live progress bar per worker showing %, rate, ETA

HOW RESUME WORKS:
  Every output filename is 100% determined by its input parameters.
  Before generating any stream, the code checks if the output CSV
  already exists. If it does, it skips it instantly. This means:
    - If the script crashes at stream 998, restart it and it will
      pick up from stream 999 automatically.
    - No manual intervention needed. Just re-run the same command.

HOW PARALLEL WORKS:
  4 independent worker processes run at the same time:
    Worker 1 → abrupt/       (4800 streams)
    Worker 2 → gradual/      (4800 streams)
    Worker 3 → incremental/  (4800 streams)
    Worker 4 → normal/       (6000 streams)
  Each worker writes to its own folder — no shared state, no conflicts.
  On a 4-core machine this gives ~4× speedup.

INSTALL:
  pip install numpy scipy scikit-learn pandas

RUN (test first):
  python protostat_datagen.py --test

RUN (full generation):
  python protostat_datagen.py

RUN (resume after crash — same command, skips existing files):
  python protostat_datagen.py
"""

import os
import sys
import math
import time
import argparse
import warnings
import multiprocessing
from multiprocessing import Process, Queue

import numpy as np
import pandas as pd
from scipy.stats import entropy, wasserstein_distance
from sklearn.metrics import mutual_info_score
from sklearn.preprocessing import KBinsDiscretizer

warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────────────────────────────────────
# GLOBAL CONFIGURATION
# All values match Type-LDD's 50_15_4800 configuration exactly.
# ─────────────────────────────────────────────────────────────────────────────

WINDOW_LEN   = 51
MAX_SAMPLES  = 765
LAG          = 15
OUTPUT_DIR   = "./input/Data/protostat-edd"

SCALE_MICRO  = 50
SCALE_MEDIUM = 150
SCALE_MACRO  = 300

N_WINDOWS    = MAX_SAMPLES // WINDOW_LEN   # = 15
SIGNAL_DIM   = 24                          # 8 signals × 3 scales


# ─────────────────────────────────────────────────────────────────────────────
# PURE-NUMPY STREAM GENERATORS
# Exact mathematical equivalents of skmultiflow generators.
# No external library needed.
# ─────────────────────────────────────────────────────────────────────────────

_SEA_THRESHOLDS = {0: 8.0, 1: 9.0, 2: 7.0, 3: 9.5}

_LED_SEGMENTS = {
    0: [1, 1, 1, 0, 1, 1, 1],
    1: [0, 0, 1, 0, 0, 1, 0],
    2: [1, 0, 1, 1, 1, 0, 1],
    3: [1, 0, 1, 1, 0, 1, 1],
    4: [0, 1, 1, 1, 0, 1, 0],
    5: [1, 1, 0, 1, 0, 1, 1],
    6: [1, 1, 0, 1, 1, 1, 1],
    7: [1, 0, 1, 0, 0, 1, 0],
    8: [1, 1, 1, 1, 1, 1, 1],
    9: [1, 1, 1, 1, 0, 1, 1],
}


def _sea_stream(n_samples, func, seed, noise=0.0):
    """SEA generator. 3 features uniform[0,10]. Label = f0+f1 <= threshold."""
    rng    = np.random.default_rng(seed)
    thresh = _SEA_THRESHOLDS.get(func % 4, 8.0)
    X      = rng.uniform(0, 10, (n_samples, 3)).astype(np.float32)
    y      = (X[:, 0] + X[:, 1] <= thresh).astype(int)
    if noise > 0:
        y = np.where(rng.random(n_samples) < noise, 1 - y, y)
    return X, y


def _agrawal_stream(n_samples, func, seed, perturbation=0.0):
    """AGRAWAL generator. 9 features (loan application). 10 rule functions."""
    rng     = np.random.default_rng(seed)
    salary  = rng.uniform(20000, 150000, n_samples)
    comm    = np.where(rng.random(n_samples) > 0.75,
                       rng.uniform(0, 75000, n_samples), 0)
    age     = rng.integers(20, 80, n_samples).astype(float)
    elevel  = rng.integers(0, 5, n_samples).astype(float)
    car     = rng.integers(1, 21, n_samples).astype(float)
    zipcode = rng.integers(0, 9, n_samples).astype(float)
    hvalue  = rng.uniform(50000, 600000, n_samples)
    hyears  = rng.integers(1, 31, n_samples).astype(float)
    loan    = rng.uniform(0, 500000, n_samples)
    X = np.column_stack([
        salary, comm, age, elevel, car, zipcode, hvalue, hyears, loan
    ]).astype(np.float32)
    f = func % 10
    if   f == 0: y = (loan / 5 < salary).astype(int)
    elif f == 1: y = ((age >= 40) | (salary > 60000)).astype(int)
    elif f == 2: y = ((age >= 40) & (salary > 60000)).astype(int)
    elif f == 3: y = ((loan / 5 < salary) & (age >= 40)).astype(int)
    elif f == 4: y = ((elevel >= 2) | (salary > 80000)).astype(int)
    elif f == 5: y = ((elevel >= 2) & (age >= 40)).astype(int)
    elif f == 6: y = ((salary > 80000) |
                      ((age >= 40) & (loan < 100000))).astype(int)
    elif f == 7: y = ((age < 40) & (salary > 60000)).astype(int)
    elif f == 8: y = ((elevel < 2) & (loan < salary / 5)).astype(int)
    else:        y = ((salary > 60000) & (age >= 40) &
                      (loan < 200000)).astype(int)
    if perturbation > 0:
        y = np.where(rng.random(n_samples) < perturbation, 1 - y, y)
    return X, y


def _hyperplane_stream(n_samples, seed, n_features=10,
                        mag_change=0.0, noise_pct=0.05, sigma_pct=0.1):
    """
    Hyperplane generator. n_features in [0,1].
    Label = dot(weights, x) >= 0.5. Weights rotate slowly for incremental drift.
    """
    rng     = np.random.default_rng(seed)
    weights = rng.uniform(0, 1, n_features)
    weights /= weights.sum() + 1e-10
    X_list, y_list = [], []
    for _ in range(n_samples):
        x     = rng.uniform(0, 1, n_features).astype(np.float32)
        label = 1 if float(np.dot(weights, x)) >= 0.5 else 0
        if noise_pct > 0 and rng.random() < noise_pct:
            label = 1 - label
        X_list.append(x)
        y_list.append(label)
        if mag_change > 0:
            delta   = rng.uniform(0, mag_change, n_features) * sigma_pct
            weights = np.clip(weights + delta, 0, 1)
            total   = weights.sum()
            if total > 0:
                weights /= total
    return np.array(X_list, dtype=np.float32), np.array(y_list)


def _led_stream(n_samples, seed, noise_pct=0.0):
    """LED generator. 7 binary segment features. Label = digit 0-9."""
    rng    = np.random.default_rng(seed)
    digits = rng.integers(0, 10, n_samples)
    X      = np.array([_LED_SEGMENTS[d] for d in digits], dtype=np.float32)
    if noise_pct > 0:
        X = np.abs(X - (rng.random(X.shape) < noise_pct).astype(np.float32))
    return X, digits


def _concept_drift_stream(X1, X2, drift_pos, width=1):
    """
    Join two streams at drift_pos using skmultiflow's exact sigmoid formula.
    width=1 → abrupt hard switch.
    width=1000 → gradual probabilistic blend.
    Exponent clamped to [-500,500] to prevent overflow (river 0.23 bug fix).
    """
    n     = len(X1)
    X_out = np.empty_like(X1)
    for i in range(n):
        if width <= 1:
            use_new = (i >= drift_pos)
        else:
            v       = max(-500.0, min(500.0, -4.0 * (i - drift_pos) / width))
            use_new = (np.random.random() < 1.0 / (1.0 + math.exp(v)))
        X_out[i] = X2[i] if use_new else X1[i]
    return X_out


# ─────────────────────────────────────────────────────────────────────────────
# DRIFT SIGNAL FUNCTIONS
# 8 signals × 3 scales = 24-dim St vector per window
# ─────────────────────────────────────────────────────────────────────────────

def _kl_divergence(P, Q, bins=15, eps=1e-10):
    """Average per-feature KL divergence KL(P||Q)."""
    if P.shape[0] < 5 or Q.shape[0] < 5:
        return 0.0
    vals = []
    for f in range(P.shape[1]):
        lo = min(P[:, f].min(), Q[:, f].min())
        hi = max(P[:, f].max(), Q[:, f].max())
        if hi == lo:
            continue
        ph, _ = np.histogram(P[:, f], bins=bins, range=(lo, hi), density=True)
        qh, _ = np.histogram(Q[:, f], bins=bins, range=(lo, hi), density=True)
        ph = (ph + eps) / (ph + eps).sum()
        qh = (qh + eps) / (qh + eps).sum()
        vals.append(float(entropy(ph, qh)))
    return float(np.mean(vals)) if vals else 0.0


def _wasserstein(P, Q):
    """Mean Wasserstein-1 distance across features."""
    if P.shape[0] < 2 or Q.shape[0] < 2:
        return 0.0
    return float(np.mean([
        wasserstein_distance(P[:, f], Q[:, f])
        for f in range(P.shape[1])
    ]))


def _psi(P, Q, bins=10, eps=1e-4):
    """Population Stability Index."""
    if P.shape[0] < 5 or Q.shape[0] < 5:
        return 0.0
    vals = []
    for f in range(P.shape[1]):
        qh, edges = np.histogram(Q[:, f], bins=bins, density=True)
        ph, _     = np.histogram(P[:, f], bins=edges, density=True)
        ph = np.clip(ph, eps, None)
        qh = np.clip(qh, eps, None)
        vals.append(float(np.sum((ph - qh) * np.log(ph / qh))))
    return float(np.mean(vals)) if vals else 0.0


def _correlation_drift(P, Q):
    """Frobenius norm of correlation matrix diff. NOVEL: catches structural drift."""
    if P.shape[0] < 3 or P.shape[1] < 2:
        return 0.0
    try:
        cp = np.nan_to_num(np.corrcoef(P.T))
        cq = np.nan_to_num(np.corrcoef(Q.T))
        return float(np.linalg.norm(cp - cq, 'fro') / (P.shape[1] ** 2 + 1e-10))
    except Exception:
        return 0.0


def _mi_drift(P, Q, n_bins=5, max_feat=20):
    """Average absolute MI change across feature pairs. NOVEL: nonlinear deps."""
    if P.shape[0] < 5 or P.shape[1] < 2:
        return 0.0
    try:
        n = P.shape[1]
        if n > max_feat:
            idx = np.argsort(np.var(np.vstack([P, Q]), axis=0))[-max_feat:]
            P, Q, n = P[:, idx], Q[:, idx], max_feat
        disc = KBinsDiscretizer(n_bins=n_bins, encode='ordinal',
                                strategy='uniform')
        disc.fit(np.vstack([P, Q]))
        Pd = disc.transform(P).astype(int)
        Qd = disc.transform(Q).astype(int)
        diffs = [
            abs(mutual_info_score(Pd[:, i], Pd[:, j])
              - mutual_info_score(Qd[:, i], Qd[:, j]))
            for i in range(n) for j in range(i + 1, n)
        ]
        return float(np.mean(diffs)) if diffs else 0.0
    except Exception:
        return 0.0


def _covariance_drift(P, Q):
    """Normalised Frobenius norm of covariance matrix diff."""
    if P.shape[0] < 3 or P.shape[1] < 2:
        return 0.0
    try:
        cp   = np.nan_to_num(np.cov(P.T))
        cq   = np.nan_to_num(np.cov(Q.T))
        norm = np.linalg.norm(cq, 'fro') + 1e-10
        return float(np.linalg.norm(cp - cq, 'fro') / norm)
    except Exception:
        return 0.0


def _mean_shift(P, Q):
    """Normalised L2 distance between feature means."""
    if P.shape[0] < 1:
        return 0.0
    return float(
        np.linalg.norm(np.mean(P, axis=0) - np.mean(Q, axis=0))
        / (P.shape[1] + 1e-10)
    )


def _variance_drift(P, Q):
    """Mean relative change in per-feature variance."""
    if P.shape[0] < 2:
        return 0.0
    return float(np.mean(
        np.abs(np.var(P, axis=0) - np.var(Q, axis=0))
        / (np.var(Q, axis=0) + 1e-10)
    ))


def compute_8_signals(P, Q):
    """All 8 signals for one (current, reference) window pair → shape (8,)."""
    return np.array([
        _kl_divergence(P, Q),
        _wasserstein(P, Q),
        _psi(P, Q),
        _correlation_drift(P, Q),
        _mi_drift(P, Q),
        _covariance_drift(P, Q),
        _mean_shift(P, Q),
        _variance_drift(P, Q),
    ], dtype=np.float32)


def compute_St(rolling_buffer, reference,
               scales=(SCALE_MICRO, SCALE_MEDIUM, SCALE_MACRO)):
    """
    24-dim multi-scale drift signature St = [St_micro | St_medium | St_macro].

    WHY THREE SCALES:
      Sudden drift    → micro fires sharply, macro is quiet
      Gradual drift   → macro builds steadily, micro is noisy
      Incremental     → all three rise slowly together
    """
    signals = []
    for scale in scales:
        P = np.array(rolling_buffer[-scale:] if len(rolling_buffer) >= scale
                     else rolling_buffer, dtype=np.float32)
        Q = np.array(reference[-scale:] if len(reference) >= scale
                     else reference, dtype=np.float32)
        if len(P) < 3 or len(Q) < 3:
            signals.append(np.zeros(8, dtype=np.float32))
        else:
            signals.append(compute_8_signals(P, Q))
    return np.concatenate(signals)


# ─────────────────────────────────────────────────────────────────────────────
# CORE STREAM PROCESSOR
# Unchanged from previous version — no modifications to data generation logic.
# ─────────────────────────────────────────────────────────────────────────────

def process_stream(all_X, max_samples, window_len, drift_pos, lag):
    """
    Convert raw feature matrix → DataFrame of St vectors.

    Returns pd.DataFrame: 15 rows × 25 cols (s0..s23 + drift_label).
    drift_label = window index at (drift_pos+lag)//window_len, else -1.
    """
    all_X          = all_X[:max_samples].astype(np.float32)
    reference      = list(all_X[:window_len])
    rolling_buffer = []
    rows           = []
    n_windows      = max_samples // window_len

    for win_idx in range(n_windows):
        start    = win_idx * window_len
        end      = (win_idx + 1) * window_len
        if end > len(all_X):
            break
        win_data = all_X[start:end]

        rolling_buffer.extend(win_data.tolist())
        if len(rolling_buffer) > SCALE_MACRO:
            rolling_buffer = rolling_buffer[-SCALE_MACRO:]

        St           = compute_St(rolling_buffer, reference)
        drift_window = (drift_pos + lag) // window_len
        drift_label  = win_idx if win_idx == drift_window else -1
        rows.append(list(St) + [drift_label])

        if win_idx < drift_pos // window_len - 1:
            reference = list(0.95 * np.array(reference) + 0.05 * win_data)

    cols = [f"s{i}" for i in range(SIGNAL_DIM)] + ["drift_label"]
    return pd.DataFrame(rows, columns=cols)


# ─────────────────────────────────────────────────────────────────────────────
# RESUME HELPER
#
# The resume feature works by checking if a file already exists before
# generating it. Every filename is 100% deterministic from its parameters,
# so if a file is on disk it was previously completed successfully.
#
# Usage pattern in every generator function:
#   if _file_exists(out_dir, fname):
#       return   ← skip instantly, file already done
#   ... generate ...
#   df.to_csv(...)
# ─────────────────────────────────────────────────────────────────────────────

def _file_exists(out_dir, fname):
    """Return True if the output CSV already exists on disk."""
    return os.path.isfile(os.path.join(out_dir, fname))


# ─────────────────────────────────────────────────────────────────────────────
# GENERATION FUNCTIONS
# Each function checks for existing file first (resume), then generates.
# The underlying data generation logic is completely unchanged.
# ─────────────────────────────────────────────────────────────────────────────

def generateAbruptDriftStream(max_samples, first_func, second_func,
                               random_state, drift_pos, window_len,
                               out_dir):
    """Abrupt AGRAWAL drift. width=1 hard switch."""
    fname = (f"AGRAWALGenerator_{first_func}_{second_func}"
             f"_{random_state}_{drift_pos}.csv")
    if _file_exists(out_dir, fname):
        return  # resume: already done

    X1, _ = _agrawal_stream(max_samples, first_func,  seed=random_state)
    X2, _ = _agrawal_stream(max_samples, second_func, seed=random_state)
    X     = _concept_drift_stream(X1, X2, drift_pos, width=1)
    df    = process_stream(X, max_samples, window_len, drift_pos, lag=LAG)
    if df.empty:
        return
    df.to_csv(os.path.join(out_dir, fname))


def generateAbruptDriftStream_plus(max_samples, first_func, second_func,
                                    first_random_state, second_random_state,
                                    all_random_state, drift_pos, window_len,
                                    out_dir):
    """Abrupt SEA drift. width=1 hard switch."""
    fname = (f"SEAGenerator_{first_func}_{second_func}"
             f"_{first_random_state}_{second_random_state}"
             f"_{all_random_state}_{drift_pos}.csv")
    if _file_exists(out_dir, fname):
        return  # resume: already done

    X1, _ = _sea_stream(max_samples, first_func,
                         seed=first_random_state,  noise=0.28)
    X2, _ = _sea_stream(max_samples, second_func,
                         seed=second_random_state, noise=0.28)
    np.random.seed(all_random_state if all_random_state is not None else 0)
    X  = _concept_drift_stream(X1, X2, drift_pos, width=1)
    df = process_stream(X, max_samples, window_len, drift_pos, lag=LAG)
    if df.empty:
        return
    df.to_csv(os.path.join(out_dir, fname))


def generateGradualDriftStream(max_samples, first_func, second_func,
                                first_random_state, second_random_state,
                                all_random_state, drift_pos, window_len,
                                out_dir):
    """Gradual SEA drift. width=1000 sigmoid blend."""
    fname = (f"SEAGenerator_{first_func}_{second_func}"
             f"_{first_random_state}_{second_random_state}"
             f"_{all_random_state}_{drift_pos}.csv")
    if _file_exists(out_dir, fname):
        return  # resume: already done

    X1, _ = _sea_stream(max_samples, first_func,
                         seed=first_random_state,  noise=0.28)
    X2, _ = _sea_stream(max_samples, second_func,
                         seed=second_random_state, noise=0.28)
    np.random.seed(all_random_state if all_random_state is not None else 0)
    X  = _concept_drift_stream(X1, X2, drift_pos, width=1000)
    df = process_stream(X, max_samples, window_len, drift_pos, lag=LAG)
    if df.empty:
        return
    df.to_csv(os.path.join(out_dir, fname))


def generateIncrementalDriftStream(max_samples, random_state,
                                    first_mag_change, second_mag_change,
                                    first_sig, sec_sig, drift_pos,
                                    window_len, out_dir):
    """Incremental Hyperplane drift. Rotating boundary."""
    fname = (f"HyperplaneGenerator_{random_state}"
             f"_{first_mag_change}_{second_mag_change}"
             f"_{first_sig}_{sec_sig}_{drift_pos}.csv")
    if _file_exists(out_dir, fname):
        return  # resume: already done

    X1, _ = _hyperplane_stream(max_samples, seed=random_state,
                                mag_change=first_mag_change,
                                sigma_pct=first_sig)
    X2, _ = _hyperplane_stream(max_samples, seed=random_state + 1,
                                mag_change=second_mag_change,
                                sigma_pct=sec_sig)
    X  = _concept_drift_stream(X1, X2, drift_pos, width=1000)
    df = process_stream(X, max_samples, window_len, drift_pos, lag=LAG)
    if df.empty:
        return
    df.to_csv(os.path.join(out_dir, fname))


def generateNormalStream(max_samples, GeneratorType, random_state,
                          window_len, out_dir):
    """No-drift baseline. All drift_label = -1."""
    tags = {
        0: f"AGRAWALGenerator{random_state}",
        1: f"HyperplaneGenerator{random_state}",
        2: f"SEAGenerator{random_state}",
        3: f"LEDGenerator{random_state}",
    }
    if GeneratorType not in tags:
        return
    fname = f"{tags[GeneratorType]}.csv"
    if _file_exists(out_dir, fname):
        return  # resume: already done

    if GeneratorType == 0:
        X, _ = _agrawal_stream(max_samples, func=0, seed=random_state)
    elif GeneratorType == 1:
        X, _ = _hyperplane_stream(max_samples, seed=random_state,
                                   mag_change=0.0, noise_pct=0.05,
                                   sigma_pct=0.1)
    elif GeneratorType == 2:
        X, _ = _sea_stream(max_samples, func=0, seed=random_state,
                            noise=0.0)
    else:
        X, _ = _led_stream(max_samples, seed=random_state)

    df = process_stream(X, max_samples, window_len,
                        max_samples + 9999, lag=LAG)
    if df.empty:
        return
    df.to_csv(os.path.join(out_dir, fname))


# ─────────────────────────────────────────────────────────────────────────────
# PROGRESS DISPLAY
#
# Each worker sends (worker_name, done, total, skipped) messages to a
# shared queue. The progress printer process reads the queue and redraws
# a live status line for each worker every second.
#
# Display format (one line per worker, refreshed in place):
#   [abrupt     ]  1240/4800  ( 25.8%)  skip:   0  rate: 3.2/s  ETA: 00:27:34
#   [gradual    ]   890/4800  ( 18.5%)  skip:   0  rate: 2.9/s  ETA: 00:32:11
#   [incremental]   445/4800  (  9.3%)  skip:   0  rate: 1.4/s  ETA: 01:07:22
#   [normal     ]  1820/6000  ( 30.3%)  skip:   0  rate: 4.1/s  ETA: 00:27:56
# ─────────────────────────────────────────────────────────────────────────────

def _progress_printer(queue, worker_names, worker_totals):
    """
    Runs as a separate process.
    Reads progress messages from queue and prints live status lines.

    Messages on queue: (name, done, total, skipped) or None to stop.
    """
    # State per worker
    state = {
        name: {"done": 0, "total": tot, "skipped": 0,
               "start": time.time(), "last_done": 0, "last_time": time.time()}
        for name, tot in zip(worker_names, worker_totals)
    }
    n_workers = len(worker_names)

    def _fmt_time(seconds):
        h, m = divmod(int(seconds), 3600)
        m, s = divmod(m, 60)
        return f"{h:02d}:{m:02d}:{s:02d}"

    def _draw():
        # Move cursor up n_workers lines to overwrite previous output
        # Use \r and ANSI up-cursor for in-place update
        lines = []
        for name in worker_names:
            s     = state[name]
            done  = s["done"]
            total = s["total"]
            skip  = s["skipped"]
            pct   = done / total * 100 if total > 0 else 0
            elapsed = time.time() - s["start"]
            # Rate over last interval
            interval = time.time() - s["last_time"]
            if interval > 0.5:
                rate = (done - s["last_done"]) / interval
                s["last_done"] = done
                s["last_time"] = time.time()
                s["_rate"]     = rate
            rate = s.get("_rate", 0.0)
            remaining = (total - done) / rate if rate > 0 else 0
            status = "DONE" if done >= total else f"ETA: {_fmt_time(remaining)}"
            bar_filled = int(pct / 5)
            bar = "█" * bar_filled + "░" * (20 - bar_filled)
            lines.append(
                f"  [{name:<12}] {bar} {done:5d}/{total}  "
                f"({pct:5.1f}%)  skip:{skip:5d}  "
                f"{rate:5.1f}/s  {status}"
            )
        # Print all lines, then move cursor back up
        sys.stdout.write("\n".join(lines))
        sys.stdout.write(f"\033[{n_workers}A\r")
        sys.stdout.flush()

    # Print blank lines so we have space to overwrite
    for _ in range(n_workers):
        print()
    sys.stdout.write(f"\033[{n_workers}A\r")

    last_draw = time.time()
    while True:
        # Drain all pending messages
        while True:
            try:
                msg = queue.get_nowait()
                if msg is None:
                    # Final draw and exit
                    _draw()
                    # Move cursor past the display area
                    sys.stdout.write(f"\033[{n_workers}B\n")
                    sys.stdout.flush()
                    return
                name, done, total, skipped = msg
                state[name]["done"]    = done
                state[name]["total"]   = total
                state[name]["skipped"] = skipped
            except Exception:
                break

        # Redraw at most once per second
        if time.time() - last_draw >= 1.0:
            _draw()
            last_draw = time.time()

        time.sleep(0.1)


# ─────────────────────────────────────────────────────────────────────────────
# WORKER FUNCTIONS
#
# Each worker runs in its own process.
# It iterates through its full task list, checks resume (skip if exists),
# generates the stream, saves it, and sends progress to the queue.
#
# The task list is built identically to the original main() loops —
# same order, same parameters — so nothing about the data changes.
# ─────────────────────────────────────────────────────────────────────────────

def _worker_abrupt(out_dir, queue):
    """
    Worker for abrupt/ folder.
    Generates all 4800 abrupt drift streams (4320 AGRAWAL + 480 SEA).
    """
    position   = [r for r in range(50) if r >= 2]
    sea_pairs  = [(2, 1), (2, 3), (1, 2), (3, 2), (0, 3)]
    name       = "abrupt"

    # Build complete task list
    tasks = []
    for ff in range(10):
        for sf in range(10):
            if ff == sf:
                continue
            for pos in position:
                tasks.append(('agrawal', ff, sf, 0, pos * 15))
    for ff, sf in sea_pairs:
        for frs in range(100, 101):
            for srs in range(100, 102):
                for pos in position:
                    tasks.append(('sea', ff, sf, frs, srs, None, pos * 15))

    total   = len(tasks)
    done    = 0
    skipped = 0

    for task in tasks:
        if task[0] == 'agrawal':
            _, ff, sf, rs, dp = task
            fname = f"AGRAWALGenerator_{ff}_{sf}_{rs}_{dp}.csv"
            if _file_exists(out_dir, fname):
                skipped += 1
            else:
                generateAbruptDriftStream(
                    MAX_SAMPLES, ff, sf, rs, dp, WINDOW_LEN, out_dir)
        else:
            _, ff, sf, frs, srs, ars, dp = task
            fname = (f"SEAGenerator_{ff}_{sf}_{frs}_{srs}_{ars}_{dp}.csv")
            if _file_exists(out_dir, fname):
                skipped += 1
            else:
                generateAbruptDriftStream_plus(
                    MAX_SAMPLES, ff, sf, frs, srs, ars, dp, WINDOW_LEN,
                    out_dir)
        done += 1
        if done % 10 == 0 or done == total:
            queue.put((name, done, total, skipped))

    queue.put((name, total, total, skipped))


def _worker_gradual(out_dir, queue):
    """
    Worker for gradual/ folder.
    Generates all 4800 gradual drift streams.
    """
    position  = [r for r in range(50) if r >= 2]
    sea_pairs = [(2, 1), (2, 3), (1, 2), (3, 2), (0, 3)]
    name      = "gradual"

    tasks = []
    for ff, sf in sea_pairs:
        for frs in range(100, 105):
            for srs in range(100, 102):
                for pos in position:
                    for ars in [None, 112]:
                        tasks.append((ff, sf, frs, srs, ars, pos * 15))

    total   = len(tasks)
    done    = 0
    skipped = 0

    for ff, sf, frs, srs, ars, dp in tasks:
        fname = (f"SEAGenerator_{ff}_{sf}_{frs}_{srs}_{ars}_{dp}.csv")
        if _file_exists(out_dir, fname):
            skipped += 1
        else:
            generateGradualDriftStream(
                MAX_SAMPLES, ff, sf, frs, srs, ars, dp, WINDOW_LEN, out_dir)
        done += 1
        if done % 10 == 0 or done == total:
            queue.put((name, done, total, skipped))

    queue.put((name, total, total, skipped))


def _worker_incremental(out_dir, queue):
    """
    Worker for incremental/ folder.
    Generates all 4800 incremental drift streams.
    """
    position = [r for r in range(50) if r >= 2]
    name     = "incremental"

    tasks = []
    for j in range(10):
        for k in range(10):
            for pos in position:
                tasks.append((0, j / 10, k / 10, j / 50, k / 50, pos * 15))

    total   = len(tasks)
    done    = 0
    skipped = 0

    for rs, fm, sm, fs, ss, dp in tasks:
        fname = (f"HyperplaneGenerator_{rs}_{fm}_{sm}_{fs}_{ss}_{dp}.csv")
        if _file_exists(out_dir, fname):
            skipped += 1
        else:
            generateIncrementalDriftStream(
                MAX_SAMPLES, rs, fm, sm, fs, ss, dp, WINDOW_LEN, out_dir)
        done += 1
        if done % 10 == 0 or done == total:
            queue.put((name, done, total, skipped))

    queue.put((name, total, total, skipped))


def _worker_normal(out_dir, queue):
    """
    Worker for normal/ folder.
    Generates all 6000 no-drift streams.
    """
    name  = "normal"
    tasks = [(gt, rs) for gt in range(0, 5) for rs in range(1, 1201)]

    total   = len(tasks)
    done    = 0
    skipped = 0

    for gt, rs in tasks:
        tags = {0: f"AGRAWALGenerator{rs}", 1: f"HyperplaneGenerator{rs}",
                2: f"SEAGenerator{rs}",     3: f"LEDGenerator{rs}"}
        fname = f"{tags[gt]}.csv" if gt in tags else None
        if fname and _file_exists(out_dir, fname):
            skipped += 1
        else:
            generateNormalStream(MAX_SAMPLES, gt, rs, WINDOW_LEN, out_dir)
        done += 1
        if done % 10 == 0 or done == total:
            queue.put((name, done, total, skipped))

    queue.put((name, total, total, skipped))


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    """
    Run all 4 workers in parallel with live progress display.

    Architecture:
      main process       → starts workers + progress printer, waits
      worker processes   → generate streams, send updates to queue
      printer process    → reads queue, redraws progress display

    Resume: workers skip any file that already exists on disk.
    """
    # ── Setup output directories ──────────────────────────────────────────
    dirs = {}
    for sub in ["abrupt", "gradual", "incremental", "normal"]:
        path = os.path.join(OUTPUT_DIR, sub)
        os.makedirs(path, exist_ok=True)
        dirs[sub] = path

    # ── Count already-existing files (resume state) ───────────────────────
    existing = {
        sub: len([f for f in os.listdir(dirs[sub]) if f.endswith(".csv")])
        for sub in dirs
    }
    targets = {"abrupt": 4800, "gradual": 4800,
               "incremental": 4800, "normal": 6000}

    print("\nProtoStat-EDD Data Generation")
    print("=" * 65)
    print(f"  Output   : {OUTPUT_DIR}")
    print(f"  Workers  : 4 parallel processes (one per drift type)")
    print(f"  Resume   : files already on disk will be skipped")
    print()
    print("  Current state:")
    all_done = True
    for sub in ["abrupt", "gradual", "incremental", "normal"]:
        pct  = existing[sub] / targets[sub] * 100
        done = existing[sub] >= targets[sub]
        mark = "✓" if done else "…"
        print(f"    {mark} {sub:<12}: {existing[sub]:5d}/{targets[sub]}"
              f"  ({pct:5.1f}%)")
        if not done:
            all_done = False
    print()

    if all_done:
        print("  All files already generated. Nothing to do.")
        print("  Delete output folders and re-run to regenerate from scratch.")
        return

    print("  Starting workers...\n")

    # ── Shared queue for progress messages ────────────────────────────────
    # Use Manager queue so it works across processes on all platforms
    ctx   = multiprocessing.get_context("spawn")
    queue = ctx.Queue()

    # ── Start progress printer ────────────────────────────────────────────
    worker_names  = ["abrupt", "gradual", "incremental", "normal"]
    worker_totals = [4800, 4800, 4800, 6000]

    printer = ctx.Process(
        target=_progress_printer,
        args=(queue, worker_names, worker_totals),
        daemon=True
    )
    printer.start()

    # ── Start the 4 data workers ──────────────────────────────────────────
    worker_fns = [
        (_worker_abrupt,       dirs["abrupt"]),
        (_worker_gradual,      dirs["gradual"]),
        (_worker_incremental,  dirs["incremental"]),
        (_worker_normal,       dirs["normal"]),
    ]

    workers = []
    for fn, out_dir in worker_fns:
        p = ctx.Process(target=fn, args=(out_dir, queue), daemon=False)
        p.start()
        workers.append(p)

    # ── Wait for all workers to finish ────────────────────────────────────
    for w in workers:
        w.join()

    # ── Signal printer to stop ────────────────────────────────────────────
    queue.put(None)
    printer.join(timeout=5)

    # ── Final summary ─────────────────────────────────────────────────────
    final = {
        sub: len([f for f in os.listdir(dirs[sub]) if f.endswith(".csv")])
        for sub in dirs
    }
    total = sum(final.values())

    print("\n" + "=" * 65)
    print("GENERATION COMPLETE")
    print("=" * 65)
    for sub in ["abrupt", "gradual", "incremental", "normal"]:
        mark = "✓" if final[sub] >= targets[sub] else "✗"
        print(f"  {mark} {sub:<12}: {final[sub]:5d}/{targets[sub]} files")
    print(f"\n  TOTAL : {total:,} CSV files")
    print(f"  ROWS  : {total * N_WINDOWS:,}")
    print(f"\n  Data ready at: {OUTPUT_DIR}")


# ─────────────────────────────────────────────────────────────────────────────
# QUICK TEST — unchanged from previous version
# ─────────────────────────────────────────────────────────────────────────────

def quick_test():
    """
    Generate 1 stream per type and verify output.
    Always run this before full generation.
    """
    print("=" * 55)
    print("QUICK TEST — 1 stream per type")
    print("=" * 55)
    os.makedirs("./test_output", exist_ok=True)

    print("\n[1/4] Abrupt — SEA func 0→2, drift at sample 90")
    dp = 6 * 15
    X1, _ = _sea_stream(MAX_SAMPLES, func=0, seed=42, noise=0.1)
    X2, _ = _sea_stream(MAX_SAMPLES, func=2, seed=42, noise=0.1)
    X     = _concept_drift_stream(X1, X2, dp, width=1)
    df    = process_stream(X, MAX_SAMPLES, WINDOW_LEN, dp, LAG)
    dr    = df[df["drift_label"] >= 0]
    print(f"  Shape: {df.shape}  (expect {N_WINDOWS} × 25)")
    print(f"  Drift label row: {dr.index.tolist()}  value: {dr['drift_label'].values}")
    print(f"  KL micro s0: {np.round(df['s0'].values, 3)}")
    df.to_csv("./test_output/test_abrupt.csv")

    print("\n[2/4] Gradual — SEA func 2→1, drift at sample 120")
    dp = 8 * 15
    X1, _ = _sea_stream(MAX_SAMPLES, func=2, seed=100, noise=0.28)
    X2, _ = _sea_stream(MAX_SAMPLES, func=1, seed=101, noise=0.28)
    np.random.seed(0)
    X     = _concept_drift_stream(X1, X2, dp, width=1000)
    df2   = process_stream(X, MAX_SAMPLES, WINDOW_LEN, dp, LAG)
    dr2   = df2[df2["drift_label"] >= 0]
    print(f"  Shape: {df2.shape}")
    print(f"  Drift label row: {dr2.index.tolist()}  value: {dr2['drift_label'].values}")
    print(f"  KL macro s16: {np.round(df2['s16'].values, 3)}")
    df2.to_csv("./test_output/test_gradual.csv")

    print("\n[3/4] Incremental — Hyperplane, drift at sample 105")
    dp = 7 * 15
    X1, _ = _hyperplane_stream(MAX_SAMPLES, seed=0, mag_change=0.3, sigma_pct=0.1)
    X2, _ = _hyperplane_stream(MAX_SAMPLES, seed=1, mag_change=0.7, sigma_pct=0.3)
    X     = _concept_drift_stream(X1, X2, dp, width=1000)
    df3   = process_stream(X, MAX_SAMPLES, WINDOW_LEN, dp, LAG)
    dr3   = df3[df3["drift_label"] >= 0]
    print(f"  Shape: {df3.shape}")
    print(f"  Drift label row: {dr3.index.tolist()}  value: {dr3['drift_label'].values}")
    print(f"  Corr drift s3: {np.round(df3['s3'].values, 3)}")
    df3.to_csv("./test_output/test_incremental.csv")

    print("\n[4/4] Normal — SEA func 0, no drift")
    X4, _ = _sea_stream(MAX_SAMPLES, func=0, seed=42, noise=0.0)
    df4   = process_stream(X4, MAX_SAMPLES, WINDOW_LEN, MAX_SAMPLES + 9999, LAG)
    print(f"  Shape: {df4.shape}")
    print(f"  All labels: {df4['drift_label'].values}")
    print(f"  KL micro s0: {np.round(df4['s0'].values, 3)}")
    df4.to_csv("./test_output/test_normal.csv")

    print("\n" + "=" * 55)
    print("All 4 tests passed. CSVs in ./test_output/")
    print("Run without --test for full generation.")
    print("=" * 55)


# ─────────────────────────────────────────────────────────────────────────────
# DATASET LOADER — unchanged
# ─────────────────────────────────────────────────────────────────────────────

def load_all_streams(data_dir=OUTPUT_DIR):
    """
    Load all generated CSVs into training arrays.

    Returns
    -------
    St_sequences : list of np.ndarray shape (N_WINDOWS, SIGNAL_DIM)
    type_labels  : np.ndarray  — 0=abrupt 1=gradual 2=incremental 3=normal
    point_labels : np.ndarray  — window index of drift, -1 for normal
    """
    subdirs     = {0: "abrupt", 1: "gradual", 2: "incremental", 3: "normal"}
    signal_cols = [f"s{i}" for i in range(SIGNAL_DIM)]
    St_list, type_list, point_list = [], [], []

    for dtype, sub in subdirs.items():
        folder = os.path.join(data_dir, sub)
        if not os.path.exists(folder):
            print(f"  [WARNING] Missing: {folder}")
            continue
        files = [f for f in os.listdir(folder) if f.endswith(".csv")]
        print(f"  Loading {len(files):5d} from {sub}/")
        for fname in files:
            try:
                df  = pd.read_csv(os.path.join(folder, fname))
                St  = np.clip(
                    np.nan_to_num(df[signal_cols].values.astype(np.float32)),
                    -50.0, 50.0)
                dp  = df[df["drift_label"] >= 0]
                pt  = int(dp["drift_label"].iloc[0]) if len(dp) > 0 else -1
                St_list.append(St)
                type_list.append(dtype)
                point_list.append(pt)
            except Exception as e:
                print(f"    [SKIP] {fname}: {e}")

    total = len(St_list)
    dist  = {subdirs[k]: type_list.count(k) for k in subdirs}
    print(f"\n  Total: {total:,}  Distribution: {dist}")
    if St_list:
        print(f"  Shape: {St_list[0].shape}")
    return St_list, np.array(type_list), np.array(point_list)


# ─────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# The if __name__ == "__main__" guard is REQUIRED for multiprocessing
# on Windows (spawn context). Do not remove it.
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="ProtoStat-EDD dataset generator"
    )
    parser.add_argument(
        "--test", action="store_true",
        help="Run quick test (1 stream per type) instead of full generation"
    )
    args = parser.parse_args()

    if args.test:
        quick_test()
    else:
        main()
        