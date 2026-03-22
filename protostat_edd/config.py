"""
ProtoStat-EDD — Configuration
==============================
All hyperparameters in one place.

Changes from Type-LDD config.py:
  Data-Vector-Length : 50  → 360   (15 windows × 24 signals, flattened)
  centord-Vector-Length: 30 → 64   (larger embedding for richer input)
  DATA-FILE          : drift-50-15-4800 → protostat-edd
  DATA-SAMPLE-NUM    : 4800 (unchanged)

Everything else — Nc, Ns, Nq, iterations, num-episode, lr,
lr-scheduler, distillation params — carried over exactly.
"""

import argparse

args = argparse.ArgumentParser()

# ── Hardware ──────────────────────────────────────────────────────────────────
args.add_argument("--gpu", type=int, default=0,
                  help="GPU index to use (0 = first GPU)")

# ── Data ──────────────────────────────────────────────────────────────────────
args.add_argument('--DATA-FILE', type=str, default='protostat-edd',
                  help='Subfolder name under ./input/Data/')

args.add_argument('--Data-Vector-Length', type=int, default=375,
                  help='Flattened input dimension: 15 windows x 25 signals = 375 (24 St + 1 positional)')

args.add_argument('--centord-Vector-Length', type=int, default=64,
                  help='Embedding dimension output by the FAN encoder')

args.add_argument('--DATA-SAMPLE-NUM', type=int, default=4800,
                  help='Max streams per drift class to load')

args.add_argument('--Train-Ratio', type=float, default=0.8,
                  help='Fraction of data used for training (rest = test)')

# ── Encoder selector strings ──────────────────────────────────────────────────
args.add_argument('--FAN', type=str, default="FAN")
args.add_argument('--FNN', type=str, default="FNN")
args.add_argument('--FCN', type=str, default="FCN")
args.add_argument('--RNN', type=str, default="RNN")
args.add_argument('--FQN', type=str, default="FQN")

# ── Episodic training (prototypical setup) ────────────────────────────────────
args.add_argument('--Nc', type=int, default=4,
                  help='Classes per episode (= 4 drift types)')

args.add_argument('--Ns', type=int, default=5,
                  help='Support samples per class per episode')

args.add_argument('--Nq', type=int, default=5,
                  help='Query samples per class per episode')

args.add_argument('--iterations', type=int, default=200,
                  help='Episodes per epoch (batches per outer loop iteration)')

# ── Teacher training ──────────────────────────────────────────────────────────
args.add_argument('--num-episode', type=int, default=600,
                  help='Number of outer training epochs for the teacher')

args.add_argument('--lr', type=float, default=0.01,
                  help='Learning rate for teacher and small model')

args.add_argument('--lr-scheduler-step', type=int, default=30,
                  help='StepLR: decay LR every this many epochs')

args.add_argument('--lr-scheduler-gamma', type=float, default=0.9,
                  help='StepLR: multiply LR by this factor at each step')

# ── Student / distillation ────────────────────────────────────────────────────
args.add_argument('--student-num-episode', type=int, default=300,
                  help='Training epochs for the student model')

args.add_argument('--student-lr', type=float, default=0.02,
                  help='Learning rate for the student model')

args.add_argument('--distillation-T', type=int, default=1,
                  help='Temperature for soft label distillation')

args.add_argument('--distillation-type-alpha', type=float, default=0.25,
                  help='Weight of soft labels vs hard labels in type loss')

args.add_argument('--distillation-point-method', type=int, default=1,
                  help='Which location distillation variant to use (1, 2, or 3)')

# ── Misc ──────────────────────────────────────────────────────────────────────
args.add_argument('--frame-size', type=int, default=200)

args = args.parse_args()
print(args)
