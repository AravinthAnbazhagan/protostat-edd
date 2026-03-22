"""
ProtoStat-EDD — Teacher Training Script
=========================================

FEATURES:
  Resume after crash  — run the same command again, picks up exactly where stopped
  Clear progress      — every episode shows Loss, TypeAcc, LocR², LR, Elapsed, ETA
  Auto-checkpoint     — saved every 10 episodes
  Best model saving   — saves whenever type accuracy improves
  Final test results  — saved to result JSON

HOW TO RUN:
  python train_teacher.py                   # full 600 episodes (or resume)
  python train_teacher.py --num-episode 5   # quick test

HOW RESUME WORKS:
  Every 10 episodes a checkpoint saves everything needed to continue:
  model weights, optimizer state, scheduler state, full history.
  If it crashes at episode 347, run again → prints "Resuming from episode 348".
  To restart from scratch: delete checkpoints/teacher_checkpoint.pt
"""

import os
import sys
import time
import json
import numpy as np
import torch
import torch.optim as optim

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _THIS_DIR)

from config import args
from data_loader import init_dataloader
from JointNetDrift import Joint_Prediction


# ─── Paths ────────────────────────────────────────────────────────────────────

def _checkpoint_path():
    d = os.path.join(_THIS_DIR, "checkpoints")
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, "teacher_checkpoint.pt")

def _model_dir():
    d = os.path.join(_THIS_DIR, "input", "Model", args.DATA_FILE)
    os.makedirs(d, exist_ok=True)
    return d

def _fmt_time(seconds):
    h, rem = divmod(max(0, int(seconds)), 3600)
    m, s   = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"

def _reinit_driftpointnet(model):
    """
    Reinitialise DriftPointNet weights at the start of Phase 2.

    WHY THIS IS NEEDED:
      DriftPointNet was frozen during all of Phase 1 (50 episodes).
      Its weights are still the original PyTorch random initialisation.
      The sum of 800 small random weights tends negative, so the output
      before sigmoid was near -3.26 (sigmoid(−3.26) ≈ 0.037).
      The trained encoder also outputs embeddings in a completely different
      distribution than the random embeddings seen at init time.

      Reinitialising with Kaiming init:
        - weights scaled for ReLU networks
        - biases zeroed → Linear output starts near 0.0
        - model starts Phase 2 in a neutral, well-conditioned state
    """
    for m in model.DriftPointNet.modules():
        if isinstance(m, torch.nn.Linear):
            torch.nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
            torch.nn.init.zeros_(m.bias)
    print("    [DriftPointNet reinitialised with Kaiming init for Phase 2]")


# ─── Learning rate scheduler ──────────────────────────────────────────────────

def init_lr_scheduler(optimizer):
    return torch.optim.lr_scheduler.StepLR(
        optimizer = optimizer,
        gamma     = args.lr_scheduler_gamma,
        step_size = args.lr_scheduler_step
    )


# ─── Checkpoint save / load ───────────────────────────────────────────────────
# Checkpoint now stores TWO optimizers, TWO schedulers, and best_loc_acc.
# This ensures resume works correctly across phase boundaries.

def save_checkpoint(episode, model,
                    opt1, opt2, sch1, sch2,
                    best_class_acc, best_episode,
                    best_loc_acc, best_loc_episode,
                    train_loss, train_class_acc, train_loc_acc,
                    centroid_matrix):
    torch.save({
        "episode"          : episode,
        "model_state"      : model.state_dict(),
        "optimizer1_state" : opt1.state_dict(),
        "optimizer2_state" : opt2.state_dict(),
        "scheduler1_state" : sch1.state_dict(),
        "scheduler2_state" : sch2.state_dict(),
        "best_class_acc"   : best_class_acc,
        "best_episode"     : best_episode,
        "best_loc_acc"     : best_loc_acc,
        "best_loc_episode" : best_loc_episode,
        "train_loss"       : train_loss,
        "train_class_acc"  : train_class_acc,
        "train_loc_acc"    : train_loc_acc,
        "centroid_matrix"  : centroid_matrix,
    }, _checkpoint_path())


def load_checkpoint(model, opt1, opt2, sch1, sch2):
    path = _checkpoint_path()
    if not os.path.exists(path):
        return 0, 0.0, 0, -999.0, 0, [], [], [], torch.Tensor()

    print(f"\nCheckpoint found: {path}")
    ckpt = torch.load(path, map_location="cpu")

    model.load_state_dict(ckpt["model_state"])

    # Handle both old checkpoint format (single optimizer) and new format
    if "optimizer1_state" in ckpt:
        opt1.load_state_dict(ckpt["optimizer1_state"])
        opt2.load_state_dict(ckpt["optimizer2_state"])
        sch1.load_state_dict(ckpt["scheduler1_state"])
        sch2.load_state_dict(ckpt["scheduler2_state"])
    else:
        # Old checkpoint — single optimizer, load into phase1 optimizer
        opt1.load_state_dict(ckpt["optimizer_state"])
        sch1.load_state_dict(ckpt["scheduler_state"])

    start_ep        = ckpt["episode"] + 1
    best_class_acc  = ckpt.get("best_class_acc", 0.0)
    best_episode    = ckpt.get("best_episode", 0)
    best_loc_acc    = ckpt.get("best_loc_acc", -999.0)
    best_loc_episode= ckpt.get("best_loc_episode", 0)
    t_loss          = ckpt.get("train_loss", [])
    t_class         = ckpt.get("train_class_acc", [])
    t_loc           = ckpt.get("train_loc_acc", [])
    centroids       = ckpt.get("centroid_matrix", torch.Tensor())

    phase = "Phase 1" if start_ep <= 50 else "Phase 2"
    print(f"Resuming from episode {start_ep}  [{phase}]")
    print(f"  Best TypeAcc so far: {best_class_acc:.4f} at episode {best_episode}")
    if best_loc_acc > -999:
        print(f"  Best LocR2  so far: {best_loc_acc:.4f} at episode {best_loc_episode}")
    return (start_ep, best_class_acc, best_episode,
            best_loc_acc, best_loc_episode,
            t_loss, t_class, t_loc, centroids)


# ─── Main training function ───────────────────────────────────────────────────

def train_teacher():
    """
    Two-phase teacher training.

    Phase 1 (episodes 1-50)  — Type classification only:
      PrototypicalNet + FAN encoder train.
      DriftPointNet is frozen.
      Loss = class_loss only.

    Phase 2 (episodes 51-600) — Location regression only:
      DriftPointNet trains.
      PrototypicalNet is frozen (preserves learned type representations).
      Loss = loc_loss only. Full 550-episode gradient budget for location.

    Expected results:
      TypeAcc: ~98%  (same as before, converges in phase 1)
      LocR2  : 0.5-0.8  (was -2.9 before, now has full budget)
    """
    PHASE1_END  = 50
    ModelSelect = args.FAN

    print("\n" + "=" * 65)
    print("ProtoStat-EDD — Teacher Training (Two-Phase)")
    print("=" * 65)
    print(f"  Encoder       : {ModelSelect}")
    print(f"  Input dim     : {args.Data_Vector_Length}  (15 windows x 25 signals, incl. positional)")
    print(f"  Embedding dim : {args.centord_Vector_Length}")
    print(f"  Phase 1       : episodes   1-{PHASE1_END}   type only  LR={args.lr}")
    print(f"  Phase 2       : episodes {PHASE1_END+1}-{args.num_episode}  loc+enc   LR(loc)={args.lr*0.1:.4f}  LR(enc)={args.lr*0.01:.5f}")
    print(f"  Checkpoint    : every 10 episodes")
    print("=" * 65)

    print("\nLoading data...")
    train_dataloader, test_dataloader = init_dataloader()

    use_gpu = torch.cuda.is_available()
    device  = torch.device("cuda" if use_gpu else "cpu")
    print(f"Device        : {device}")

    model = Joint_Prediction(
        use_gpu            = use_gpu,
        Data_Vector_Length = args.Data_Vector_Length,
        ModelSelect        = ModelSelect
    )
    if use_gpu:
        model = model.cuda()

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Parameters    : {n_params:,}")

    # ── Two optimizers — one per phase ────────────────────────────────────────
    #
    # Phase 1 optimizer: trains PrototypicalNet only at full LR.
    #
    # Phase 2 optimizer: trains BOTH networks, but at different rates:
    #   - DriftPointNet gets full LR (0.001) — learning from scratch
    #   - PrototypicalNet gets 0.1× LR (0.0001) — fine-tuning only
    #
    # WHY UNFREEZE THE ENCODER IN PHASE 2:
    #   The encoder in Phase 1 was trained to maximise TYPE discrimination.
    #   Its 64-dim embeddings encode "which class is this stream" but NOT
    #   "where in this stream did the change happen."
    #   If we freeze it in Phase 2, the location head sees embeddings with
    #   no location signal — it cannot learn no matter how long we train.
    #   By unfreezing it at a low LR, the encoder can gently adapt to also
    #   encode location information, without destroying the type accuracy.
    #
    # WHY LOWER LR FOR ENCODER IN PHASE 2:
    #   High LR would overwrite the type representations built in Phase 1,
    #   causing TypeAcc to collapse. At 0.1× LR, the encoder fine-tunes
    #   slowly while the location head learns at full speed.

    LR_P2_LOC = args.lr * 0.1    # 0.001 for DriftPointNet
    LR_P2_ENC = args.lr * 0.01   # 0.0001 for PrototypicalNet (fine-tune only)

    optimizer_phase1 = optim.Adam(
        model.PrototypicalNet.parameters(), lr=args.lr
    )
    optimizer_phase2 = optim.Adam([
        {"params": model.DriftPointNet.parameters(),   "lr": LR_P2_LOC},
        {"params": model.PrototypicalNet.parameters(), "lr": LR_P2_ENC},
    ])
    scheduler_phase1 = init_lr_scheduler(optimizer_phase1)
    scheduler_phase2 = init_lr_scheduler(optimizer_phase2)

    (start_episode, best_class_acc, best_episode,
     best_loc_acc, best_loc_episode,
     train_loss, train_class_acc, train_loc_acc,
     centroid_matrix) = load_checkpoint(
        model,
        optimizer_phase1, optimizer_phase2,
        scheduler_phase1, scheduler_phase2
    )

    model_dir      = _model_dir()
    best_type_path = os.path.join(model_dir, f"{ModelSelect}_best_type_model.pkl")
    best_loc_path  = os.path.join(model_dir, f"{ModelSelect}_best_loc_model.pkl")
    final_path     = os.path.join(model_dir, f"{ModelSelect}_model_embeding.pkl")
    centroid_path  = os.path.join(model_dir, f"{ModelSelect}_centroid_matrix.pt")

    if start_episode >= args.num_episode:
        print(f"\nTraining already complete ({args.num_episode} episodes done).")
        print("Delete checkpoints/teacher_checkpoint.pt to retrain from scratch.")
        return

    print(f"\n{'='*60}")
    if start_episode == 0:
        print("Starting training from episode 1  [Phase 1]")
    else:
        phase_label = "Phase 1" if start_episode < PHASE1_END else "Phase 2"
        print(f"Resuming from episode {start_episode + 1}  [{phase_label}]")
    print("=" * 60)

    total_start = time.time()

    for episode in range(start_episode, args.num_episode):

        phase     = 1 if episode < PHASE1_END else 2
        optimizer = optimizer_phase1 if phase == 1 else optimizer_phase2
        scheduler = scheduler_phase1 if phase == 1 else scheduler_phase2

        # ── Freeze / unfreeze per phase ───────────────────────────────────────
        # Phase 1: only encoder trains, locator frozen
        # Phase 2: BOTH train — encoder at 0.01× LR, locator at 0.1× LR
        #          (locator still has priority; encoder just fine-tunes)
        for p in model.PrototypicalNet.parameters():
            p.requires_grad = True   # always on — P1 trains at full LR, P2 at low LR
        for p in model.DriftPointNet.parameters():
            p.requires_grad = (phase == 2)   # frozen in P1, active in P2

        # Print banner at phase boundaries
        if episode == 0:
            print(f"\n  ── PHASE 1: Type classifier (episodes 1-{PHASE1_END}) ──")
            print(f"  {'Ep':<8} {'Loss':<10} {'TypeAcc':<10} {'LocR2':<10} {'LR':<12} {'Elapsed':<12} ETA")
            print("  " + "-" * 80)
        elif episode == PHASE1_END:
            # Reinitialise DriftPointNet before Phase 2 starts
            _reinit_driftpointnet(model)
            print(f"\n  ── PHASE 2: Location head (episodes {PHASE1_END+1}-{args.num_episode}) ──")
            print(f"  {'Ep':<8} {'Loss':<10} {'TypeAcc':<10} {'LocR2':<10} {'LR':<12} {'Elapsed':<12} ETA")
            print("  " + "-" * 80)

        model.train()
        ep_loss, ep_class, ep_loc = [], [], []

        for batch_idx, data in enumerate(train_dataloader):
            optimizer.zero_grad()
            datax, datay, locy = data
            if use_gpu:
                datax, datay, locy = datax.cuda(), datay.cuda(), locy.cuda()

            loss, class_acc, loc_acc, centroid_matrix = model(
                datax, datay, locy, phase=phase
            )
            loss.backward()
            optimizer.step()

            ep_loss.append(loss.item())
            ep_class.append(class_acc.item())
            ep_loc.append(loc_acc.item())

        avg_loss  = float(np.mean(ep_loss))
        avg_class = float(np.mean(ep_class))
        avg_loc   = float(np.mean(ep_loc))

        train_loss.extend(ep_loss)
        train_class_acc.extend(ep_class)
        train_loc_acc.extend(ep_loc)

        old_lr = optimizer.param_groups[0]["lr"]
        scheduler.step()
        new_lr = optimizer.param_groups[0]["lr"]
        lr_tag = "  [LR decayed]" if new_lr < old_lr else ""

        elapsed = time.time() - total_start
        done    = episode - start_episode + 1
        left    = args.num_episode - episode - 1
        rate    = done / elapsed if elapsed > 0 else 1
        eta     = left / rate if rate > 0 else 0

        phase_tag = "P1" if phase == 1 else "P2"
        print(
            f"  [{episode+1:4d}/{args.num_episode}|{phase_tag}] "
            f"Loss: {avg_loss:7.4f}  "
            f"TypeAcc: {avg_class:.4f}  "
            f"LocR2: {avg_loc:7.4f}  "
            f"LR: {new_lr:.6f}  "
            f"Elapsed: {_fmt_time(elapsed)}  "
            f"ETA: {_fmt_time(eta)}"
            f"{lr_tag}",
            flush=True
        )

        if phase == 1 and avg_class > best_class_acc:
            best_class_acc = avg_class
            best_episode   = episode + 1
            torch.save(model.state_dict(), best_type_path)
            print(f"    New best TypeAcc : {best_class_acc:.4f}  (saved)")

        if phase == 2 and avg_loc > best_loc_acc:
            best_loc_acc     = avg_loc
            best_loc_episode = episode + 1
            torch.save(model.state_dict(), best_loc_path)
            print(f"    New best LocR2   : {best_loc_acc:.4f}  (saved)")

        if (episode + 1) % 10 == 0 or episode == args.num_episode - 1:
            save_checkpoint(
                episode, model,
                optimizer_phase1, optimizer_phase2,
                scheduler_phase1, scheduler_phase2,
                best_class_acc, best_episode,
                best_loc_acc, best_loc_episode,
                train_loss, train_class_acc, train_loc_acc,
                centroid_matrix
            )
            print(f"    [checkpoint saved — episode {episode+1}]")

    total_time = time.time() - total_start
    print(f"\n{'='*60}")
    print(f"Training complete in {_fmt_time(total_time)}")
    print(f"Best TypeAcc : {best_class_acc:.4f} at episode {best_episode}")
    print(f"Best LocR2   : {best_loc_acc:.4f} at episode {best_loc_episode}")
    print("=" * 60)

    torch.save(model.state_dict(), final_path)
    torch.save(centroid_matrix, centroid_path)
    print(f"Final model saved    : {final_path}")
    print(f"Centroid matrix saved: {centroid_path}")

    n_last   = min(5 * args.iterations, len(train_loss))
    loss_log = {
        "train_loss"      : float(np.mean(train_loss[-n_last:])),
        "train_class_acc" : float(np.mean(train_class_acc[-n_last:])),
        "train_loc_acc"   : float(np.mean(train_loc_acc[-n_last:]))
    }
    loss_path = os.path.join(model_dir, f"{ModelSelect}_loss.json")
    with open(loss_path, "w") as f:
        json.dump(loss_log, f, indent=2)
    print(f"Loss log saved       : {loss_path}")

    print("\nRunning test evaluation...")
    model.eval()
    test_class_acc, test_loc_acc = [], []

    with torch.no_grad():
        for data in test_dataloader:
            datax, datay, locy = data
            if use_gpu:
                datax, datay, locy = datax.cuda(), datay.cuda(), locy.cuda()
            _, class_acc, loc_acc, centroid_matrix = model(
                datax, datay, locy, phase=2
            )
            test_class_acc.append(class_acc.item())
            test_loc_acc.append(loc_acc.item())

    torch.save(centroid_matrix, centroid_path)

    avg_class_acc = float(np.mean(test_class_acc))
    avg_loc_acc   = float(np.mean(test_loc_acc))

    result = {"avg_class_acc": avg_class_acc, "avg_loc_acc": avg_loc_acc}
    result_path = os.path.join(model_dir, f"{ModelSelect}_result.json")
    with open(result_path, "w") as f:
        json.dump(result, f, indent=2)

    print(f"\n{'='*60}")
    print("TEST RESULTS")
    print("=" * 60)
    print(f"  Type Accuracy : {avg_class_acc:.4f}  ({avg_class_acc*100:.2f}%)")
    print(f"  Location R2   : {avg_loc_acc:.4f}")
    print(f"  Saved to      : {result_path}")
    print("=" * 60)
    print("\nType-LDD Table II benchmark:")
    print("  Synthetic: TypeAcc ~83-93%,  LocR2 ~0.70+")
    print(f"  Your result: TypeAcc {avg_class_acc*100:.1f}%,  LocR2 {avg_loc_acc:.2f}")

    return model, centroid_matrix


# ─── Entry point ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    train_teacher()