"""
ProtoStat-EDD — Student Training Script (FIXED)
=================================================
Trains the student via proper Hinton-style knowledge distillation.

WHAT WAS BROKEN BEFORE (and is now fixed):
  1. Teacher logits were only computed for QUERY samples (20/40).
     Support samples got zeros [0,0,0,0] — half the batch was garbage.
     FIX: teacher now runs on ALL 40 samples using a fresh prototype
          computation that treats every sample as a query.

  2. L_CW forced student output-layer weights → teacher output-layer weights.
     These layers have incompatible input spaces — same shape, different meaning.
     This caused LocR2 to crash to -26000 repeatedly.
     FIX: L_CW removed entirely. Location distillation = hard SmoothL1 only.

  3. KL divergence was computed on raw unbounded negative distances.
     FIX: teacher computes softmax(−distances/T) — proper probabilities.

HOW TO RUN:
  python train_student.py
  del checkpoints\\student_checkpoint.pt   (to restart from scratch)
"""

import os, sys, time, json
import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _THIS_DIR)

from config import args
from data_loader import init_dataloader
from JointNetDrift import Joint_Prediction
from StudentJointNet import Sub_Joint_Prediction


# ── Paths ──────────────────────────────────────────────────────────────────────

def _ckpt_path():
    d = os.path.join(_THIS_DIR, "checkpoints")
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, "student_checkpoint.pt")

def _model_dir():
    d = os.path.join(_THIS_DIR, "input", "Model", args.DATA_FILE)
    os.makedirs(d, exist_ok=True)
    return d

def _fmt_time(s):
    h, r = divmod(max(0, int(s)), 3600)
    m, s = divmod(r, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


# ── Checkpoint ─────────────────────────────────────────────────────────────────

def save_checkpoint(episode, model, optimizer, scheduler,
                    best_type_acc, best_loc_r2, best_loc_ep,
                    train_loss, train_type, train_loc):
    torch.save({
        "episode"       : episode,
        "model_state"   : model.state_dict(),
        "opt_state"     : optimizer.state_dict(),
        "sch_state"     : scheduler.state_dict(),
        "best_type_acc" : best_type_acc,
        "best_loc_r2"   : best_loc_r2,
        "best_loc_ep"   : best_loc_ep,
        "train_loss"    : train_loss,
        "train_type"    : train_type,
        "train_loc"     : train_loc,
    }, _ckpt_path())


def load_checkpoint(model, optimizer, scheduler):
    path = _ckpt_path()
    if not os.path.exists(path):
        return 0, 0.0, -999.0, 0, [], [], []
    print(f"\nCheckpoint found: {path}")
    ckpt = torch.load(path, map_location="cpu")
    model.load_state_dict(ckpt["model_state"])
    optimizer.load_state_dict(ckpt["opt_state"])
    scheduler.load_state_dict(ckpt["sch_state"])
    ep          = ckpt["episode"] + 1
    best_type   = ckpt.get("best_type_acc", 0.0)
    best_loc    = ckpt.get("best_loc_r2", -999.0)
    best_loc_ep = ckpt.get("best_loc_ep", 0)
    print(f"Resuming from episode {ep}  "
          f"(best TypeAcc={best_type:.4f}, best LocR2={best_loc:.4f})")
    return (ep, best_type, best_loc, best_loc_ep,
            ckpt.get("train_loss", []),
            ckpt.get("train_type", []),
            ckpt.get("train_loc",  []))


# ── Load teacher ───────────────────────────────────────────────────────────────

def load_teacher(use_gpu):
    """Load the best teacher model, frozen. Weights never change during student training."""
    model_dir    = _model_dir()
    teacher_path = os.path.join(model_dir, f"{args.FAN}_best_loc_model.pkl")
    if not os.path.exists(teacher_path):
        teacher_path = os.path.join(model_dir, f"{args.FAN}_model_embeding.pkl")

    teacher = Joint_Prediction(
        use_gpu            = use_gpu,
        Data_Vector_Length = args.Data_Vector_Length,
        ModelSelect        = args.FAN
    )
    teacher.load_state_dict(torch.load(teacher_path, map_location="cpu"))
    if use_gpu:
        teacher = teacher.cuda()
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False
    print(f"Teacher loaded  : {teacher_path}")
    return teacher


# ── Get teacher soft probabilities (THE FIXED FUNCTION) ────────────────────────

def get_teacher_soft_probs(teacher, datax, datay, use_gpu):
    """
    Compute soft type probabilities from teacher for ALL 40 samples in the batch.

    THE BUG THAT WAS HERE BEFORE:
      The old version split the batch into support (20) and query (20),
      computed logits only for query samples, and assigned zeros to support
      samples. Half the batch received [0,0,0,0] as teacher outputs — useless
      and harmful for KL divergence training.

    THE FIX:
      Use the SAVED centroid matrix (computed at end of teacher training) as
      fixed prototypes. Compute distances from ALL 40 samples to these 4
      centroids. Apply softmax to get proper probability distributions.
      Every sample in the batch gets a real teacher prediction.

    WHY THIS IS CORRECT:
      The teacher's centroid matrix stores the average embedding for each
      drift type across the full training set. It is a stable, high-quality
      representation of each class. Using it avoids the support/query split
      entirely and gives consistent teacher signals for every sample.
    """
    with torch.no_grad():
        # Embed all 40 samples through the teacher encoder
        embedding = teacher.PrototypicalNet(datax)   # (40, 64)

        # Load saved centroids (4 prototypes, one per class)
        centroid_path = os.path.join(_model_dir(), f"{args.FAN}_centroid_matrix.pt")
        centroids = torch.load(centroid_path, map_location=datax.device)  # (4, 64)

        # Euclidean distances from each sample to each prototype
        # Shape: (40, 4)
        diffs = embedding.unsqueeze(1) - centroids.unsqueeze(0)  # (40, 4, 64)
        dists = torch.sum(diffs ** 2, dim=2)                     # (40, 4)

        # Convert to soft probabilities:
        # Closer prototype = higher probability → negate distances before softmax
        T         = args.distillation_T   # temperature (1 by default)
        soft_probs = F.softmax(-dists / T, dim=1)   # (40, 4), proper probabilities

    return soft_probs


# ── Main ───────────────────────────────────────────────────────────────────────

def train_student():
    num_ep = args.student_num_episode   # 300

    print("\n" + "=" * 65)
    print("ProtoStat-EDD — Student Training (Knowledge Distillation FIXED)")
    print("=" * 65)
    print(f"  Input dim     : {args.Data_Vector_Length}")
    print(f"  Episodes      : {num_ep}   Batches/ep : {args.iterations}")
    print(f"  LR            : {args.student_lr}")
    print(f"  Type alpha    : {args.distillation_type_alpha}  "
          f"(hard={args.distillation_type_alpha}, "
          f"KL={1-args.distillation_type_alpha})")
    print(f"  Temperature T : {args.distillation_T}")
    print(f"  Loc distill   : SmoothL1 only (L_CW removed — arch mismatch)")
    print(f"  Teacher scope : ALL 40 samples via saved centroid matrix")
    print("=" * 65)

    print("\nLoading data...")
    train_dataloader, test_dataloader = init_dataloader()

    use_gpu = torch.cuda.is_available()
    device  = torch.device("cuda" if use_gpu else "cpu")
    print(f"Device: {device}")

    teacher = load_teacher(use_gpu)

    student = Sub_Joint_Prediction(
        use_gpu            = use_gpu,
        Data_Vector_Length = args.Data_Vector_Length
    )
    if use_gpu:
        student = student.cuda()

    n_params = sum(p.numel() for p in student.parameters() if p.requires_grad)
    print(f"Student params  : {n_params:,}")

    optimizer = optim.Adam(student.parameters(), lr=args.student_lr)
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, gamma=args.lr_scheduler_gamma, step_size=args.lr_scheduler_step
    )

    (start_ep, best_type_acc, best_loc_r2, best_loc_ep,
     train_loss_hist, train_type_hist, train_loc_hist) = load_checkpoint(
        student, optimizer, scheduler
    )

    model_dir     = _model_dir()
    best_loc_path = os.path.join(model_dir, f"{args.FAN}_student_best_loc.pkl")
    final_path    = os.path.join(model_dir, f"{args.FAN}_student_model_embeding.pkl")

    if start_ep >= num_ep:
        print(f"\nTraining already complete ({num_ep} episodes). "
              "Delete student_checkpoint.pt to retrain.")
        return

    print(f"\n{'='*60}")
    if start_ep == 0:
        print("Starting student training from episode 1")
    else:
        print(f"Resuming from episode {start_ep + 1}")
    print("=" * 60)
    print(f"  Ep      Loss       TypeAcc    LocR2      LR          Elapsed     ETA")
    print(f"  {'-'*75}")

    total_start = time.time()

    for episode in range(start_ep, num_ep):
        student.train()
        ep_loss, ep_type, ep_loc = [], [], []

        for data in train_dataloader:
            datax, datay, locy = data
            if use_gpu:
                datax, datay, locy = datax.cuda(), datay.cuda(), locy.cuda()

            # Get soft type probabilities from teacher for ALL 40 samples
            soft_probs = get_teacher_soft_probs(teacher, datax, datay, use_gpu)

            optimizer.zero_grad()
            loss, type_acc, loc_r2 = student(
                datax, datay, locy,
                teacher_type_logits = soft_probs,
            )
            loss.backward()
            optimizer.step()

            ep_loss.append(loss.item())
            ep_type.append(type_acc.item())
            ep_loc.append(loc_r2.item())

        avg_loss = float(np.mean(ep_loss))
        avg_type = float(np.mean(ep_type))
        avg_loc  = float(np.mean(ep_loc))

        train_loss_hist.extend(ep_loss)
        train_type_hist.extend(ep_type)
        train_loc_hist.extend(ep_loc)

        old_lr = optimizer.param_groups[0]["lr"]
        scheduler.step()
        new_lr = optimizer.param_groups[0]["lr"]
        lr_tag = "  [LR decayed]" if new_lr < old_lr else ""

        elapsed = time.time() - total_start
        done    = episode - start_ep + 1
        eta     = (elapsed / done) * (num_ep - episode - 1) if done > 0 else 0

        print(
            f"  [{episode+1:4d}/{num_ep}] "
            f"Loss: {avg_loss:7.4f}  "
            f"TypeAcc: {avg_type:.4f}  "
            f"LocR2: {avg_loc:7.4f}  "
            f"LR: {new_lr:.6f}  "
            f"Elapsed: {_fmt_time(elapsed)}  "
            f"ETA: {_fmt_time(eta)}"
            f"{lr_tag}",
            flush=True
        )

        if avg_type > best_type_acc:
            best_type_acc = avg_type

        if avg_loc > best_loc_r2:
            best_loc_r2 = avg_loc
            best_loc_ep = episode + 1
            torch.save(student.state_dict(), best_loc_path)
            print(f"    New best LocR2: {best_loc_r2:.4f}  (saved)")

        if (episode + 1) % 10 == 0 or episode == num_ep - 1:
            save_checkpoint(
                episode, student, optimizer, scheduler,
                best_type_acc, best_loc_r2, best_loc_ep,
                train_loss_hist, train_type_hist, train_loc_hist
            )
            print(f"    [checkpoint saved — episode {episode+1}]")

    total_time = time.time() - total_start
    print(f"\n{'='*60}")
    print(f"Student training complete in {_fmt_time(total_time)}")
    print(f"Best TypeAcc : {best_type_acc:.4f}")
    print(f"Best LocR2   : {best_loc_r2:.4f} at episode {best_loc_ep}")
    print("=" * 60)

    torch.save(student.state_dict(), final_path)
    print(f"Final model saved: {final_path}")

    # Test on best checkpoint (not final — avoids the bug where final != best)
    print("\nRunning test evaluation on BEST checkpoint...")
    if os.path.exists(best_loc_path):
        student.load_state_dict(torch.load(best_loc_path, map_location="cpu"))
        print(f"  Loaded best loc checkpoint (ep {best_loc_ep})")

    student.eval()
    test_type, test_loc = [], []
    with torch.no_grad():
        for data in test_dataloader:
            datax, datay, locy = data
            if use_gpu:
                datax, datay, locy = datax.cuda(), datay.cuda(), locy.cuda()
            _, type_acc, loc_r2 = student(datax, datay, locy)
            test_type.append(type_acc.item())
            test_loc.append(loc_r2.item())

    avg_type_acc = float(np.mean(test_type))
    avg_loc_r2   = float(np.mean(test_loc))

    result = {"avg_class_acc": avg_type_acc, "avg_loc_acc": avg_loc_r2}
    result_path = os.path.join(model_dir, f"{args.FAN}_student_result.json")
    with open(result_path, "w") as f:
        json.dump(result, f, indent=2)

    print(f"\n{'='*60}")
    print("STUDENT TEST RESULTS (best checkpoint)")
    print("=" * 60)
    print(f"  TypeAcc : {avg_type_acc:.4f}  ({avg_type_acc*100:.2f}%)")
    print(f"  LocR2   : {avg_loc_r2:.4f}")
    print(f"  Saved   : {result_path}")
    print("=" * 60)

    print("\n COMPARISON TABLE")
    print(" " + "-" * 48)
    print(f" {'Model':<14} {'TypeAcc':>10} {'LocR2':>10}")
    print(" " + "-" * 48)
    for name, fname in [("Teacher",  f"{args.FAN}_result.json"),
                         ("Student",  f"{args.FAN}_student_result.json"),
                         ("Small",    f"{args.FAN}_small_result.json")]:
        try:
            r = json.load(open(os.path.join(model_dir, fname)))
            print(f" {name:<14} {r['avg_class_acc']:>10.4f} {r['avg_loc_acc']:>10.4f}")
        except:
            pass
    print(" " + "-" * 48)


if __name__ == "__main__":
    train_student()
    