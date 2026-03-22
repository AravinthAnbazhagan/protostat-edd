"""
ProtoStat-EDD — Student Training Script
=========================================
Trains the student model (Sub_Joint_Prediction) via knowledge distillation
from the pre-trained teacher (Joint_Prediction).

HOW DISTILLATION WORKS:
  Each batch:
    1. Run teacher forward pass (no grad) → get soft type logits + loc prediction
    2. Run student forward pass           → student gets teacher outputs as targets
    3. Student type loss = hard CE + soft KL divergence from teacher
    4. Student loc  loss = (hard SmoothL1) + (copy-output dist) + (copy-weight dist)
    5. Backprop student only — teacher weights never change

HOW TO RUN:
  python train_student.py                    # full 300 episodes
  python train_student.py --num-episode 5   # quick test

RESUME: Automatic — checkpoints/student_checkpoint.pt
To restart: del checkpoints\student_checkpoint.pt
"""

import os, sys, time, json
import numpy as np
import torch
import torch.optim as optim

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _THIS_DIR)

from config import args
from data_loader import init_dataloader
from JointNetDrift import Joint_Prediction
from StudentJointNet import Sub_Joint_Prediction


# ── Paths ─────────────────────────────────────────────────────────────────────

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


# ── Checkpoint ────────────────────────────────────────────────────────────────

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
    start_ep    = ckpt["episode"] + 1
    best_type   = ckpt.get("best_type_acc", 0.0)
    best_loc    = ckpt.get("best_loc_r2", -999.0)
    best_loc_ep = ckpt.get("best_loc_ep", 0)
    print(f"Resuming from episode {start_ep}  "
          f"(best TypeAcc={best_type:.4f}, best LocR2={best_loc:.4f})")
    return (start_ep, best_type, best_loc, best_loc_ep,
            ckpt.get("train_loss", []),
            ckpt.get("train_type", []),
            ckpt.get("train_loc",  []))


# ── Load teacher ──────────────────────────────────────────────────────────────

def load_teacher(use_gpu):
    """
    Load the trained teacher model in eval mode.
    Teacher weights are NEVER updated during student training.
    """
    model_dir    = _model_dir()
    teacher_path = os.path.join(model_dir, f"{args.FAN}_best_loc_model.pkl")

    if not os.path.exists(teacher_path):
        # Fall back to final model if best_loc not saved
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
        p.requires_grad = False   # freeze completely

    print(f"Teacher loaded: {teacher_path}")
    return teacher


# ── Get teacher predictions ───────────────────────────────────────────────────

def get_teacher_outputs(teacher, datax, datay, locy, use_gpu):
    """
    Run teacher forward pass and extract:
      - raw type logits (batch, 4) for soft distillation
      - loc prediction  (batch, 1) for copy-output distillation
      - out layer weights            for copy-weight distillation
    """
    with torch.no_grad():
        embedding = teacher.PrototypicalNet(datax)
        # Get raw type logits from prototypical distances
        target_cpu = datay.to("cpu")
        input_cpu  = embedding.to("cpu")

        classes      = torch.unique(target_cpu)
        n_classes    = len(classes)
        support_idxs = [target_cpu.eq(c).nonzero()[:args.Ns].squeeze(1) for c in classes]
        prototypes   = torch.stack([input_cpu[idx].mean(0) for idx in support_idxs])

        query_idxs   = torch.stack(
            [target_cpu.eq(c).nonzero()[args.Ns:] for c in classes]
        ).view(-1)
        query_samples = input_cpu[query_idxs]

        from JointNetDrift import euclidean_dist
        dists = euclidean_dist(query_samples, prototypes)
        # Negative distances = logits (higher = closer = more likely)
        type_logits_query = -dists   # (n_query_total, n_classes)

        # Map back to full batch by assigning query logits to query positions
        # For distillation we only use query positions
        # Build full-batch logits tensor (support gets zeros)
        full_logits = torch.zeros(len(datax), n_classes)
        full_logits[query_idxs] = type_logits_query

        if use_gpu:
            full_logits = full_logits.cuda()

        # Location prediction from teacher
        loc_pred = teacher.DriftPointNet(embedding, datax)

    # Teacher out-layer weights for weight distillation
    teacher_loc_weights = list(teacher.DriftPointNet.out.parameters())

    return full_logits, loc_pred, teacher_loc_weights


# ── Main training ─────────────────────────────────────────────────────────────

def train_student():
    num_ep = args.student_num_episode   # 300

    print("\n" + "=" * 65)
    print("ProtoStat-EDD — Student Training (Knowledge Distillation)")
    print("=" * 65)
    print(f"  Input dim     : {args.Data_Vector_Length}")
    print(f"  Episodes      : {num_ep}   Batches/ep : {args.iterations}")
    print(f"  LR            : {args.student_lr}")
    print(f"  Type alpha    : {args.distillation_type_alpha}  "
          f"(hard CE weight = {args.distillation_type_alpha}, "
          f"KL weight = {1-args.distillation_type_alpha})")
    print(f"  Temperature T : {args.distillation_T}")
    print("=" * 65)

    print("\nLoading data...")
    train_dataloader, test_dataloader = init_dataloader()

    use_gpu = torch.cuda.is_available()
    device  = torch.device("cuda" if use_gpu else "cpu")
    print(f"Device: {device}")

    # Load teacher (frozen)
    teacher = load_teacher(use_gpu)

    # Build student
    student = Sub_Joint_Prediction(
        use_gpu            = use_gpu,
        Data_Vector_Length = args.Data_Vector_Length
    )
    if use_gpu:
        student = student.cuda()

    n_params = sum(p.numel() for p in student.parameters() if p.requires_grad)
    print(f"Student parameters: {n_params:,}")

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
        print(f"\nStudent training already complete ({num_ep} episodes).")
        print("Delete checkpoints/student_checkpoint.pt to retrain.")
        return

    print(f"\n{'='*60}")
    if start_ep == 0:
        print("Starting student training from episode 1")
    else:
        print(f"Resuming student training from episode {start_ep + 1}")
    print("=" * 60)

    total_start = time.time()

    for episode in range(start_ep, num_ep):
        student.train()
        ep_loss, ep_type, ep_loc = [], [], []

        for batch_idx, data in enumerate(train_dataloader):
            datax, datay, locy = data
            if use_gpu:
                datax, datay, locy = datax.cuda(), datay.cuda(), locy.cuda()

            # Get teacher outputs (no grad, frozen)
            t_type_logits, t_loc_pred, t_loc_weights = get_teacher_outputs(
                teacher, datax, datay, locy, use_gpu
            )

            optimizer.zero_grad()
            loss, type_acc, loc_r2 = student(
                datax, datay, locy,
                teacher_type_logits = t_type_logits,
                teacher_loc_pred    = t_loc_pred,
                teacher_loc_weights = t_loc_weights,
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
        left    = num_ep - episode - 1
        eta     = (elapsed / done) * left if done > 0 else 0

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
    print(f"Final student model saved: {final_path}")

    # Test evaluation
    print("\nRunning test evaluation...")
    student.eval()
    test_type, test_loc = [], []

    with torch.no_grad():
        for data in test_dataloader:
            datax, datay, locy = data
            if use_gpu:
                datax, datay, locy = datax.cuda(), datay.cuda(), locy.cuda()
            # No teacher needed at inference — student is standalone
            loss, type_acc, loc_r2 = student(datax, datay, locy)
            test_type.append(type_acc.item())
            test_loc.append(loc_r2.item())

    avg_type_acc = float(np.mean(test_type))
    avg_loc_r2   = float(np.mean(test_loc))

    result = {"avg_class_acc": avg_type_acc, "avg_loc_acc": avg_loc_r2}
    result_path = os.path.join(model_dir, f"{args.FAN}_student_result.json")
    with open(result_path, "w") as f:
        json.dump(result, f, indent=2)

    print(f"\n{'='*60}")
    print("STUDENT TEST RESULTS")
    print("=" * 60)
    print(f"  TypeAcc : {avg_type_acc:.4f}  ({avg_type_acc*100:.2f}%)")
    print(f"  LocR2   : {avg_loc_r2:.4f}")
    print(f"  Saved   : {result_path}")
    print("=" * 60)
    print("\nTeacher for comparison:")
    try:
        teacher_result = json.load(open(
            os.path.join(model_dir, f"{args.FAN}_result.json")
        ))
        print(f"  TypeAcc : {teacher_result['avg_class_acc']:.4f}")
        print(f"  LocR2   : {teacher_result['avg_loc_acc']:.4f}")
    except:
        pass

    return student


if __name__ == "__main__":
    train_student()
