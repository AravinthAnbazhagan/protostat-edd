"""
ProtoStat-EDD — Small Baseline Training Script
================================================
Trains the small model (Small_Prediction) WITHOUT knowledge distillation.
Same architecture as student, same data — only hard labels used.

Purpose: ablation baseline to prove distillation helps.
Compare student_result.json vs small_result.json.

HOW TO RUN:
  python train_small.py                   # full 600 episodes
  python train_small.py --num-episode 5  # quick test

RESUME: Automatic — checkpoints/small_checkpoint.pt
"""

import os, sys, time, json
import numpy as np
import torch
import torch.optim as optim

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _THIS_DIR)

from config import args
from data_loader import init_dataloader
from SmallJointNet import Small_Prediction


def _ckpt_path():
    d = os.path.join(_THIS_DIR, "checkpoints")
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, "small_checkpoint.pt")

def _model_dir():
    d = os.path.join(_THIS_DIR, "input", "Model", args.DATA_FILE)
    os.makedirs(d, exist_ok=True)
    return d

def _fmt_time(s):
    h, r = divmod(max(0, int(s)), 3600)
    m, s = divmod(r, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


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
    print(f"Resuming from episode {start_ep}")
    return (start_ep, best_type, best_loc, best_loc_ep,
            ckpt.get("train_loss", []),
            ckpt.get("train_type", []),
            ckpt.get("train_loc",  []))


def train_small():
    num_ep = args.num_episode   # 600 — same as teacher for fair comparison

    print("\n" + "=" * 65)
    print("ProtoStat-EDD — Small Baseline Training (No Distillation)")
    print("=" * 65)
    print(f"  Input dim : {args.Data_Vector_Length}")
    print(f"  Episodes  : {num_ep}   Batches/ep : {args.iterations}")
    print(f"  LR        : {args.lr}")
    print(f"  Purpose   : ablation baseline — compare with student")
    print("=" * 65)

    print("\nLoading data...")
    train_dataloader, test_dataloader = init_dataloader()

    use_gpu = torch.cuda.is_available()
    device  = torch.device("cuda" if use_gpu else "cpu")
    print(f"Device: {device}")

    model = Small_Prediction(
        use_gpu            = use_gpu,
        Data_Vector_Length = args.Data_Vector_Length
    )
    if use_gpu:
        model = model.cuda()

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Parameters: {n_params:,}")

    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, gamma=args.lr_scheduler_gamma, step_size=args.lr_scheduler_step
    )

    (start_ep, best_type_acc, best_loc_r2, best_loc_ep,
     train_loss_hist, train_type_hist, train_loc_hist) = load_checkpoint(
        model, optimizer, scheduler
    )

    model_dir     = _model_dir()
    best_loc_path = os.path.join(model_dir, f"{args.FAN}_small_best_loc.pkl")
    final_path    = os.path.join(model_dir, f"{args.FAN}_small_model_embeding.pkl")

    if start_ep >= num_ep:
        print(f"\nSmall baseline training already complete ({num_ep} episodes).")
        print("Delete checkpoints/small_checkpoint.pt to retrain.")
        return

    print(f"\n{'='*60}")
    if start_ep == 0:
        print("Starting small model training from episode 1")
    else:
        print(f"Resuming from episode {start_ep + 1}")
    print("=" * 60)

    total_start = time.time()

    for episode in range(start_ep, num_ep):
        model.train()
        ep_loss, ep_type, ep_loc = [], [], []

        for batch_idx, data in enumerate(train_dataloader):
            datax, datay, locy = data
            if use_gpu:
                datax, datay, locy = datax.cuda(), datay.cuda(), locy.cuda()

            optimizer.zero_grad()
            loss, type_acc, loc_r2 = model(datax, datay, locy)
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
            torch.save(model.state_dict(), best_loc_path)
            print(f"    New best LocR2: {best_loc_r2:.4f}  (saved)")

        if (episode + 1) % 10 == 0 or episode == num_ep - 1:
            save_checkpoint(
                episode, model, optimizer, scheduler,
                best_type_acc, best_loc_r2, best_loc_ep,
                train_loss_hist, train_type_hist, train_loc_hist
            )
            print(f"    [checkpoint saved — episode {episode+1}]")

    total_time = time.time() - total_start
    print(f"\n{'='*60}")
    print(f"Small model training complete in {_fmt_time(total_time)}")
    print(f"Best TypeAcc : {best_type_acc:.4f}")
    print(f"Best LocR2   : {best_loc_r2:.4f} at episode {best_loc_ep}")
    print("=" * 60)

    torch.save(model.state_dict(), final_path)
    print(f"Final small model saved: {final_path}")

    # Test evaluation
    print("\nRunning test evaluation...")
    model.eval()
    test_type, test_loc = [], []

    with torch.no_grad():
        for data in test_dataloader:
            datax, datay, locy = data
            if use_gpu:
                datax, datay, locy = datax.cuda(), datay.cuda(), locy.cuda()
            loss, type_acc, loc_r2 = model(datax, datay, locy)
            test_type.append(type_acc.item())
            test_loc.append(loc_r2.item())

    avg_type_acc = float(np.mean(test_type))
    avg_loc_r2   = float(np.mean(test_loc))

    result = {"avg_class_acc": avg_type_acc, "avg_loc_acc": avg_loc_r2}
    result_path = os.path.join(model_dir, f"{args.FAN}_small_result.json")
    with open(result_path, "w") as f:
        json.dump(result, f, indent=2)

    print(f"\n{'='*60}")
    print("SMALL MODEL TEST RESULTS")
    print("=" * 60)
    print(f"  TypeAcc : {avg_type_acc:.4f}  ({avg_type_acc*100:.2f}%)")
    print(f"  LocR2   : {avg_loc_r2:.4f}")
    print(f"  Saved   : {result_path}")
    print("=" * 60)

    # Comparison table
    print("\n COMPARISON TABLE")
    print(" " + "-"*45)
    print(f" {'Model':<12} {'TypeAcc':>10} {'LocR2':>10}")
    print(" " + "-"*45)
    models_to_compare = [
        ("Teacher",  f"{args.FAN}_result.json"),
        ("Student",  f"{args.FAN}_student_result.json"),
        ("Small",    f"{args.FAN}_small_result.json"),
    ]
    for name, fname in models_to_compare:
        try:
            r = json.load(open(os.path.join(model_dir, fname)))
            print(f" {name:<12} {r['avg_class_acc']:>10.4f} {r['avg_loc_acc']:>10.4f}")
        except:
            pass
    print(" " + "-"*45)

    return model


if __name__ == "__main__":
    train_small()
