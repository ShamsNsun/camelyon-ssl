"""
Setup (a): supervised ResNet-50 from scratch.  (With --pretrained it becomes setup (d).)

Model selection uses ONLY the val split (hospital 1). The in-distribution test (id_val)
and the unseen-hospital test (hospital 2) are evaluated once, at the end, on the best
checkpoint.

Examples:
  # quick smoke test (a few minutes)
  python src/train_supervised.py --root /content/data --epochs 1 --max_steps 50 --eval_limit 2000

  # real run
  python src/train_supervised.py --root /content/data --label_frac 1.0 --seed 0
  python src/train_supervised.py --root /content/data --label_frac 0.1 --seed 0
"""
import os
import sys
import csv
import json
import time
import random
import argparse

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import load_dataset, build_loaders            # noqa: E402
from models import build_resnet50                       # noqa: E402
from evaluate import evaluate_splits, performance_drop  # noqa: E402

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data")
    ap.add_argument("--label_frac", type=float, default=1.0, choices=[1.0, 0.1])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--momentum", type=float, default=0.9)
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--pretrained", action="store_true", help="ImageNet init = setup (d)")
    ap.add_argument("--ckpt_dir", default="checkpoints")
    ap.add_argument("--results", default=os.path.join(REPO, "results", "results.csv"))
    ap.add_argument("--max_steps", type=int, default=None, help="cap steps/epoch (smoke test)")
    ap.add_argument("--eval_limit", type=int, default=None, help="cap eval images (smoke test)")
    return ap.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    setup = "d" if args.pretrained else "a"
    run = f"setup{setup}_lf{int(args.label_frac * 100)}_seed{args.seed}"
    run_dir = os.path.join(args.ckpt_dir, run)
    os.makedirs(run_dir, exist_ok=True)
    print(f"Run {run} on {device}")

    dataset = load_dataset(args.root)
    loaders = build_loaders(dataset, label_frac=args.label_frac, batch_size=args.batch_size,
                            num_workers=args.num_workers, eval_limit=args.eval_limit)
    print("sizes:", {k: len(v.dataset) for k, v in loaders.items()})

    model = build_resnet50(pretrained=args.pretrained).to(device).to(memory_format=torch.channels_last)
    opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=args.momentum,
                          weight_decay=args.wd, nesterov=True)
    steps_per_epoch = len(loaders["train"]) if args.max_steps is None else min(args.max_steps, len(loaders["train"]))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * steps_per_epoch,
                                                pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    loss_fn = nn.CrossEntropyLoss()

    best_auroc, best_epoch, history = -1.0, -1, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, total, n = time.time(), 0.0, 0
        for step, (x, y, _) in enumerate(loaders["train"]):
            if step >= steps_per_epoch:
                break
            x = x.to(device, non_blocking=True).to(memory_format=torch.channels_last)
            y = y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                loss = loss_fn(model(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item() * len(y)
            n += len(y)
            if step % 100 == 0:
                print(f"  epoch {epoch} step {step}/{steps_per_epoch} loss {loss.item():.4f}", flush=True)

        val = evaluate_splits(model, loaders, device, splits=("val",))["val"]
        rec = {"epoch": epoch, "train_loss": total / max(n, 1), "val_auroc": val["auroc"],
               "val_acc": val["acc"], "minutes": (time.time() - t0) / 60}
        history.append(rec)
        print(json.dumps(rec), flush=True)
        if val["auroc"] > best_auroc:
            best_auroc, best_epoch = val["auroc"], epoch
            torch.save(model.state_dict(), os.path.join(run_dir, "best.pt"))

    # Final test: best checkpoint (chosen on hospital 1) on ID and unseen hospital.
    model.load_state_dict(torch.load(os.path.join(run_dir, "best.pt"), map_location=device))
    m = evaluate_splits(model, loaders, device, splits=("id", "ood"))
    drop = performance_drop(m["id"], m["ood"])
    row = {
        "setup": setup, "label_frac": args.label_frac, "seed": args.seed,
        "epochs": args.epochs, "best_epoch": best_epoch, "val_auroc": round(best_auroc, 4),
        "id_auroc": round(m["id"]["auroc"], 4), "id_acc": round(m["id"]["acc"], 4),
        "id_ece": round(m["id"]["ece"], 4),
        "ood_auroc": round(m["ood"]["auroc"], 4), "ood_acc": round(m["ood"]["acc"], 4),
        "ood_ece": round(m["ood"]["ece"], 4),
        "auroc_drop": round(drop["auroc_drop"], 4), "acc_drop": round(drop["acc_drop"], 4),
        "smoke_test": bool(args.max_steps or args.eval_limit),
        "time": time.strftime("%Y-%m-%d %H:%M"),
    }
    with open(os.path.join(run_dir, "metrics.json"), "w") as f:
        json.dump({"final": row, "history": history, "args": vars(args)}, f, indent=2)

    os.makedirs(os.path.dirname(os.path.abspath(args.results)), exist_ok=True)
    new = not os.path.exists(args.results)
    with open(args.results, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)
    print("RESULT", json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
