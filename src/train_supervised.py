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
import os  # paths and folders
import sys  # lets us add the src/ folder to Python's import path
import csv  # writing the results table
import json  # saving metrics and printing them
import time  # timing epochs and stamping results
import random  # Python's random generator (seeded for reproducibility)
import argparse  # command-line options

import numpy as np  # NumPy's random generator (also seeded)
import torch  # PyTorch
import torch.nn as nn  # loss function

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # so "import data" finds src/data.py
from data import load_dataset, build_loaders            # noqa: E402  shared data code
from models import build_resnet50                       # noqa: E402  shared model code
from evaluate import evaluate_splits, performance_drop  # noqa: E402  shared metric code

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")  # the repository's root folder


def set_seed(seed):
    # Fix every random generator so a run with the same seed starts the same way
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # CPU weights init, data shuffling
    torch.cuda.manual_seed_all(seed)  # GPU random numbers


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data")  # dataset folder
    ap.add_argument("--label_frac", type=float, default=1.0, choices=[1.0, 0.1])  # 100% or 10% of labels
    ap.add_argument("--seed", type=int, default=0)  # random seed (we run 0, 1, 2)
    ap.add_argument("--epochs", type=int, default=10)  # passes over the training set
    ap.add_argument("--batch_size", type=int, default=128)  # images per training step
    ap.add_argument("--lr", type=float, default=0.01)  # peak learning rate
    ap.add_argument("--wd", type=float, default=1e-4)  # weight decay (L2 regularization)
    ap.add_argument("--momentum", type=float, default=0.9)  # SGD momentum
    ap.add_argument("--num_workers", type=int, default=2)  # background image-loading processes
    ap.add_argument("--pretrained", action="store_true", help="ImageNet init = setup (d)")  # off = setup (a)
    ap.add_argument("--ckpt_dir", default="checkpoints")  # where model weights are saved
    ap.add_argument("--results", default=os.path.join(REPO, "results", "results.csv"))  # results table
    ap.add_argument("--max_steps", type=int, default=None, help="cap steps/epoch (smoke test)")
    ap.add_argument("--eval_limit", type=int, default=None, help="cap eval images (smoke test)")
    return ap.parse_args()


def main():
    args = parse_args()  # read the options
    set_seed(args.seed)  # make the run reproducible
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # use the GPU if there is one
    setup = "d" if args.pretrained else "a"  # name of the setup for the results table
    run = f"setup{setup}_lf{int(args.label_frac * 100)}_seed{args.seed}"  # e.g. "setupa_lf100_seed0"
    run_dir = os.path.join(args.ckpt_dir, run)  # this run's folder for checkpoint + metrics
    os.makedirs(run_dir, exist_ok=True)
    print(f"Run {run} on {device}")

    dataset = load_dataset(args.root)  # open Camelyon17-WILDS
    # Build the 4 loaders: train (our subset), val (hospital 1), id (training hospitals), ood (hospital 2)
    loaders = build_loaders(dataset, label_frac=args.label_frac, batch_size=args.batch_size,
                            num_workers=args.num_workers, eval_limit=args.eval_limit)
    print("sizes:", {k: len(v.dataset) for k, v in loaders.items()})  # how many images in each

    # Create the ResNet-50, move it to the GPU, use channels_last memory layout (faster with mixed precision)
    model = build_resnet50(pretrained=args.pretrained).to(device).to(memory_format=torch.channels_last)
    # Optimizer: SGD with Nesterov momentum and weight decay
    opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=args.momentum,
                          weight_decay=args.wd, nesterov=True)
    # Steps per epoch = number of training batches (or fewer in a smoke test)
    steps_per_epoch = len(loaders["train"]) if args.max_steps is None else min(args.max_steps, len(loaders["train"]))
    # Learning-rate schedule: warm up over the first 10% of steps, then slowly decrease to ~0
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * steps_per_epoch,
                                                pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")  # keeps float16 gradients from underflowing
    loss_fn = nn.CrossEntropyLoss()  # standard classification loss for normal vs tumor

    best_auroc, best_epoch, history = -1.0, -1, []  # track the best validation score and per-epoch log
    for epoch in range(1, args.epochs + 1):  # loop over epochs
        model.train()  # training mode: BatchNorm updates its statistics
        t0, total, n = time.time(), 0.0, 0  # start time, summed loss, images seen
        for step, (x, y, _) in enumerate(loaders["train"]):  # loop over training batches
            if step >= steps_per_epoch:  # stop early in a smoke test
                break
            x = x.to(device, non_blocking=True).to(memory_format=torch.channels_last)  # images to GPU
            y = y.to(device, non_blocking=True)  # labels to GPU
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):  # mixed precision
                loss = loss_fn(model(x), y)  # forward pass + loss
            opt.zero_grad(set_to_none=True)  # clear gradients from the previous step
            scaler.scale(loss).backward()  # backward pass: compute gradients (scaled for float16)
            scaler.step(opt)  # update the weights
            scaler.update()  # adjust the gradient scale for the next step
            sched.step()  # move the learning rate along its schedule
            total += loss.item() * len(y)  # add this batch's loss (times batch size)
            n += len(y)  # count images
            if step % 100 == 0:  # print progress every 100 steps
                print(f"  epoch {epoch} step {step}/{steps_per_epoch} loss {loss.item():.4f}", flush=True)

        # After each epoch: evaluate on hospital 1 (val) ONLY - never on the test sets
        val = evaluate_splits(model, loaders, device, splits=("val",))["val"]
        rec = {"epoch": epoch, "train_loss": total / max(n, 1), "val_auroc": val["auroc"],
               "val_acc": val["acc"], "minutes": (time.time() - t0) / 60}  # this epoch's summary
        history.append(rec)  # keep it for metrics.json
        print(json.dumps(rec), flush=True)
        if val["auroc"] > best_auroc:  # new best validation AUROC?
            best_auroc, best_epoch = val["auroc"], epoch  # remember it
            torch.save(model.state_dict(), os.path.join(run_dir, "best.pt"))  # save these weights

    # Final test: best checkpoint (chosen on hospital 1) on ID and unseen hospital.
    model.load_state_dict(torch.load(os.path.join(run_dir, "best.pt"), map_location=device))  # reload best
    m = evaluate_splits(model, loaders, device, splits=("id", "ood"))  # test once on both test sets
    drop = performance_drop(m["id"], m["ood"])  # main metric: ID minus OOD
    row = {  # one line of the results table
        "setup": setup, "label_frac": args.label_frac, "seed": args.seed,
        "epochs": args.epochs, "best_epoch": best_epoch, "val_auroc": round(best_auroc, 4),
        "id_auroc": round(m["id"]["auroc"], 4), "id_acc": round(m["id"]["acc"], 4),
        "id_ece": round(m["id"]["ece"], 4),
        "ood_auroc": round(m["ood"]["auroc"], 4), "ood_acc": round(m["ood"]["acc"], 4),
        "ood_ece": round(m["ood"]["ece"], 4),
        "auroc_drop": round(drop["auroc_drop"], 4), "acc_drop": round(drop["acc_drop"], 4),
        "smoke_test": bool(args.max_steps or args.eval_limit),  # True = quick test, don't report it
        "time": time.strftime("%Y-%m-%d %H:%M"),
    }
    with open(os.path.join(run_dir, "metrics.json"), "w") as f:  # full record of this run
        json.dump({"final": row, "history": history, "args": vars(args)}, f, indent=2)

    os.makedirs(os.path.dirname(os.path.abspath(args.results)), exist_ok=True)  # make results/ folder
    new = not os.path.exists(args.results)  # first run? then we also write the header line
    with open(args.results, "a", newline="") as f:  # "a" = append, so earlier runs are kept
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)
    print("RESULT", json.dumps(row), flush=True)  # print the final numbers


if __name__ == "__main__":  # run main() only when this file is executed directly
    main()
