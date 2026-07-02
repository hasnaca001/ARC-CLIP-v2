"""Train ARC-CLIP v2 with symmetric InfoNCE on generated (demo set, program) pairs.

Usage:
    python train.py --steps 20000 --batch 256 --seed 0
Run for each seed in config.SEEDS to enable mean +/- std reporting.
"""
import argparse, math, time
import torch
from torch.utils.data import DataLoader
import config
from data import load_grid_pools, ContrastivePairs, collate
from model import ARCCLIP

def lr_at(step, steps, base):
    if step < config.WARMUP_STEPS:
        return base * step / max(1, config.WARMUP_STEPS)
    t = (step - config.WARMUP_STEPS) / max(1, steps - config.WARMUP_STEPS)
    return base * 0.5 * (1 + math.cos(math.pi * t))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=config.STEPS)
    ap.add_argument("--batch", type=int, default=config.BATCH_SIZE)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_pool, _, _ = load_grid_pools(seed=0)  # grid split fixed across seeds
    ds = ContrastivePairs(train_pool, seed=args.seed)
    dl = DataLoader(ds, batch_size=args.batch, num_workers=args.workers,
                    collate_fn=collate, pin_memory=(device == "cuda"))

    model = ARCCLIP().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=config.LR,
                            weight_decay=config.WEIGHT_DECAY)
    scaler = torch.amp.GradScaler(enabled=(device == "cuda"))

    model.train()
    t0, it = time.time(), iter(dl)
    for step in range(1, args.steps + 1):
        demos, progs, keys = next(it)
        demos, progs = demos.to(device), progs.to(device)
        for g in opt.param_groups:
            g["lr"] = lr_at(step, args.steps, config.LR)
        with torch.amp.autocast(device_type=device, enabled=(device == "cuda")):
            v, p = model(demos, progs)
            loss = model.loss(v, p, keys)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update()
        if step % 100 == 0 or step == 1:
            print(f"step {step:6d}  loss {loss.item():.4f}  "
                  f"temp {model.log_temp.exp().item():.3f}  "
                  f"{(time.time()-t0)/step:.2f}s/step", flush=True)

    out = args.out or f"seed{args.seed}_{config.CKPT}"
    torch.save({"model": model.state_dict(), "seed": args.seed,
                "steps": args.steps}, out)
    print("saved ->", out)

if __name__ == "__main__":
    main()
