"""Part B evaluation — verified solving, budget-matched.

Two testbeds:
  1. synthetic held-out tasks: demos from unseen ARC grids + a fresh program
     (ground-truth test output available => exact test accuracy)
  2. real ARC-AGI tasks (training and/or evaluation sets): success requires
     (a) a program fitting all demos, and (b) correct prediction on the test
     output. Only the subset of ARC whose rule lies inside the DSL closure is
     solvable; the scientific comparison is guided vs blind vs random AT EQUAL
     EXECUTION BUDGET on the same space.

Outputs a CSV with per-task executions used, enabling solve-rate-vs-budget
curves for the paper.

Usage:
    python eval_solver.py --ckpt seed0_arc_clip_v2.pt --synthetic 100 --arc training --arc-n 400
"""
import argparse, csv, json, os, random
import numpy as np
import torch
import config
from data import load_grid_pools, make_pair
from primitives import apply_program
from model import ARCCLIP
from solver import guided_solve, blind_solve, random_solve, predict_test

def load_arc_tasks(split, n, seed=0):
    d = config.ARC_TRAIN_DIR if split == "training" else config.ARC_EVAL_DIR
    files = sorted(os.listdir(d))
    random.Random(seed).shuffle(files)
    tasks = []
    for fn in files[:n]:
        with open(os.path.join(d, fn)) as f:
            t = json.load(f)
        pairs = [(np.array(p["input"]), np.array(p["output"])) for p in t["train"]]
        test = (np.array(t["test"][0]["input"]), np.array(t["test"][0]["output"]))
        if all(i.shape[0] <= 30 and i.shape[1] <= 30 for i, _ in pairs):
            tasks.append((fn, pairs, test))
    return tasks

def run_suite(model, device, tasks, budget, writer, testbed):
    stats = {m: {"demo_fit": 0, "test_ok": 0, "execs": []} for m in
             ("guided", "blind", "random")}
    for name, pairs, (tin, tout) in tasks:
        for method in stats:
            if method == "guided":
                prog, used = guided_solve(model, device, pairs, budget=budget)
            elif method == "blind":
                prog, used = blind_solve(pairs, budget=budget)
            else:
                prog, used = random_solve(pairs, budget=budget)
            fit = prog is not None
            pred = predict_test(prog, tin)
            ok = fit and pred is not None and pred.shape == tout.shape \
                 and np.array_equal(pred, tout)
            stats[method]["demo_fit"] += fit
            stats[method]["test_ok"] += ok
            stats[method]["execs"].append(used)
            writer.writerow([testbed, name, method, int(fit), int(ok), used])
    n = len(tasks)
    print(f"\n== {testbed}  (n={n}, budget={budget}) ==")
    print(f"{'method':>8} | {'demo-fit':>9} | {'test-correct':>12} | {'mean execs':>10}")
    for m, s in stats.items():
        print(f"{m:>8} | {s['demo_fit']/n:9.3f} | {s['test_ok']/n:12.3f} | "
              f"{np.mean(s['execs']):10.1f}")
    return stats

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--budget", type=int, default=config.SOLVER_BUDGET)
    ap.add_argument("--synthetic", type=int, default=100)
    ap.add_argument("--arc", choices=["training", "evaluation", "none"],
                    default="training")
    ap.add_argument("--arc-n", type=int, default=100)
    ap.add_argument("--csv", default="solver_results.csv")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = ARCCLIP().to(device)
    model.load_state_dict(torch.load(args.ckpt, map_location=device)["model"])

    f = open(args.csv, "w", newline="")
    writer = csv.writer(f)
    writer.writerow(["testbed", "task", "method", "demo_fit", "test_correct",
                     "executions"])

    # 1. synthetic held-out tasks (grids from unseen ARC tasks, fresh programs)
    _, hold_pool, _ = load_grid_pools(seed=0)
    rng = random.Random(123)
    synth = []
    for i in range(args.synthetic):
        pairs, prog = make_pair(hold_pool, rng, k=config.DEMOS_PER_TASK + 1)
        synth.append((f"synth_{i}", pairs[:-1], pairs[-1]))  # last pair = test
    run_suite(model, device, synth, args.budget, writer, "synthetic-holdout")

    # 2. real ARC tasks
    if args.arc != "none":
        arc = load_arc_tasks(args.arc, args.arc_n)
        run_suite(model, device, arc, args.budget, writer, f"ARC-{args.arc}")

    f.close()
    print(f"\nper-task results -> {args.csv} (use for budget curves)")

if __name__ == "__main__":
    main()
