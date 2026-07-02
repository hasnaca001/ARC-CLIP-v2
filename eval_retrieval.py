"""Part A evaluation — cross-modal retrieval on held-out data.

For each query: a demo set built from HELD-OUT ARC grids with a freshly
sampled program. Gallery: the true program + (GALLERY-1) distractor programs.
Reports R@1/5/10/20, MRR, median rank, and verified@10 (a retrieval counts as
verified if an executed top-10 program reproduces the query demos exactly).

Controls: untrained model (random init) and random ranking.

Usage:
    python eval_retrieval.py --ckpt seed0_arc_clip_v2.pt [--pool eval]
"""
import argparse, random
import numpy as np
import torch
import config
from data import load_grid_pools, make_pair
from encoding import demo_set_tensor, programs_to_batch
from primitives import sample_program, apply_program
from model import ARCCLIP

@torch.no_grad()
def rank_metrics(model, device, pool, n_queries, gallery_size, seed=0):
    rng = random.Random(seed)
    model.eval()
    ranks, verified = [], 0
    for q in range(n_queries):
        pairs, true_prog = make_pair(pool, rng)
        # build gallery of distinct distractor programs
        gallery = [true_prog]
        seen = {true_prog}
        grids = [p[0] for p in pairs]
        while len(gallery) < gallery_size:
            pr, _ = sample_program(rng, grids, config.MAX_PROGRAM_DEPTH)
            if pr is not None and pr not in seen:
                gallery.append(pr); seen.add(pr)
        demos = demo_set_tensor(pairs).unsqueeze(0).to(device)
        v = model.phi_v(demos)                                   # (1, d)
        p = []
        toks = programs_to_batch(gallery).to(device)
        for i in range(0, len(gallery), 512):
            p.append(model.phi_p(toks[i:i+512]))
        p = torch.cat(p)                                         # (G, d)
        sims = (v @ p.t()).squeeze(0).cpu().numpy()
        order = np.argsort(-sims)
        rank = int(np.where(order == 0)[0][0]) + 1               # true prog idx 0
        ranks.append(rank)
        # verified@10: any top-10 program functionally reproduces the demos
        for gi in order[:10]:
            ok = all((o := apply_program(i_, gallery[gi])) is not None
                     and o.shape == t.shape and np.array_equal(o, t)
                     for i_, t in pairs)
            if ok:
                verified += 1
                break
    ranks = np.array(ranks)
    return {
        "R@1":  float((ranks <= 1).mean()),
        "R@5":  float((ranks <= 5).mean()),
        "R@10": float((ranks <= 10).mean()),
        "R@20": float((ranks <= 20).mean()),
        "MRR":  float((1.0 / ranks).mean()),
        "median_rank": float(np.median(ranks)),
        "verified@10": verified / n_queries,
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--queries", type=int, default=config.RETRIEVAL_QUERIES)
    ap.add_argument("--gallery", type=int, default=config.RETRIEVAL_GALLERY)
    ap.add_argument("--pool", choices=["holdout", "eval"], default="holdout",
                    help="holdout = unseen ARC-training tasks; eval = ARC evaluation set grids")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    _, hold_pool, eval_pool = load_grid_pools(seed=0)
    pool = eval_pool if (args.pool == "eval" and eval_pool) else hold_pool

    trained = ARCCLIP().to(device)
    trained.load_state_dict(torch.load(args.ckpt, map_location=device)["model"])
    untrained = ARCCLIP().to(device)  # random init control

    for name, m in [("ARC-CLIP (trained)", trained), ("untrained control", untrained)]:
        r = rank_metrics(m, device, pool, args.queries, args.gallery)
        print(f"\n{name}  [gallery={args.gallery}, queries={args.queries}, pool={args.pool}]")
        for k, val in r.items():
            print(f"  {k:>12}: {val:.4f}" if isinstance(val, float) else f"  {k}: {val}")
    exp = {"R@1": 1/args.gallery, "R@5": 5/args.gallery,
           "R@10": 10/args.gallery, "R@20": 20/args.gallery,
           "median_rank": args.gallery/2}
    print("\nrandom-ranking expectation:", {k: round(v, 4) for k, v in exp.items()})

if __name__ == "__main__":
    main()
