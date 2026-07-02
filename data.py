"""Data assembly for ARC-CLIP v2.

Grid sources come from real ARC-AGI grids; training tasks are generated
on the fly by sampling a random program from the compositional DSL space
and applying it to real ARC input grids. Held-out evaluation uses grids
from ARC tasks never seen in training AND freshly sampled programs, so
every evaluation pair is novel.
"""
import json, os, random
import numpy as np
import torch
from torch.utils.data import Dataset
from config import (ARC_TRAIN_DIR, ARC_EVAL_DIR, HOLDOUT_FRACTION,
                    DEMOS_PER_TASK, MAX_PROGRAM_DEPTH, CANVAS)
from primitives import sample_program
from encoding import demo_set_tensor, program_to_ids

def _load_grids_from_dir(d):
    grids, tasks = [], sorted(os.listdir(d))
    for fn in tasks:
        with open(os.path.join(d, fn)) as f:
            t = json.load(f)
        gs = []
        for split in ("train", "test"):
            for pair in t.get(split, []):
                for key in ("input", "output"):
                    g = np.array(pair[key], dtype=np.int64)
                    if g.ndim == 2 and 1 <= g.shape[0] <= CANVAS and 1 <= g.shape[1] <= CANVAS:
                        gs.append(g)
        grids.append((fn, gs))
    return grids  # list of (task_file, [grids])

def load_grid_pools(seed=0):
    """Split ARC *training* tasks into train/held-out grid pools; the ARC
    *evaluation* set provides a second, fully disjoint held-out pool."""
    per_task = _load_grids_from_dir(ARC_TRAIN_DIR)
    rng = random.Random(seed)
    rng.shuffle(per_task)
    n_hold = int(len(per_task) * HOLDOUT_FRACTION)
    hold, train = per_task[:n_hold], per_task[n_hold:]
    train_pool = [g for _, gs in train for g in gs]
    hold_pool = [g for _, gs in hold for g in gs]
    eval_pool = [g for _, gs in _load_grids_from_dir(ARC_EVAL_DIR) for g in gs] \
        if os.path.isdir(ARC_EVAL_DIR) else []
    return train_pool, hold_pool, eval_pool

def make_pair(pool, rng, k=DEMOS_PER_TASK, max_depth=MAX_PROGRAM_DEPTH):
    """One (demo set, program) pair: k real grids + a random valid program."""
    while True:
        grids = [pool[rng.randrange(len(pool))] for _ in range(k)]
        prog, outs = sample_program(rng, grids, max_depth)
        if prog is not None:
            return list(zip(grids, outs)), prog

class ContrastivePairs(Dataset):
    """Virtually infinite dataset of on-the-fly generated pairs."""
    def __init__(self, pool, seed=0, length=10**7):
        self.pool, self.seed, self.length = pool, seed, length
    def __len__(self): return self.length
    def __getitem__(self, idx):
        rng = random.Random(self.seed * 10_000_019 + idx)
        pairs, prog = make_pair(self.pool, rng)
        return demo_set_tensor(pairs), program_to_ids(prog), str(prog)

def collate(batch):
    demos = torch.stack([b[0] for b in batch])        # (B, k, 22, 30, 30)
    progs = torch.stack([b[1] for b in batch])        # (B, T)
    keys = [b[2] for b in batch]
    return demos, progs, keys

if __name__ == "__main__":
    tr, ho, ev = load_grid_pools()
    print(f"grid pools -> train: {len(tr)}  held-out: {len(ho)}  arc-eval: {len(ev)}")
    rng = random.Random(0)
    pairs, prog = make_pair(tr, rng)
    print("sample program:", prog)
    print("demo tensor:", demo_set_tensor(pairs).shape)
