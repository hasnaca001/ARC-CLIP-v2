"""Tensor encoding of demo sets and tokenization of DSL programs."""
import numpy as np
import torch
from config import CANVAS, NUM_COLORS, MAX_TOKENS
from primitives import GEOMETRY

# ----------------- grids -----------------

def grid_to_tensor(g: np.ndarray) -> np.ndarray:
    """(NUM_COLORS+1, CANVAS, CANVAS): one-hot colors + validity mask."""
    g = g[:CANVAS, :CANVAS]
    t = np.zeros((NUM_COLORS + 1, CANVAS, CANVAS), dtype=np.float32)
    h, w = g.shape
    for c in range(NUM_COLORS):
        t[c, :h, :w] = (g == c)
    t[NUM_COLORS, :h, :w] = 1.0
    return t

def demo_pair_tensor(inp, out) -> np.ndarray:
    """(2*(NUM_COLORS+1), CANVAS, CANVAS) stacked input/output pair."""
    return np.concatenate([grid_to_tensor(inp), grid_to_tensor(out)], axis=0)

def demo_set_tensor(pairs) -> torch.Tensor:
    """(k, 22, 30, 30) for a set of k demonstration pairs."""
    return torch.from_numpy(np.stack([demo_pair_tensor(i, o) for i, o in pairs]))

# ----------------- programs -----------------

PAD, BOS, EOS, SEP = "<pad>", "<bos>", "<eos>", "<sep>"
VOCAB = [PAD, BOS, EOS, SEP] + list(GEOMETRY) + ["replace"] + [str(d) for d in range(10)]
TOK2ID = {t: i for i, t in enumerate(VOCAB)}
VOCAB_SIZE = len(VOCAB)

def program_to_ids(program) -> torch.Tensor:
    toks = [BOS]
    for op in program:
        toks.append(op[0])
        for a in op[1:]:
            toks.append(str(a))
        toks.append(SEP)
    toks[-1] = EOS
    ids = [TOK2ID[t] for t in toks][:MAX_TOKENS]
    ids += [TOK2ID[PAD]] * (MAX_TOKENS - len(ids))
    return torch.tensor(ids, dtype=torch.long)

def programs_to_batch(programs) -> torch.Tensor:
    return torch.stack([program_to_ids(p) for p in programs])

if __name__ == "__main__":
    print("vocab:", VOCAB_SIZE)
    p = (("rot90",), ("replace", 3, 7))
    print(program_to_ids(p).tolist())
