"""DSL primitive registry for ARC-CLIP v2.

Each primitive is a Grid -> Grid function on numpy int arrays (values 0..9).
A *program* is a tuple of instantiated ops, e.g.
    (("rot90",), ("replace", 3, 7))
applied left to right. Ops return None when invalid (e.g. odd-size half),
which invalidates the whole program on that grid.

The full instantiated op set has ~108 members; the depth<=3 program space has
~1.27M programs, which is the search space for guided synthesis (Part B).
"""
import numpy as np
import random
from config import CANVAS

Grid = np.ndarray

# ----------------- geometry -----------------

def rot90(g):  return np.rot90(g, 1)
def rot180(g): return np.rot90(g, 2)
def rot270(g): return np.rot90(g, 3)
def hmirror(g): return g[::-1, :]
def vmirror(g): return g[:, ::-1]
def dmirror(g): return g.T
def cmirror(g): return g[::-1, ::-1].T

def tophalf(g):    return g[: g.shape[0] // 2, :] if g.shape[0] >= 2 else None
def bottomhalf(g): return g[(g.shape[0] + 1) // 2 :, :] if g.shape[0] >= 2 else None
def lefthalf(g):   return g[:, : g.shape[1] // 2] if g.shape[1] >= 2 else None
def righthalf(g):  return g[:, (g.shape[1] + 1) // 2 :] if g.shape[1] >= 2 else None

def upscale2(g):
    if g.shape[0] * 2 > CANVAS or g.shape[1] * 2 > CANVAS: return None
    return np.kron(g, np.ones((2, 2), dtype=g.dtype))

def hupscale2(g):
    if g.shape[1] * 2 > CANVAS: return None
    return np.kron(g, np.ones((1, 2), dtype=g.dtype))

def vupscale2(g):
    if g.shape[0] * 2 > CANVAS: return None
    return np.kron(g, np.ones((2, 1), dtype=g.dtype))

def _gravity(g, axis, reverse):
    out = np.zeros_like(g)
    if axis == 0:  # columns
        for c in range(g.shape[1]):
            vals = g[:, c][g[:, c] != 0]
            if reverse: out[: len(vals), c] = vals
            else:       out[g.shape[0] - len(vals):, c] = vals
    else:          # rows
        for r in range(g.shape[0]):
            vals = g[r, :][g[r, :] != 0]
            if reverse: out[r, : len(vals)] = vals
            else:       out[r, g.shape[1] - len(vals):] = vals
    return out

def gravdown(g):  return _gravity(g, 0, False)
def gravup(g):    return _gravity(g, 0, True)
def gravright(g): return _gravity(g, 1, False)
def gravleft(g):  return _gravity(g, 1, True)

GEOMETRY = {
    "rot90": rot90, "rot180": rot180, "rot270": rot270,
    "hmirror": hmirror, "vmirror": vmirror, "dmirror": dmirror, "cmirror": cmirror,
    "tophalf": tophalf, "bottomhalf": bottomhalf, "lefthalf": lefthalf, "righthalf": righthalf,
    "upscale2": upscale2, "hupscale2": hupscale2, "vupscale2": vupscale2,
    "gravdown": gravdown, "gravup": gravup, "gravleft": gravleft, "gravright": gravright,
}

# ----------------- recoloring -----------------

def replace(g, a, b):
    out = g.copy()
    out[out == a] = b
    return out

def build_op_set():
    """All instantiated ops: 18 geometry + 90 replace(a,b) = 108."""
    ops = [(name,) for name in GEOMETRY]
    for a in range(10):
        for b in range(10):
            if a != b:
                ops.append(("replace", a, b))
    return ops

ALL_OPS = build_op_set()

def apply_op(g: Grid, op) -> Grid | None:
    if g is None: return None
    if op[0] == "replace":
        return replace(g, op[1], op[2])
    out = GEOMETRY[op[0]](g)
    if out is None or out.size == 0: return None
    if out.shape[0] > CANVAS or out.shape[1] > CANVAS: return None
    return np.ascontiguousarray(out)

def apply_program(g: Grid, program) -> Grid | None:
    for op in program:
        g = apply_op(g, op)
        if g is None: return None
    return g

def sample_program(rng: random.Random, grids, max_depth):
    """Sample a random program of depth 1..max_depth that is valid and
    non-identity on all `grids` (replace args biased to colors present)."""
    colors = sorted({int(c) for g in grids for c in np.unique(g)})
    for _ in range(60):  # rejection sampling
        depth = rng.randint(1, max_depth)
        prog = []
        for _ in range(depth):
            if rng.random() < 0.35 and colors:
                a = rng.choice(colors)
                b = rng.choice([c for c in range(10) if c != a])
                prog.append(("replace", a, b))
            else:
                prog.append((rng.choice(list(GEOMETRY)),))
        prog = tuple(prog)
        outs = [apply_program(g, prog) for g in grids]
        if any(o is None for o in outs): continue
        if all(o.shape == g.shape and np.array_equal(o, g) for o, g in zip(outs, grids)):
            continue  # identity-effect program: degenerate pair
        return prog, outs
    return None, None

def program_signature(program, grids):
    """Byte signature of the transformation's effect (for collision masking)."""
    parts = []
    for g in grids:
        o = apply_program(g, program)
        parts.append(b"X" if o is None else o.tobytes() + bytes(o.shape))
    return b"|".join(parts)

if __name__ == "__main__":
    rng = random.Random(0)
    g = np.array([[1, 2], [3, 0]])
    print("ops:", len(ALL_OPS))
    p, outs = sample_program(rng, [g], 3)
    print("sampled:", p)
    print(outs[0])
