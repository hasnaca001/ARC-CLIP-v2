"""Part B — ARC-Solver: embedding-guided program synthesis.

Guided search: beam search over the compositional DSL space. Partial programs
are scored by cosine similarity between phi_p(program) and phi_v(demos); the
top-B are executed on the demonstrations (each execution counts against the
budget). A program that reproduces ALL demos is applied to the test input.

Baselines (budget-matched, same primitive space, same verifier):
  * blind BFS   — canonical enumeration order, depth 1 then 2 then 3
  * random      — uniform samples from the depth<=3 program space

The claim measured: verified solutions found per program execution.
"""
import itertools, random
import numpy as np
import torch
import config
from primitives import ALL_OPS, apply_program
from encoding import demo_set_tensor, programs_to_batch

def fits_all_demos(program, pairs, counter):
    """Execute a candidate on all demo pairs; count one budget unit."""
    counter[0] += 1
    for inp, out in pairs:
        o = apply_program(inp, program)
        if o is None or o.shape != out.shape or not np.array_equal(o, out):
            return False
    return True

# ---------------- guided beam search ----------------

@torch.no_grad()
def guided_solve(model, device, pairs, budget=config.SOLVER_BUDGET,
                 beam=config.BEAM_WIDTH, max_depth=config.MAX_PROGRAM_DEPTH):
    model.eval()
    demos = demo_set_tensor(pairs).unsqueeze(0).to(device)
    v = model.phi_v(demos)                              # (1, d)
    counter = [0]
    prefixes = [()]                                     # start: empty program
    for depth in range(1, max_depth + 1):
        cands = [pref + (op,) for pref in prefixes for op in ALL_OPS]
        # score every candidate with the program encoder (cheap, batched)
        sims = []
        toks = programs_to_batch(cands).to(device)
        for i in range(0, len(cands), 1024):
            p = model.phi_p(toks[i:i+1024])
            sims.append((v @ p.t()).squeeze(0))
        sims = torch.cat(sims).cpu().numpy()
        order = np.argsort(-sims)
        # execute in score order up to this depth's budget allocation;
        # the top-`beam` highest-scored failures become next-depth prefixes
        alloc = budget * depth // max_depth  # cumulative allocation
        kept = []
        for gi in order:
            if counter[0] >= min(alloc, budget):
                break
            if fits_all_demos(cands[gi], pairs, counter):
                return cands[gi], counter[0]
            if len(kept) < beam:
                kept.append(cands[gi])
        if not kept:
            return None, counter[0]
        prefixes = kept
    return None, counter[0]

# ---------------- baselines ----------------

def blind_solve(pairs, budget=config.SOLVER_BUDGET,
                max_depth=config.MAX_PROGRAM_DEPTH):
    counter = [0]
    for depth in range(1, max_depth + 1):
        for prog in itertools.product(ALL_OPS, repeat=depth):
            if counter[0] >= budget:
                return None, counter[0]
            if fits_all_demos(prog, pairs, counter):
                return prog, counter[0]
    return None, counter[0]

def random_solve(pairs, budget=config.SOLVER_BUDGET,
                 max_depth=config.MAX_PROGRAM_DEPTH, seed=0):
    rng = random.Random(seed)
    counter, seen = [0], set()
    while counter[0] < budget:
        depth = rng.randint(1, max_depth)
        prog = tuple(ALL_OPS[rng.randrange(len(ALL_OPS))] for _ in range(depth))
        if prog in seen:
            continue
        seen.add(prog)
        if fits_all_demos(prog, pairs, counter):
            return prog, counter[0]
    return None, counter[0]

def predict_test(program, test_input):
    return apply_program(test_input, program) if program is not None else None
