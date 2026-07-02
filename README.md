# ARC-CLIP v2 — Cross-Modal Contrastive Pretraining for Guided Program Synthesis on ARC-AGI

Objective 1 of the thesis, upgraded to journal standard. Two parts:

- **Part A — ARC-CLIP**: a dual-encoder contrastive model. φ_v (CNN + attention
  pooling) embeds a *set* of demonstration pairs; φ_p (Transformer) embeds a
  DSL program. Trained with symmetric InfoNCE (learnable temperature,
  functional-collision masking) on procedurally generated
  (demonstrations, program) pairs built from **real ARC grids** and a
  **compositional DSL space** of ~1.27M programs (108 instantiated primitives,
  depth ≤ 3).
- **Part B — ARC-Solver**: embedding-guided **program synthesis**. Beam search
  over the compositional space, candidates scored by cos(φ_p(π), φ_v(D)),
  verified by execution on the demonstrations, applied to the test input.
  Compared against **budget-matched** blind BFS and random search on the same
  space with the same verifier.

## Repository layout

| file | role |
|---|---|
| `config.py` | all hyperparameters and paths |
| `primitives.py` | DSL primitive registry, program application, sampling |
| `encoding.py` | grid → tensor, program → tokens |
| `data.py` | ARC grid pools, held-out split, on-the-fly pair generation |
| `model.py` | φ_v, φ_p, InfoNCE with collision masking |
| `train.py` | training (multi-seed) |
| `eval_retrieval.py` | **Part A** metrics: R@1/5/10/20, MRR, median rank, verified@10 |
| `solver.py` | **Part B**: guided beam search + blind BFS + random baselines |
| `eval_solver.py` | solve rates (demo-fit and test-correct), CSV for budget curves |

## Run on Kaggle (Internet ON, GPU T4)

```python
# Cell 1 — code
%cd /kaggle/working
!rm -rf ARC-CLIP-v2
!git clone https://github.com/hasnaca001/ARC-CLIP-v2.git
%cd ARC-CLIP-v2
```
```python
# Cell 2 — data (only ARC-AGI is needed)
!git clone -q --depth 1 https://github.com/fchollet/ARC-AGI.git
!python data.py
```
```python
# Cell 3 — train (repeat for --seed 0, 1, 2)
!python train.py --steps 20000 --batch 256 --seed 0
```
```python
# Cell 4 — Part A evaluation (held-out ARC-training grids + ARC-evaluation grids)
!python eval_retrieval.py --ckpt seed0_arc_clip_v2.pt --pool holdout
!python eval_retrieval.py --ckpt seed0_arc_clip_v2.pt --pool eval
```
```python
# Cell 5 — Part B evaluation (synthetic held-out + real ARC)
!python eval_solver.py --ckpt seed0_arc_clip_v2.pt --budget 1000 --synthetic 200 --arc training --arc-n 400
!python eval_solver.py --ckpt seed0_arc_clip_v2.pt --budget 1000 --arc evaluation --arc-n 400 --synthetic 0 --csv solver_eval_set.csv
```

## Results (fill after the three seed runs)

### Part A — retrieval, gallery = 500, held-out grids, novel programs (mean ± std over 3 seeds)

| model | R@1 | R@5 | R@10 | R@20 | MRR | median rank | verified@10 |
|---|---|---|---|---|---|---|---|
| ARC-CLIP (trained) | | | | | | | |
| untrained control  | | | | | | | |
| random expectation | 0.002 | 0.010 | 0.020 | 0.040 | – | 250 | – |

### Part B — verified solving, budget = 1000 executions (mean ± std over 3 seeds)

| testbed | method | demo-fit | test-correct | mean execs |
|---|---|---|---|---|
| synthetic held-out | guided | | | |
| synthetic held-out | blind BFS | | | |
| synthetic held-out | random | | | |
| ARC-AGI-1 training | guided | | | |
| ARC-AGI-1 training | blind BFS | | | |
| ARC-AGI-1 evaluation | guided | | | |
| ARC-AGI-1 evaluation | blind BFS | | | |

## Honest scope statement (keep in the paper)

Only ARC tasks whose ground-truth rule lies inside the depth-≤3 closure of the
primitive set are solvable by *any* of the three methods; the scientific claim
is therefore **relative efficiency**: verified solutions found per program
execution, guided vs blind vs random, on an identical space with an identical
verifier — plus absolute solve counts as secondary evidence.
