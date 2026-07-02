"""Central configuration for ARC-CLIP v2 (Objective 1, Parts A and B)."""

# ---------------- data ----------------
CANVAS = 30            # ARC max grid side
NUM_COLORS = 10
DEMOS_PER_TASK = 3     # demonstration pairs per generated training task
MAX_PROGRAM_DEPTH = 3  # compositions of 1..3 primitives
ARC_TRAIN_DIR = "ARC-AGI/data/training"
ARC_EVAL_DIR = "ARC-AGI/data/evaluation"
HOLDOUT_FRACTION = 0.2  # fraction of ARC training tasks whose grids are held out

# ---------------- model ----------------
EMBED_DIM = 128        # shared embedding dimension d
VISION_CHANNELS = 64   # CNN width
PROG_D_MODEL = 128     # transformer width for program encoder
PROG_LAYERS = 2
PROG_HEADS = 4
MAX_TOKENS = 24        # max program token length (depth 3 fits easily)

# ---------------- training ----------------
BATCH_SIZE = 256
STEPS = 20000
LR = 3e-4
WEIGHT_DECAY = 1e-4
WARMUP_STEPS = 500
INIT_TEMPERATURE = 0.07
SEEDS = [0, 1, 2]      # multi-seed for mean +/- std reporting

# ---------------- evaluation ----------------
RETRIEVAL_GALLERY = 500   # distractor programs in retrieval gallery
RETRIEVAL_QUERIES = 200   # number of held-out query demo-sets
BEAM_WIDTH = 32           # beam width for guided synthesis
SOLVER_BUDGET = 1000      # max program executions per task (budget-matched)
CKPT = "arc_clip_v2.pt"
