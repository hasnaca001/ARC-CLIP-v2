"""ARC-CLIP v2 dual-encoder model.

phi_v : demo-set encoder — per-pair CNN + attention pooling over the k demos
phi_p : program encoder  — Transformer encoder over DSL token sequence
Trained with symmetric InfoNCE and functional-collision masking.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from config import (EMBED_DIM, VISION_CHANNELS, PROG_D_MODEL, PROG_LAYERS,
                    PROG_HEADS, MAX_TOKENS, INIT_TEMPERATURE, NUM_COLORS)
from encoding import VOCAB_SIZE, TOK2ID, PAD

IN_CH = 2 * (NUM_COLORS + 1)  # 22

class VisionEncoder(nn.Module):
    def __init__(self, dim=EMBED_DIM, ch=VISION_CHANNELS):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(IN_CH, ch, 3, padding=1), nn.GELU(),
            nn.Conv2d(ch, ch, 3, padding=1), nn.GELU(),
            nn.MaxPool2d(2),                       # 15x15
            nn.Conv2d(ch, 2 * ch, 3, padding=1), nn.GELU(),
            nn.Conv2d(2 * ch, 2 * ch, 3, padding=1), nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.proj = nn.Linear(2 * ch, dim)
        self.attn = nn.Linear(dim, 1)              # attention pooling over demos

    def forward(self, demos):                      # (B, k, 22, 30, 30)
        B, k = demos.shape[:2]
        x = self.net(demos.flatten(0, 1)).flatten(1)   # (B*k, 2ch)
        x = self.proj(x).view(B, k, -1)                # (B, k, d)
        w = self.attn(x).softmax(dim=1)                # (B, k, 1)
        v = (w * x).sum(dim=1)                         # (B, d)
        return F.normalize(v, dim=-1)

class ProgramEncoder(nn.Module):
    def __init__(self, dim=EMBED_DIM):
        super().__init__()
        self.emb = nn.Embedding(VOCAB_SIZE, PROG_D_MODEL, padding_idx=TOK2ID[PAD])
        self.pos = nn.Parameter(torch.randn(1, MAX_TOKENS, PROG_D_MODEL) * 0.02)
        layer = nn.TransformerEncoderLayer(PROG_D_MODEL, PROG_HEADS,
                                           4 * PROG_D_MODEL, batch_first=True,
                                           norm_first=True, dropout=0.1)
        self.enc = nn.TransformerEncoder(layer, PROG_LAYERS)
        self.proj = nn.Linear(PROG_D_MODEL, dim)

    def forward(self, ids):                        # (B, T)
        mask = ids.eq(TOK2ID[PAD])
        x = self.emb(ids) + self.pos[:, : ids.shape[1]]
        x = self.enc(x, src_key_padding_mask=mask)
        keep = (~mask).unsqueeze(-1).float()
        x = (x * keep).sum(1) / keep.sum(1).clamp(min=1)
        return F.normalize(self.proj(x), dim=-1)

class ARCCLIP(nn.Module):
    def __init__(self):
        super().__init__()
        self.phi_v = VisionEncoder()
        self.phi_p = ProgramEncoder()
        self.log_temp = nn.Parameter(torch.tensor(math.log(1 / INIT_TEMPERATURE)))

    def forward(self, demos, prog_ids):
        return self.phi_v(demos), self.phi_p(prog_ids)

    def loss(self, v, p, keys=None):
        """Symmetric InfoNCE. `keys` = functional signatures; pairs whose
        transformations are functionally identical are masked out of the
        negatives (the duplicate-collision fix, generalized)."""
        logits = v @ p.t() * self.log_temp.exp().clamp(max=100.0)
        B = v.shape[0]
        target = torch.arange(B, device=v.device)
        if keys is not None:
            same = torch.tensor([[ki == kj for kj in keys] for ki in keys],
                                device=v.device)
            same.fill_diagonal_(False)
            logits = logits.masked_fill(same, float("-inf"))
        return 0.5 * (F.cross_entropy(logits, target) +
                      F.cross_entropy(logits.t(), target))

if __name__ == "__main__":
    m = ARCCLIP()
    d = torch.randn(4, 3, IN_CH, 30, 30)
    ids = torch.randint(4, VOCAB_SIZE, (4, MAX_TOKENS))
    v, p = m(d, ids)
    print("shapes:", v.shape, p.shape, "loss:", m.loss(v, p).item())
    print("params (M):", sum(q.numel() for q in m.parameters()) / 1e6)
