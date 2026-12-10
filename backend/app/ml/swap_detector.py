"""Face-swap "swap head": logistic regression on hidden-state features of the ViT detector.

The head re-uses the ViT forward pass the pipeline already runs (output_hidden_states), so
scoring a crop costs ~1 ms on top of the ViT. Trained by scripts/train_swap_detector.py on
inswapper swaps between different LFW / IMDB-WIKI people (never on the evaluation user).

Artifact (not in git): data/models/swap-head/swap_head.npz (w, b, mu, sigma) + meta.json
(blocks used, per-frame threshold t_swap). If it is missing or FACEGUARD_SWAP_DETECTOR=0,
`load_swap_head()` returns None and the pipeline behaves exactly as without it.

Combination with the ViT: the decision keeps one number, P(fake) = max(p_vit, p_swap_cal),
where p_swap_cal maps the head's calibrated threshold t_swap onto T_FAKE (piecewise linear,
monotone), so  p_swap_cal >= T_FAKE  <=>  p_swap >= t_swap.  REJECT_FAKE therefore fires if
EITHER model fires at its own calibrated threshold.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from app.config import MODEL_DIR

log = logging.getLogger(__name__)

SWAP_HEAD_DIR = MODEL_DIR / "swap-head"
# hidden_states[L] = residual stream after transformer block L (0 = patch embeddings).
FEATURE_SPEC = {"blocks": ["cls4", "mean4", "cls6", "mean6", "cls8", "mean8",
                           "cls10", "mean10", "cls12", "mean12"]}


def features_from_hidden(hidden_states, spec: dict = FEATURE_SPEC, blocks: list[str] | None = None) -> np.ndarray:
    """(batch, n_blocks*768) float32 from a HF ViT `hidden_states` tuple (torch tensors).
    'clsL' = CLS token after block L, 'meanL' = mean of the patch tokens after block L."""
    out = []
    for name in blocks or spec["blocks"]:
        kind = name.rstrip("0123456789")
        layer = int(name[len(kind):])
        h = hidden_states[layer]
        v = h[:, 0] if kind == "cls" else h[:, 1:].mean(dim=1)
        out.append(v.float().cpu().numpy())
    return np.concatenate(out, axis=1).astype(np.float32)


def calibrate(p_swap: float, t_swap: float, t_fake: float) -> float:
    """Monotone map with calibrate(t_swap) == t_fake, calibrate(0) == 0, calibrate(1) == 1."""
    p = min(max(float(p_swap), 0.0), 1.0)
    if p < t_swap:
        return p / t_swap * t_fake if t_swap > 0 else t_fake
    return t_fake + (p - t_swap) / (1.0 - t_swap) * (1.0 - t_fake) if t_swap < 1 else 1.0


@dataclass
class SwapHead:
    w: np.ndarray
    b: float
    mu: np.ndarray
    sigma: np.ndarray
    blocks: list[str]
    t_swap: float
    name: str = "swap head (logistic regression on ViT features)"

    @classmethod
    def load(cls, directory: Path) -> "SwapHead":
        d = np.load(directory / "swap_head.npz")
        meta = json.loads((directory / "meta.json").read_text())
        head = cls(w=np.asarray(d["w"], dtype=np.float64), b=float(d["b"]),
                   mu=np.asarray(d["mu"], dtype=np.float64), sigma=np.asarray(d["sigma"], dtype=np.float64),
                   blocks=list(meta["blocks_used"]), t_swap=float(meta["t_swap"]))
        if not (head.w.shape == head.mu.shape == head.sigma.shape):
            raise ValueError(f"swap head shapes disagree: {head.w.shape} {head.mu.shape} {head.sigma.shape}")
        return head

    def score(self, feats: np.ndarray) -> np.ndarray:
        """P(swap) for a (batch, dim) feature matrix built with self.blocks."""
        z = ((np.asarray(feats, dtype=np.float64) - self.mu) / self.sigma) @ self.w + self.b
        return 1.0 / (1.0 + np.exp(-z))


def load_swap_head(enabled: bool = True, directory: Path | None = None) -> SwapHead | None:
    """The swap head, or None (with a log warning) if disabled, missing or unreadable."""
    if not enabled:
        log.info("swap detector disabled (FACEGUARD_SWAP_DETECTOR=0)")
        return None
    directory = Path(directory or SWAP_HEAD_DIR)
    if not (directory / "swap_head.npz").exists() or not (directory / "meta.json").exists():
        log.warning("swap detector artifact missing at %s; using the ViT detector only "
                    "(rebuild with `make train-swap-detector`)", directory)
        return None
    try:
        return SwapHead.load(directory)
    except Exception as e:  # corrupt artifact: behave as if it were absent
        log.warning("swap detector artifact at %s unreadable (%s); using the ViT only", directory, e)
        return None
