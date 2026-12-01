"""Ladder step 4: a small one-dimensional convolutional autoencoder over sliding
windows (docs/DESIGN.md, NOTES.md Step 21).

This is kept apart from detectors.py so that PyTorch is only imported when an
autoencoder is actually used. detectors.py registers it through a lazy factory.

The inputs are the same as for BOCPD, which is the ladder features passed
through SignedLog and then standardised with the training median and robust
scale.

A row is treated as valid if it is a score point and every input is finite.
The window ending at a valid row t holds the last W valid rows up to t, so stall
copies (excluded rows) are skipped in the same way that BOCPD skips them. A
window is only used if it lies within one recording segment and spans at most
SPAN_FACTOR x W rows. A score therefore depends only on the last SPAN_FACTOR x W
rows, which keeps scoring exactly causal and gives `history` = SPAN_FACTOR x W - 1.

The score at t is the mean squared reconstruction error over the last
SCORE_ROWS rows of its window, across all features. Training minimises the
error over the whole window, using the training split's windows. The
chronologically last VAL_FRACTION of those windows is held out for early
stopping, so the validation split is never used for training.
"""

import time

import numpy as np
import pandas as pd
import torch
from torch import nn

from src.evaluate.detectors import Detector, SignedLog, _autoencoder_name, ladder_features, robust_scale

SPAN_FACTOR = 2          # A window may span up to 2W rows, as stall copies inside it are skipped.
SCORE_ROWS = 10          # The score is the error over the window's last 10 rows (user decision).
CHANNELS = 32
KERNEL = 5
BATCH = 256
LEARNING_RATE = 1e-3
MAX_EPOCHS = 60          # Raised from 20 after the first grid, as most models hit the cap (NOTES.md Step 21).
PATIENCE = 3             # Epochs without improvement on the held-out windows before training stops.
VAL_FRACTION = 0.1
MIN_WINDOWS = 10         # Training is refused below this, as there would be nothing meaningful to fit.
SCORE_BATCH = 64         # Scoring always uses this batch shape, so results are reproducible (see _errors).


class ConvAE(nn.Module):
    """Two strided convolutions, a bottleneck, then two transposed convolutions.

    The input and output both have shape (batch, features, W). Each convolution
    halves the length, and the decoder doubles it twice before cropping back to
    W, which is needed because W is not always divisible by 4."""

    def __init__(self, n_features: int, window: int, bottleneck: int):
        super().__init__()
        length = window
        for _ in range(2):
            length = (length + 2 * (KERNEL // 2) - KERNEL) // 2 + 1
        self.window, self.length = window, length
        self.encoder = nn.Sequential(
            nn.Conv1d(n_features, CHANNELS, KERNEL, stride=2, padding=KERNEL // 2), nn.ReLU(),
            nn.Conv1d(CHANNELS, CHANNELS, KERNEL, stride=2, padding=KERNEL // 2), nn.ReLU(),
            nn.Flatten(), nn.Linear(CHANNELS * length, bottleneck),
        )
        self.expand = nn.Linear(bottleneck, CHANNELS * length)
        self.decoder = nn.Sequential(
            nn.ReLU(),
            nn.ConvTranspose1d(CHANNELS, CHANNELS, 4, stride=2, padding=1), nn.ReLU(),
            nn.ConvTranspose1d(CHANNELS, n_features, 4, stride=2, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.expand(self.encoder(x)).view(-1, CHANNELS, self.length)
        return self.decoder(h)[..., :self.window]


class ConvAutoencoder(Detector):
    def __init__(self, window: int, bottleneck: int, seed: int = 0):
        self.window, self.bottleneck, self.seed = window, bottleneck, seed
        self.span = SPAN_FACTOR * window
        self.history = self.span - 1
        self.name = _autoencoder_name(window, bottleneck, seed)

    # ------------------------------------------------------------ windows

    def _windows(self, feats: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return the standardised inputs of the valid rows (as float32), their
        positions in `feats`, and, for each usable window, the index of its last
        row within the valid rows."""
        z = (self.transform(feats) - self.center) / self.spread
        valid = np.flatnonzero(feats["score_point"].to_numpy() & np.isfinite(z).all(axis=1))
        src = feats["src_row"].to_numpy()[valid]
        rsr = feats["rows_since_restart"].to_numpy()[valid]
        k = np.arange(self.window - 1, len(valid))
        first = k - (self.window - 1)
        gap = src[k] - src[first]
        ok = (gap <= self.span - 1) & (rsr[k] - rsr[first] == gap)   # Short enough, and within one segment.
        return z[valid].astype(np.float32), valid, k[ok]

    def _batch(self, x: torch.Tensor, ends: np.ndarray) -> torch.Tensor:
        """Return the windows ending at the valid-row indices `ends`, with shape
        (len(ends), features, W)."""
        idx = torch.as_tensor(ends[:, None] - np.arange(self.window - 1, -1, -1)[None, :])
        return x[idx].transpose(1, 2)

    # ------------------------------------------------------------ fit / score

    def fit(self, train: pd.DataFrame) -> "ConvAutoencoder":
        self.cols = ladder_features(train)
        self.transform = SignedLog(train, self.cols)
        self.center, scale = robust_scale(self.transform(train))
        self.spread = np.where(scale > 0, scale, 1.0)

        t0 = time.perf_counter()
        x, _, ends = self._windows(train)
        if len(ends) < MIN_WINDOWS:
            raise ValueError(f"{self.name}: only {len(ends)} training windows")
        n_hold = max(1, int(len(ends) * VAL_FRACTION))
        fit_ends, hold_ends = ends[:-n_hold], ends[-n_hold:]      # The hold-out is the most recent windows.
        x = torch.from_numpy(x)

        torch.manual_seed(self.seed)
        gen = torch.Generator().manual_seed(self.seed)
        self.model = ConvAE(len(self.cols), self.window, self.bottleneck)
        opt = torch.optim.Adam(self.model.parameters(), lr=LEARNING_RATE)
        best, best_state, stale = np.inf, None, 0
        self.history_loss = []
        for epoch in range(MAX_EPOCHS):
            self.model.train()
            order = fit_ends[torch.randperm(len(fit_ends), generator=gen).numpy()]
            for i in range(0, len(order), BATCH):
                w = self._batch(x, order[i:i + BATCH])
                loss = ((self.model(w) - w) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
            hold = float(np.mean(self._errors(x, hold_ends, rows=self.window)))
            self.history_loss.append(hold)
            if hold < best - 1e-6:
                best, stale = hold, 0
                best_state = {k: v.clone() for k, v in self.model.state_dict().items()}
            else:
                stale += 1
                if stale >= PATIENCE:
                    break
        self.model.load_state_dict(best_state)
        self.model.eval()
        self.epochs = len(self.history_loss)
        print(f"  fitted {self.name}: {len(fit_ends):,} windows, {self.epochs} epochs, "
              f"best held-out loss {best:.4f} ({time.perf_counter() - t0:.0f}s)", flush=True)
        return self

    @torch.inference_mode()
    def _errors(self, x: torch.Tensor, ends: np.ndarray, rows: int = SCORE_ROWS) -> np.ndarray:
        """Return the mean squared error over the last `rows` rows of each window
        ending at `ends`.

        The result does not depend on what else is scored alongside it. This
        matters because PyTorch's CPU kernels choose different code paths for
        different batch sizes and thread counts, which changed scores by up to
        1e-7 (NOTES.md Step 21). Therefore the model always sees batches of
        exactly SCORE_BATCH windows, with the last one padded with zeros, on a
        single thread."""
        self.model.eval()
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            out = np.empty(len(ends))
            for i in range(0, len(ends), SCORE_BATCH):
                part = ends[i:i + SCORE_BATCH]
                w = self._batch(x, part)
                if len(part) < SCORE_BATCH:
                    w = torch.cat([w, w.new_zeros(SCORE_BATCH - len(part), *w.shape[1:])])
                err = ((self.model(w) - w)[:len(part), :, -rows:] ** 2).double()
                out[i:i + len(part)] = err.mean(dim=(1, 2)).numpy()
            return out
        finally:
            torch.set_num_threads(threads)

    def score(self, feats: pd.DataFrame) -> np.ndarray:
        x, valid, ends = self._windows(feats)
        out = np.full(len(feats), np.nan)
        if len(ends):
            out[valid[ends]] = self._errors(torch.from_numpy(x), ends)
        return out

    def score_last(self, feats: pd.DataFrame) -> float:
        """Score only the newest row, using the last `span` rows, which hold
        everything its window needs."""
        return float(self.score(feats.iloc[-self.span:])[-1])
