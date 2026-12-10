"""Poisson (binomial) thinning of SPECT projection counts.

Theory
------
If a pixel holds N ~ Poisson(lambda) counts and every count is independently
retained with probability p, the retained number is K ~ Binomial(N, p), and
marginally K ~ Poisson(p * lambda).  So drawing ``K = Binomial(N, p)`` per pixel
gives a statistically valid lower-count realisation of the *same* acquisition,
equivalent to scanning for a fraction p of the time (same count rate).

Different realisations from the same source data are not independent of each
other in the thinned-from-N sense, but each is an exact Poisson sample of the
shorter acquisition conditional on the measured data.
"""
from __future__ import annotations

import numpy as np


def spawn_rng(seed: int, retain: float, realization: int, dataset_key: int) -> np.random.Generator:
    """Deterministic, independent RNG stream for one (level, realization, dataset).

    The stream depends on all four arguments, so the GUI preview, the batch export
    and a later re-run with the same settings always produce identical noise, while
    different datasets (e.g. the three bed positions) get independent noise.
    """
    key = (int(round(float(retain) * 1_000_000)), int(realization), int(dataset_key))
    ss = np.random.SeedSequence(entropy=int(seed), spawn_key=key)
    return np.random.Generator(np.random.PCG64(ss))


def thin_counts(counts: np.ndarray, retain: float, rng: np.random.Generator) -> np.ndarray:
    """Binomially thin an array of integer counts; returns the same dtype."""
    if not (0.0 <= retain <= 1.0):
        raise ValueError(f"retain fraction must be within [0, 1], got {retain}")
    counts = np.asarray(counts)
    if not np.issubdtype(counts.dtype, np.integer):
        raise TypeError(f"integer count data required, got {counts.dtype}")
    if retain >= 1.0:
        return counts.copy()
    if retain <= 0.0:
        return np.zeros_like(counts)
    out = rng.binomial(counts.astype(np.int64, copy=False), retain)
    return out.astype(counts.dtype, copy=False)


def thin_frames(
    counts: np.ndarray,
    retain: float,
    rng: np.random.Generator,
    frame_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Thin a (n_frames, rows, cols) stack.  Frames where ``frame_mask`` is False are copied unchanged."""
    if frame_mask is None:
        return thin_counts(counts, retain, rng)
    out = counts.copy()
    sel = np.flatnonzero(frame_mask)
    if sel.size:
        out[sel] = thin_counts(counts[sel], retain, rng)
    return out


def binomial_z(observed: float, original: float, retain: float) -> float:
    """z-score of an observed thinned total against Binomial(original, retain)."""
    var = original * retain * (1.0 - retain)
    if var <= 0:
        return 0.0
    return float((observed - original * retain) / np.sqrt(var))
