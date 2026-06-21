#!/usr/bin/env python3
"""
Generate Synthetic Sample Datasets
===================================

This script creates two realistic synthetic datasets for the Computational
Ethology project:

1. **primate_grooming.csv** – ~500 grooming/social interactions among 15
   primates over 30 days.
2. **bird_flock_interactions.csv** – ~400 proximity events among 20 birds
   over 14 days.

The data is intentionally structured with realistic social patterns:
  • *Hub* individuals (e.g., Alpha, Beta) have many connections.
  • *Reciprocal bonds* between specific pairs are stronger.
  • Within-group interactions are far more frequent than between-group.
  • Duration / proximity distributions are right-skewed, mimicking real data.

Run
---
    python data/sample/generate_sample_data.py

The CSVs are written to the same directory as this script.
"""

from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
SEED = 42
OUTPUT_DIR = Path(__file__).resolve().parent  # data/sample/

# Primate names (Greek alphabet – 15 individuals)
PRIMATE_NAMES = [
    "Alpha", "Beta", "Gamma", "Delta", "Epsilon",
    "Zeta", "Eta", "Theta", "Iota", "Kappa",
    "Lambda", "Mu", "Nu", "Xi", "Omicron",
]

# Group assignments: first 8 → Group_A, rest → Group_B
PRIMATE_GROUPS = {name: ("Group_A" if i < 8 else "Group_B")
                  for i, name in enumerate(PRIMATE_NAMES)}

BEHAVIOR_TYPES = ["grooming", "play", "feeding", "resting_together"]
BEHAVIOR_WEIGHTS = [0.50, 0.20, 0.15, 0.15]  # grooming is most common

# Bird IDs
BIRD_IDS = [f"B{i:02d}" for i in range(1, 21)]  # B01 … B20
BIRD_FLOCKS = {bid: ("Northern_Flock" if i < 10 else "Southern_Flock")
               for i, bid in enumerate(BIRD_IDS)}
LOCATIONS = ["feeding_ground", "nesting_area", "water_source", "perching_site"]


# ═══════════════════════════════════════════════════════════════════════════
# Primate grooming dataset
# ═══════════════════════════════════════════════════════════════════════════
def _generate_primate_grooming(rng: np.random.Generator,
                                n_rows: int = 500) -> pd.DataFrame:
    """Generate primate grooming interaction data.

    Strategy
    --------
    1. Build a probability matrix for (actor → receiver) pairs.
       - Within-group pairs get higher probability.
       - Hub individuals (Alpha, Beta) get an activity boost.
       - Reciprocal bond pairs get extra weight.
    2. Sample pairs according to those probabilities.
    3. Add realistic timestamps, durations, and behaviour types.

    Args:
        rng: NumPy random Generator for reproducibility.
        n_rows: Approximate number of rows to generate.

    Returns:
        DataFrame with columns:
        timestamp, actor, receiver, duration_seconds, behavior_type, group_id
    """
    n = len(PRIMATE_NAMES)

    # ------ Build pair probability matrix ------
    prob = np.ones((n, n), dtype=float)
    np.fill_diagonal(prob, 0.0)  # no self-interactions

    # Within-group boost (×5)
    for i in range(n):
        for j in range(n):
            if PRIMATE_GROUPS[PRIMATE_NAMES[i]] == PRIMATE_GROUPS[PRIMATE_NAMES[j]]:
                prob[i, j] *= 5.0

    # Hub boost: Alpha (0) and Beta (1) are extra active
    hub_indices = [0, 1]
    for h in hub_indices:
        prob[h, :] *= 3.0  # they initiate more
        prob[:, h] *= 2.0  # they also receive more

    # Strong reciprocal bonds
    reciprocal_pairs = [(0, 1), (2, 3), (4, 5), (6, 7)]  # Alpha-Beta, Gamma-Delta, …
    for i, j in reciprocal_pairs:
        prob[i, j] *= 4.0
        prob[j, i] *= 4.0

    # Flatten & normalise into a 1-D distribution over (i, j) pairs
    np.fill_diagonal(prob, 0.0)
    flat = prob.flatten()
    flat /= flat.sum()

    # ------ Sample interactions ------
    pair_indices = rng.choice(n * n, size=n_rows, p=flat)
    actors = [PRIMATE_NAMES[idx // n] for idx in pair_indices]
    receivers = [PRIMATE_NAMES[idx % n] for idx in pair_indices]

    # ------ Timestamps: random within 2024-01-01 to 2024-01-30 ------
    start_ts = pd.Timestamp("2024-01-01")
    end_ts = pd.Timestamp("2024-01-30 23:59:59")
    total_seconds = int((end_ts - start_ts).total_seconds())
    random_offsets = rng.integers(0, total_seconds, size=n_rows)
    timestamps = [start_ts + pd.Timedelta(seconds=int(s)) for s in random_offsets]

    # ------ Duration: right-skewed (log-normal, clipped to 10–600 s) ------
    raw_durations = rng.lognormal(mean=4.0, sigma=0.8, size=n_rows)
    durations = np.clip(raw_durations, 10, 600).astype(int)

    # ------ Behaviour types ------
    behaviors = rng.choice(BEHAVIOR_TYPES, size=n_rows, p=BEHAVIOR_WEIGHTS)

    # ------ Group ID (based on actor) ------
    groups = [PRIMATE_GROUPS[a] for a in actors]

    df = pd.DataFrame({
        "timestamp": timestamps,
        "actor": actors,
        "receiver": receivers,
        "duration_seconds": durations,
        "behavior_type": behaviors,
        "group_id": groups,
    })

    # Sort by timestamp for realism
    df = df.sort_values("timestamp").reset_index(drop=True)
    return df


# ═══════════════════════════════════════════════════════════════════════════
# Bird flock interactions dataset
# ═══════════════════════════════════════════════════════════════════════════
def _generate_bird_flock(rng: np.random.Generator,
                          n_rows: int = 400) -> pd.DataFrame:
    """Generate bird flock proximity interaction data.

    Strategy
    --------
    1. Build a probability matrix for (bird_i, bird_j) pairs.
       - Within-flock pairs get higher probability.
       - Central birds (B01–B03) are boosted.
       - Peripheral sentinels (B18–B20) have lower probability.
    2. Proximity values are drawn from a right-skewed distribution;
       central birds tend to have closer proximity (smaller values).

    Args:
        rng: NumPy random Generator for reproducibility.
        n_rows: Approximate number of rows to generate.

    Returns:
        DataFrame with columns:
        timestamp, bird_id_1, bird_id_2, proximity_meters, location, flock_id
    """
    n = len(BIRD_IDS)

    # ------ Pair probability matrix ------
    prob = np.ones((n, n), dtype=float)
    np.fill_diagonal(prob, 0.0)

    # Only upper-triangle pairs (undirected proximity)
    for i in range(n):
        for j in range(i):
            prob[i, j] = 0.0  # zero out lower triangle

    # Within-flock boost (×6)
    for i in range(n):
        for j in range(i + 1, n):
            if BIRD_FLOCKS[BIRD_IDS[i]] == BIRD_FLOCKS[BIRD_IDS[j]]:
                prob[i, j] *= 6.0

    # Central birds: B01 (idx 0), B02 (idx 1), B03 (idx 2)
    central = [0, 1, 2]
    for c in central:
        prob[c, :] *= 3.0
        prob[:, c] *= 3.0

    # Peripheral sentinels: B18 (idx 17), B19 (idx 18), B20 (idx 19) – lower activity
    peripheral = [17, 18, 19]
    for p in peripheral:
        prob[p, :] *= 0.3
        prob[:, p] *= 0.3

    np.fill_diagonal(prob, 0.0)
    # Zero lower triangle again after boosts
    for i in range(n):
        for j in range(i):
            prob[i, j] = 0.0

    flat = prob.flatten()
    total = flat.sum()
    if total == 0:
        flat = np.ones_like(flat)
        np.fill_diagonal(prob, 0.0)
        flat = prob.flatten()
        total = flat.sum()
    flat /= total

    # ------ Sample pairs ------
    pair_indices = rng.choice(n * n, size=n_rows, p=flat)
    bird1 = [BIRD_IDS[idx // n] for idx in pair_indices]
    bird2 = [BIRD_IDS[idx % n] for idx in pair_indices]

    # ------ Timestamps: 2024-01-01 to 2024-01-14 ------
    start_ts = pd.Timestamp("2024-01-01")
    end_ts = pd.Timestamp("2024-01-14 23:59:59")
    total_seconds = int((end_ts - start_ts).total_seconds())
    random_offsets = rng.integers(0, total_seconds, size=n_rows)
    timestamps = [start_ts + pd.Timedelta(seconds=int(s)) for s in random_offsets]

    # ------ Proximity: right-skewed (log-normal, 0.1–50 m) ------
    # Central birds (B01–B03) tend to be closer → use lower mean
    proximities = []
    for b1 in bird1:
        idx = int(b1[1:]) - 1
        if idx < 3:
            # Central birds → closer proximity on average
            prox = rng.lognormal(mean=1.0, sigma=0.8)
        elif idx >= 17:
            # Peripheral sentinels → more distant
            prox = rng.lognormal(mean=2.5, sigma=0.6)
        else:
            prox = rng.lognormal(mean=1.8, sigma=0.7)
        proximities.append(round(float(np.clip(prox, 0.1, 50.0)), 1))

    # ------ Location ------
    locations = rng.choice(LOCATIONS, size=n_rows)

    # ------ Flock ID (based on bird_id_1) ------
    flocks = [BIRD_FLOCKS[b] for b in bird1]

    df = pd.DataFrame({
        "timestamp": timestamps,
        "bird_id_1": bird1,
        "bird_id_2": bird2,
        "proximity_meters": proximities,
        "location": locations,
        "flock_id": flocks,
    })

    df = df.sort_values("timestamp").reset_index(drop=True)
    return df


# ═══════════════════════════════════════════════════════════════════════════
# Main entry point
# ═══════════════════════════════════════════════════════════════════════════
def main() -> None:
    """Generate and save both synthetic datasets."""
    # Reproducibility: use a seeded Generator (modern NumPy best practice)
    rng = np.random.default_rng(SEED)
    random.seed(SEED)

    print("=" * 60)
    print("  Generating synthetic datasets for Computational Ethology")
    print("=" * 60)

    # --- Primate grooming ---
    primate_df = _generate_primate_grooming(rng, n_rows=500)
    primate_path = OUTPUT_DIR / "primate_grooming.csv"
    primate_df.to_csv(primate_path, index=False)
    print(f"\n✅ Primate grooming data: {len(primate_df)} rows → {primate_path}")
    print(f"   Unique actors:    {primate_df['actor'].nunique()}")
    print(f"   Unique receivers: {primate_df['receiver'].nunique()}")
    print(f"   Behaviour types:  {primate_df['behavior_type'].value_counts().to_dict()}")

    # --- Bird flock ---
    bird_df = _generate_bird_flock(rng, n_rows=400)
    bird_path = OUTPUT_DIR / "bird_flock_interactions.csv"
    bird_df.to_csv(bird_path, index=False)
    print(f"\n✅ Bird flock data:    {len(bird_df)} rows → {bird_path}")
    print(f"   Unique birds:     {bird_df['bird_id_1'].nunique()} (as id_1)")
    print(f"   Locations:        {bird_df['location'].value_counts().to_dict()}")

    print("\n" + "=" * 60)
    print("  Done!  Both datasets saved to", OUTPUT_DIR)
    print("=" * 60)


if __name__ == "__main__":
    main()
