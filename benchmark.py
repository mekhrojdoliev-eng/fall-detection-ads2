"""
=============================================================================
 BENCHMARK:  k-d Tree vs Brute-Force Nearest-Neighbour Search
=============================================================================
WHY THIS MATTERS FOR THE PRESENTATION:
    Stage C is the system's main bottleneck. This script PROVES, with real
    timing numbers, that the k-d tree (Lecture 8) scales better than a naive
    brute-force scan as the number of training examples N grows.

    - Brute force: compare the query to ALL N points  ->  O(N) per query.
    - k-d tree:    prune away most of the tree         ->  ~O(log N) per query
                   (in low dimensions like our 4 features).

WHAT IT PRINTS:
    A table of query times for both methods at increasing N, plus the
    speed-up factor. Run:  python benchmark.py
=============================================================================
"""

import sys
import os
import time

import numpy as np

# Allow importing from src/ when run from the project root.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from classifier import KDTree


def brute_force_knn(target, points, labels, k=3):
    """
    The obvious, correct, but SLOW way: measure distance to every point.
    Used here only as the baseline to beat.
    """
    # One vectorised pass computes all N squared distances - O(N).
    dists = np.sum((points - target) ** 2, axis=1)
    # Grab the k smallest. argpartition is faster than a full sort.
    idx = np.argpartition(dists, k)[:k]
    return labels[idx].tolist()


def run_benchmark():
    print("=" * 70)
    print(" BENCHMARK: k-d Tree vs Brute Force (Stage C nearest-neighbour)")
    print("=" * 70)
    print(f"{'N (train pts)':>14} | {'brute force':>12} | "
          f"{'k-d tree':>12} | {'speed-up':>9}")
    print("-" * 70)

    d = 4          # our feature vectors have 4 dimensions
    k = 3          # neighbours per query
    n_queries = 200  # average timing over many queries for stability

    for N in [100, 1000, 10000, 100000]:
        # Make random training data and random query points.
        rng = np.random.default_rng(0)
        points = rng.standard_normal((N, d))
        labels = rng.integers(0, 2, size=N)
        queries = rng.standard_normal((n_queries, d))

        # ---- Time brute force (build is free; all work is per query). ---
        t0 = time.perf_counter()
        for q in queries:
            brute_force_knn(q, points, labels, k=k)
        brute_time = (time.perf_counter() - t0) / n_queries

        # ---- Time k-d tree (build once, then many cheap queries). -------
        tree = KDTree(points, labels)   # build cost O(N log N), done once
        t0 = time.perf_counter()
        for q in queries:
            tree.query(q, k=k)
        kd_time = (time.perf_counter() - t0) / n_queries

        speedup = brute_time / kd_time if kd_time > 0 else float("inf")

        print(f"{N:>14,} | {brute_time * 1e6:>9.1f} us | "
              f"{kd_time * 1e6:>9.1f} us | {speedup:>7.1f}x")

    print("-" * 70)
    print("Per-query time. Brute force grows with N; the k-d tree stays")
    print("nearly flat (log N) - exactly the Lecture 8 prediction.")


if __name__ == "__main__":
    run_benchmark()
