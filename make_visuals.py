"""
=============================================================================
 VISUALS:  Generate plots for the presentation slides
=============================================================================
Creates two PNG images in the project folder:

  1. signal_comparison.png : a fall recording vs a normal activity, showing
     the Signal Magnitude Vector (SMV). Makes the "free-fall dip + impact
     spike" instantly visible to the audience.

  2. benchmark_plot.png : per-query time of brute force vs k-d tree as N
     grows, visually proving the Lecture 8 scaling argument.

Run:  python make_visuals.py
=============================================================================
"""

import sys
import os
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")          # render to file, no screen needed
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from data_generator import make_fall, make_activity
from peak_detection import signal_magnitude_vector
from smoothing import moving_average
from classifier import KDTree


def plot_signal_comparison(out_path):
    """Plot SMV of a fall vs an activity, side by side."""
    fx, fy, fz = make_fall(seed=7)
    ax_, ay, az = make_activity(seed=7)

    fall_smv = moving_average(signal_magnitude_vector(fx, fy, fz), 5)
    act_smv = moving_average(signal_magnitude_vector(ax_, ay, az), 5)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4), sharey=True)

    ax1.plot(fall_smv, color="#c0392b", linewidth=1.6)
    ax1.axhline(2.0, color="gray", linestyle="--", linewidth=1,
                label="impact threshold (2 g)")
    ax1.set_title("FALL: free-fall dip then impact spike")
    ax1.set_xlabel("time sample")
    ax1.set_ylabel("Signal Magnitude Vector (g)")
    ax1.legend(loc="upper left", fontsize=8)

    ax2.plot(act_smv, color="#27ae60", linewidth=1.6)
    ax2.axhline(2.0, color="gray", linestyle="--", linewidth=1,
                label="impact threshold (2 g)")
    ax2.set_title("DAILY ACTIVITY: stays calm, never spikes")
    ax2.set_xlabel("time sample")
    ax2.legend(loc="upper left", fontsize=8)

    fig.suptitle("Stage B sees a clear difference between a fall and normal motion",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_benchmark(out_path):
    """Plot per-query time of brute force vs k-d tree as N grows."""
    d, k, n_queries = 4, 3, 150
    Ns = [100, 500, 1000, 5000, 10000, 50000, 100000]
    brute_times, kd_times = [], []

    for N in Ns:
        rng = np.random.default_rng(0)
        points = rng.standard_normal((N, d))
        labels = rng.integers(0, 2, size=N)
        queries = rng.standard_normal((n_queries, d))

        t0 = time.perf_counter()
        for q in queries:
            dists = np.sum((points - q) ** 2, axis=1)
            np.argpartition(dists, k)[:k]
        brute_times.append((time.perf_counter() - t0) / n_queries * 1e6)

        tree = KDTree(points, labels)
        t0 = time.perf_counter()
        for q in queries:
            tree.query(q, k=k)
        kd_times.append((time.perf_counter() - t0) / n_queries * 1e6)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(Ns, brute_times, "o-", color="#c0392b", label="Brute force  O(N)")
    ax.plot(Ns, kd_times, "s-", color="#2980b9", label="k-d tree  ~O(log N)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("N  (number of training examples)")
    ax.set_ylabel("time per query (microseconds)")
    ax.set_title("Stage C bottleneck: k-d tree scales better as data grows")
    ax.legend()
    ax.grid(True, which="both", linestyle=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    here = os.path.dirname(__file__)
    plot_signal_comparison(os.path.join(here, "signal_comparison.png"))
    plot_benchmark(os.path.join(here, "benchmark_plot.png"))
    print("Done. Two PNGs ready for your slides.")
