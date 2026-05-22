"""
=============================================================================
 REAL-DATA DEMO:  Run the pipeline on the SisFall dataset
=============================================================================
This is the twin of demo.py, but instead of synthetic recordings it loads
REAL SisFall .txt files from the data/ folder and runs the exact same
3-stage pipeline (smoothing -> peak scan -> k-NN).

HOW TO USE:
  1. Put SisFall .txt files into the data/ folder (named F.. for falls,
     D.. for daily activities). A couple of sample files ship already.
  2. Run:  python demo_real.py
  3. It splits the files into train/test, trains, and reports accuracy.

NOTE: with only the 2 shipped sample files there is too little data for a
real train/test split, so the script falls back to a "leave-one-out" check.
Drop in 20-40 real SisFall files for a proper evaluation.
=============================================================================
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from sisfall_loader import load_sisfall_folder
from pipeline import build_training_features, run_pipeline


def leave_one_out(recordings, labels):
    """
    A simple, honest test when data is small: for each recording, train on
    ALL THE OTHERS and predict the one left out. Report overall accuracy.

    This avoids the trap of testing on data the model was trained on.
    """
    n = len(recordings)
    correct = 0
    tp = fn = tn = fp = 0

    for i in range(n):
        # Build a training set of every recording EXCEPT index i.
        train_recs = [recordings[j] for j in range(n) if j != i]
        train_labs = np.array([labels[j] for j in range(n) if j != i])

        # Turn the training recordings into feature vectors (Stage B).
        train_feats, train_labs = build_training_features(train_recs, train_labs)

        # Run the full pipeline on the held-out recording.
        x, y, z = recordings[i]
        # k must not exceed the number of training points.
        k = min(3, len(train_feats))
        res = run_pipeline(x, y, z, train_feats, train_labs, k=k)
        pred = res["prediction"]
        true = labels[i]

        if pred == true:
            correct += 1
        # Track confusion counts.
        if true == 1 and pred == 1:
            tp += 1
        elif true == 1 and pred == 0:
            fn += 1
        elif true == 0 and pred == 0:
            tn += 1
        else:
            fp += 1

    return {
        "accuracy": correct / n if n > 0 else 0.0,
        "tp": tp, "fn": fn, "tn": tn, "fp": fp, "n": n,
    }


def main():
    print("=" * 70)
    print(" FALL DETECTION ON REAL SisFall DATA")
    print("=" * 70)

    data_dir = os.path.join(os.path.dirname(__file__), "data")
    print(f"\nLoading recordings from: {data_dir}")
    recordings, labels = load_sisfall_folder(data_dir)

    n_falls = int(np.sum(labels == 1))
    n_acts = int(np.sum(labels == 0))
    print(f"Loaded {len(recordings)} recordings "
          f"({n_falls} falls, {n_acts} activities).")

    if len(recordings) < 4:
        print("\nOnly a few files found - running leave-one-out evaluation.")
        print("(Add 20-40 real SisFall files to data/ for a proper split.)\n")
        report = leave_one_out(recordings, labels)
        print(f"  ACCURACY: {report['accuracy'] * 100:.1f}% "
              f"({report['tp'] + report['tn']}/{report['n']} correct)")
        print(f"  caught falls (TP):  {report['tp']}")
        print(f"  missed falls (FN):  {report['fn']}")
        print(f"  correct normal (TN):{report['tn']}")
        print(f"  false alarms (FP):  {report['fp']}")
        return

    # ---- Proper train/test split when there is enough data. -------------
    # Shuffle, then use 70% for training and 30% for testing.
    rng = np.random.default_rng(42)
    order = rng.permutation(len(recordings))
    split = int(0.7 * len(recordings))
    train_idx, test_idx = order[:split], order[split:]

    train_recs = [recordings[i] for i in train_idx]
    train_labs = np.array([labels[i] for i in train_idx])
    train_feats, train_labs = build_training_features(train_recs, train_labs)

    correct = 0
    tp = fn = tn = fp = 0
    for i in test_idx:
        x, y, z = recordings[i]
        res = run_pipeline(x, y, z, train_feats, train_labs, k=3)
        pred, true = res["prediction"], labels[i]
        if pred == true:
            correct += 1
        if true == 1 and pred == 1: tp += 1
        elif true == 1 and pred == 0: fn += 1
        elif true == 0 and pred == 0: tn += 1
        else: fp += 1

    acc = correct / len(test_idx)
    print(f"\nTrained on {len(train_idx)} recordings, "
          f"tested on {len(test_idx)} unseen recordings.")
    print(f"\n  ACCURACY: {acc * 100:.1f}% ({correct}/{len(test_idx)} correct)")
    print(f"  caught falls (TP):  {tp}")
    print(f"  missed falls (FN):  {fn}")
    print(f"  correct normal (TN):{tn}")
    print(f"  false alarms (FP):  {fp}")


if __name__ == "__main__":
    main()
