"""
=============================================================================
 DEMO:  The Live 5-Minute Presentation Script
=============================================================================
Run this file in front of the class:  python demo.py

It does three things:
  1. Trains the system on synthetic recordings (offline phase).
  2. Tests it on fresh, unseen recordings and reports ACCURACY.
  3. Walks through ONE fall recording stage-by-stage so the audience sees
     the data flow A -> B -> C.

Everything is verifiable: the numbers print to the screen.
=============================================================================
"""

import os
import sys

# Make the modules inside src/ importable when running "python demo.py"
# from the project root. This keeps the code organised in src/ while still
# letting the demo run with a single command.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

import numpy as np

from data_generator import generate_dataset, make_fall, make_activity
from pipeline import build_training_features, run_pipeline


def evaluate(train_features, train_labels,
             n_test_falls=20, n_test_activities=20, k=3):
    """
    Test the system on fresh recordings and measure how often it is right.

    We generate brand-new falls and activities (different random seeds from
    training) and count correct predictions. This is an honest test because
    the system never saw these exact recordings during training.
    """
    correct = 0
    total = 0

    # Confusion counts so we can talk about false alarms vs missed falls.
    true_pos = false_neg = true_neg = false_pos = 0

    # ---- Test on unseen FALLS (true label = 1). -------------------------
    for i in range(n_test_falls):
        x, y, z = make_fall(seed=50000 + i)
        res = run_pipeline(x, y, z, train_features, train_labels, k=k)
        pred = res["prediction"]
        total += 1
        if pred == 1:
            correct += 1
            true_pos += 1          # correctly caught a fall
        else:
            false_neg += 1         # MISSED a fall (the dangerous error)

    # ---- Test on unseen ACTIVITIES (true label = 0). -------------------
    for i in range(n_test_activities):
        x, y, z = make_activity(seed=60000 + i)
        res = run_pipeline(x, y, z, train_features, train_labels, k=k)
        pred = res["prediction"]
        total += 1
        if pred == 0:
            correct += 1
            true_neg += 1          # correctly ignored normal activity
        else:
            false_pos += 1         # FALSE ALARM (annoying but not dangerous)

    accuracy = correct / total if total > 0 else 0.0
    return {
        "accuracy": accuracy,
        "true_pos": true_pos,
        "false_neg": false_neg,
        "true_neg": true_neg,
        "false_pos": false_pos,
        "total": total,
    }


def show_data_flow(train_features, train_labels):
    """
    Print ONE fall recording as it passes through each stage.
    This is the part of the demo that proves the A -> B -> C hand-off.
    """
    print("-" * 70)
    print("DATA FLOW WALKTHROUGH (one fall recording, stage by stage)")
    print("-" * 70)

    x, y, z = make_fall(seed=12345)

    # Show the raw input briefly.
    print(f"RAW INPUT: 3 axes x {len(x)} samples each (x, y, z accelerometer).")
    print(f"  first 5 x-values: {np.round(x[:5], 2)}")

    # Run the pipeline and pull out each stage's result.
    res = run_pipeline(x, y, z, train_features, train_labels, k=3)

    print("\n[Stage A] Smoothing applied inside Stage B (removes jitter).")
    print("\n[Stage B] SMV threshold scan:")
    print(f"  candidate impact samples found: {len(res['stage_b_peaks'])}")
    print(f"  -> condensed into feature vector "
          f"[max, min, range, std]:")
    print(f"     {np.round(res['stage_b_features'], 2)}")

    print("\n[Stage C] k-NN over the k-d tree:")
    print(f"  3 nearest neighbour votes: {res['stage_c_votes']}")
    print(f"  (1 = a known fall, 0 = a known activity)")

    decision = "FALL DETECTED" if res["prediction"] == 1 else "NO FALL"
    print(f"\nFINAL DECISION: {decision}")
    print("-" * 70)


def main():
    print("=" * 70)
    print(" WEARABLE FALL DETECTION  -  Algorithms for Data Science")
    print("=" * 70)

    # ---- TRAINING PHASE (offline, done once). ---------------------------
    recordings, labels = generate_dataset(n_falls=40, n_activities=40)
    train_features, train_labels = build_training_features(recordings, labels)
    print(f"\nTraining complete: {len(train_labels)} labelled recordings")
    print(f"  ({int(sum(train_labels))} falls, "
          f"{int(len(train_labels) - sum(train_labels))} daily activities)")

    # ---- EVALUATION PHASE (test on unseen data). -----------------------
    print("\nEvaluating on 40 brand-new, unseen recordings...")
    report = evaluate(train_features, train_labels)

    print(f"\n  ACCURACY: {report['accuracy'] * 100:.1f}% "
          f"({report['true_pos'] + report['true_neg']}/{report['total']} correct)")
    print(f"  Correctly caught falls   (true positives):  {report['true_pos']}")
    print(f"  Missed falls             (false negatives): {report['false_neg']}")
    print(f"  Correctly ignored normal (true negatives):  {report['true_neg']}")
    print(f"  False alarms             (false positives): {report['false_pos']}")

    # ---- DATA FLOW WALKTHROUGH (for the audience). ---------------------
    print()
    show_data_flow(train_features, train_labels)

    print("\nDone. The system chains 3 algorithms: smoothing -> peak scan -> k-NN.")


if __name__ == "__main__":
    main()
