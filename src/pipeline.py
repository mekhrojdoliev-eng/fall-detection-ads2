"""
=============================================================================
 THE PIPELINE:  Chaining Stage A -> Stage B -> Stage C
=============================================================================
This file ties the three algorithms together into one system and shows the
DATA HAND-OFF that the project rubric asks us to explain:

    RAW (x, y, z)
        |
        v
    [Stage A] moving_average      -> smoothed signal (removes jitter)
        |
        v
    [Stage B] SMV + threshold     -> candidate peaks + a 4-number feature
        |                             vector summarising the recording
        v
    [Stage C] k-NN over a k-d tree -> FALL (1) or NOT FALL (0)

KEY HAND-OFFS (say these in the presentation):
    A -> B : Stage A's smoothed array is what Stage B runs SMV + thresholding
             on. Smoothing first means Stage B does not trip on random noise.
    B -> C : Stage B condenses thousands of raw samples into ONE small
             feature vector. That vector is the query point Stage C drops
             into the k-d tree to find similar, already-labelled recordings.
=============================================================================
"""

import numpy as np

from peak_detection import detect_candidates, extract_features
from classifier import classify


def build_training_features(recordings, labels, smooth_window=5):
    """
    Convert every raw training recording into its 4-number feature vector.

    This is the offline "training" phase: cheap, done once. Stage B's
    extract_features turns each (x, y, z) recording into a compact vector
    that Stage C can index in the k-d tree.

    Parameters
    ----------
    recordings : list[tuple(np.ndarray, np.ndarray, np.ndarray)]
        The raw (x, y, z) training recordings.
    labels : np.ndarray
        Their labels (1 = fall, 0 = not fall).
    smooth_window : int
        Window passed through to Stage A inside Stage B.

    Returns
    -------
    train_features : np.ndarray, shape (N, 4)
        One feature vector per recording.
    labels : np.ndarray
        Unchanged labels (returned for convenience).
    """
    train_features = []
    for (x, y, z) in recordings:
        # Stage B (which internally calls Stage A) -> feature vector.
        features = extract_features(x, y, z, smooth_window=smooth_window)
        train_features.append(features)
    return np.array(train_features), labels


def run_pipeline(x, y, z, train_features, train_labels,
                 threshold=2.0, smooth_window=5, k=3):
    """
    Run the FULL system on one new recording and decide fall vs not-fall.

    Parameters
    ----------
    x, y, z : np.ndarray
        The new raw recording to analyse.
    train_features : np.ndarray, shape (N, 4)
        Pre-computed training feature vectors (from build_training_features).
    train_labels : np.ndarray
        Labels for the training features.
    threshold : float
        Stage B impact threshold (in g).
    smooth_window : int
        Stage A window size.
    k : int
        Stage C number of neighbours.

    Returns
    -------
    result : dict
        A small report with every stage's output, so the demo can show the
        data flowing A -> B -> C.
    """
    # ---- STAGE A + B: smooth, build SMV, scan for candidate peaks. -------
    smv, peaks = detect_candidates(x, y, z,
                                   threshold=threshold,
                                   smooth_window=smooth_window)

    # If Stage B finds NO candidate peak, the cheap gatekeeper has already
    # decided this is calm data. We can short-circuit and skip Stage C.
    # (This is the "fast filter before the expensive check" design idea.)
    if len(peaks) == 0:
        return {
            "stage_b_peaks": peaks,
            "stage_b_features": extract_features(x, y, z, smooth_window),
            "stage_c_votes": None,
            "prediction": 0,                 # no peak -> treat as NOT a fall
            "short_circuited": True,
        }

    # ---- STAGE B -> C HAND-OFF: condense recording to a feature vector. --
    features = extract_features(x, y, z, smooth_window=smooth_window)

    # ---- STAGE C: k-NN over the k-d tree decides fall vs not-fall. -------
    prediction, votes = classify(features, train_features, train_labels, k=k)

    return {
        "stage_b_peaks": peaks,
        "stage_b_features": features,
        "stage_c_votes": votes,
        "prediction": prediction,
        "short_circuited": False,
    }


# -----------------------------------------------------------------------------
# Quick self-test of the whole chain on freshly generated data.
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    from data_generator import generate_dataset, make_fall, make_activity

    # Build a training set and turn it into feature vectors.
    recordings, labels = generate_dataset(n_falls=20, n_activities=20)
    train_features, train_labels = build_training_features(recordings, labels)
    print(f"Trained on {len(train_labels)} recordings "
          f"({int(sum(train_labels))} falls, "
          f"{int(len(train_labels) - sum(train_labels))} activities).\n")

    # Test 1: a brand-new fall the system has never seen.
    fx, fy, fz = make_fall(seed=9999)
    res = run_pipeline(fx, fy, fz, train_features, train_labels)
    print("NEW FALL recording:")
    print("  candidate peaks found:", len(res["stage_b_peaks"]))
    print("  feature vector:", np.round(res["stage_b_features"], 2))
    print("  neighbour votes:", res["stage_c_votes"])
    print("  PREDICTION:", "FALL" if res["prediction"] == 1 else "NOT A FALL")
    print()

    # Test 2: a brand-new normal activity.
    ax, ay, az = make_activity(seed=9999)
    res2 = run_pipeline(ax, ay, az, train_features, train_labels)
    print("NEW ACTIVITY recording:")
    print("  candidate peaks found:", len(res2["stage_b_peaks"]))
    print("  short-circuited by gatekeeper:", res2["short_circuited"])
    print("  PREDICTION:", "FALL" if res2["prediction"] == 1 else "NOT A FALL")
