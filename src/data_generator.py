"""
=============================================================================
 DATA GENERATOR:  Synthetic Accelerometer Recordings
=============================================================================
WHY THIS FILE EXISTS:
    Real datasets like SisFall, UMAFall, or MobiAct are large downloads.
    To keep this project self-contained and instantly runnable in class,
    we GENERATE realistic fake recordings that mimic the same shape:

      - A "fall" recording: calm -> free-fall dip -> sharp impact -> still.
      - A "daily activity" recording: gentle wobble around 1 g (gravity).

    The numbers are in units of g (1 g = normal resting gravity ~ 9.81 m/s^2).
    Each recording is 3 arrays (x, y, z), just like a real sensor.

HOW TO USE A REAL DATASET INSTEAD:
    Swap generate_dataset() for a CSV loader. SisFall CSVs have columns of
    raw x/y/z accelerometer counts; load them with numpy.loadtxt and feed
    them straight into Stage B. The rest of the pipeline is unchanged.
=============================================================================
"""

import numpy as np


def make_fall(length=200, seed=None):
    """
    Build one synthetic FALL recording.

    Shape of a fall over time:
      1. Normal standing      (SMV near 1 g)
      2. Free-fall            (SMV dips toward 0 - the body is weightless)
      3. Impact              (SMV spikes high - hitting the ground)
      4. Lying still          (SMV settles back near 1 g)

    Returns
    -------
    x, y, z : np.ndarray
        Three equal-length acceleration arrays.
    """
    rng = np.random.default_rng(seed)

    # Start with a calm baseline around 1 g on the x-axis plus tiny noise.
    x = np.ones(length) + rng.normal(0, 0.05, length)
    y = rng.normal(0, 0.05, length)
    z = rng.normal(0, 0.05, length)

    # Pick a moment in the middle for the fall event.
    impact = length // 2

    # FREE-FALL: a short window just before impact dips toward 0 g.
    free_start = impact - 12
    free_end = impact
    x[free_start:free_end] = rng.normal(0.15, 0.05, free_end - free_start)

    # IMPACT: a sharp spike of high acceleration at the moment of landing.
    spike_len = 6
    x[impact:impact + spike_len] = rng.normal(5.5, 0.4, spike_len)

    return x, y, z


def make_activity(length=200, seed=None):
    """
    Build one synthetic DAILY-ACTIVITY recording (walking / sitting).

    A normal activity just wobbles gently around 1 g and never produces
    the dramatic free-fall dip or the high impact spike of a real fall.

    Returns
    -------
    x, y, z : np.ndarray
        Three equal-length acceleration arrays.
    """
    rng = np.random.default_rng(seed)

    # Walking adds a mild rhythmic sway, but the magnitude stays modest.
    t = np.linspace(0, 6 * np.pi, length)
    x = 1.0 + 0.25 * np.sin(t) + rng.normal(0, 0.08, length)
    y = 0.20 * np.cos(t) + rng.normal(0, 0.08, length)
    z = 0.10 * np.sin(2 * t) + rng.normal(0, 0.08, length)

    return x, y, z


def generate_dataset(n_falls=30, n_activities=30, length=200, seed=42):
    """
    Build a labelled dataset of many recordings.

    Parameters
    ----------
    n_falls : int
        How many fall recordings to create.
    n_activities : int
        How many daily-activity recordings to create.
    length : int
        Number of time samples per recording.
    seed : int
        Base random seed so results are reproducible.

    Returns
    -------
    recordings : list[tuple(np.ndarray, np.ndarray, np.ndarray)]
        Each item is one (x, y, z) recording.
    labels : np.ndarray
        1 for each fall, 0 for each activity, aligned with `recordings`.
    """
    recordings = []
    labels = []

    # Create the fall recordings (label = 1).
    for i in range(n_falls):
        recordings.append(make_fall(length=length, seed=seed + i))
        labels.append(1)

    # Create the activity recordings (label = 0).
    for i in range(n_activities):
        recordings.append(make_activity(length=length, seed=seed + 1000 + i))
        labels.append(0)

    return recordings, np.array(labels)


# -----------------------------------------------------------------------------
# Quick self-test: print the SMV peak of one fall vs one activity.
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    fx, fy, fz = make_fall(seed=1)
    ax, ay, az = make_activity(seed=1)

    fall_peak = np.max(np.sqrt(fx**2 + fy**2 + fz**2))
    act_peak = np.max(np.sqrt(ax**2 + ay**2 + az**2))

    print(f"Fall recording  -> peak SMV ~ {fall_peak:.2f} g  (high spike)")
    print(f"Activity record -> peak SMV ~ {act_peak:.2f} g  (stays low)")
