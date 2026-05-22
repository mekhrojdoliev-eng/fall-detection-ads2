"""
=============================================================================
 STAGE B:  FALL CANDIDATE DETECTION  (Magnitude + Threshold Peak Scan)
=============================================================================
WHAT THIS DOES (in plain words):
    A phone/watch measures acceleration in 3 directions: x, y, z.
    On its own, each axis is hard to read. So we combine them into ONE
    number called the Signal Magnitude Vector (SMV):

            SMV = sqrt(x^2 + y^2 + z^2)

    Think of SMV as "how much total shaking is happening right now",
    regardless of direction.

    A real fall has a very recognisable SMV shape:
        1. FREE-FALL  -> SMV drops near 0 (the body is falling, weightless)
        2. IMPACT     -> SMV spikes very high (the body hits the ground)

    Stage B smooths the SMV (using Stage A) and then scans for samples
    where the SMV crosses above a high threshold. Each such moment is a
    "candidate" that we will check more carefully in Stage C.

WHY IT MAPS TO OUR COURSE:
    - Computing SMV is a vectorised O(n) pass (Lecture 1).
    - The threshold scan is a single linear search over the array - O(n).
    - This is the cheap "gatekeeper" filter: it quickly throws away the
      boring data so the expensive Stage C only runs on suspicious spikes.
      (Same idea as the bank-transaction example in the project brief.)

COMPLEXITY:
    Time:  O(n)   - one pass for SMV + one pass for the threshold scan.
    Space: O(n)   - we store the SMV array.
=============================================================================
"""

import numpy as np
from smoothing import moving_average


def signal_magnitude_vector(x, y, z):
    """
    Combine 3-axis acceleration into one magnitude signal.

    SMV = sqrt(x^2 + y^2 + z^2), computed for every time sample at once.

    Parameters
    ----------
    x, y, z : np.ndarray
        Equal-length arrays of acceleration along each axis.

    Returns
    -------
    np.ndarray
        The SMV signal (one value per time sample).
    """
    # np.sqrt and the squaring are VECTORISED: NumPy computes all samples
    # together in fast compiled code, not a slow Python loop (Lecture 1).
    return np.sqrt(x**2 + y**2 + z**2)


def detect_candidates(x, y, z, threshold=2.0, smooth_window=5):
    """
    Find candidate fall moments in a 3-axis acceleration recording.

    Steps:
      1. Build the SMV signal from x, y, z.
      2. Smooth it (Stage A) to remove jitter.
      3. Scan for samples where the smoothed SMV rises above `threshold`.

    Parameters
    ----------
    x, y, z : np.ndarray
        Acceleration arrays (in units of g, where 1 g = resting gravity).
    threshold : float
        How high the SMV must spike to count as a possible impact.
        2.0 g is a common starting point for impact detection.
    smooth_window : int
        Window size handed to the Stage A moving average.

    Returns
    -------
    smv : np.ndarray
        The smoothed SMV signal (useful for plotting / the demo).
    peak_indices : np.ndarray
        The sample positions where a candidate impact was detected.
    """
    # ---- Edge case: empty recording -> no SMV, no peaks. -----------------
    if len(x) == 0:
        return np.array([]), np.array([], dtype=int)

    # ---- Step 1 + 2: build SMV, then smooth it (re-using Stage A). -------
    smv = signal_magnitude_vector(x, y, z)
    smv = moving_average(smv, window=smooth_window)

    # ---- Step 3: linear threshold scan. ----------------------------------
    # np.where returns the indexes of every sample above the threshold.
    # This is a single O(n) pass across the array.
    peak_indices = np.where(smv > threshold)[0]

    return smv, peak_indices


def extract_features(x, y, z, smooth_window=5):
    """
    Turn a whole recording into a small, fixed-size "feature vector".

    Stage C (k-NN) compares recordings using a handful of summary numbers
    instead of the thousands of raw samples. We pick features that capture
    the fall shape:

        [ max_smv, min_smv, range_smv, std_smv ]

      - max_smv   : the biggest spike  (impact strength)
      - min_smv   : the smallest value (free-fall dip toward 0)
      - range_smv : max - min          (how dramatic the event is)
      - std_smv   : standard deviation (how "jumpy" the signal is)

    These 4 numbers are LOW-DIMENSIONAL on purpose: k-d trees (Lecture 8)
    work best in low dimensions, so we keep the feature count small.

    Returns
    -------
    np.ndarray
        A 4-element feature vector describing the recording.
    """
    # Edge case: empty recording -> return a zero vector so nothing crashes.
    if len(x) == 0:
        return np.zeros(4)

    smv = signal_magnitude_vector(x, y, z)
    smv = moving_average(smv, window=smooth_window)

    max_smv = float(np.max(smv))
    min_smv = float(np.min(smv))
    range_smv = max_smv - min_smv
    std_smv = float(np.std(smv))

    return np.array([max_smv, min_smv, range_smv, std_smv])


# -----------------------------------------------------------------------------
# Quick self-test: a fake fall (dip then spike) vs. a fake calm walk.
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    # Fake "fall": values dip toward 0 (free fall) then spike to 6 (impact).
    fall_x = np.array([1, 1, 0.1, 0.1, 6, 5, 1], dtype=float)
    fall_y = np.zeros(7)
    fall_z = np.zeros(7)

    smv, peaks = detect_candidates(fall_x, fall_y, fall_z, threshold=2.0)
    print("FALL  -> smoothed SMV:", np.round(smv, 2))
    print("FALL  -> candidate peak indices:", peaks)
    print("FALL  -> feature vector:", np.round(extract_features(fall_x, fall_y, fall_z), 2))
    print()

    # Fake "walk": gentle wobble around 1 g, never spikes high.
    walk_x = np.array([1, 1.1, 0.9, 1.05, 0.95, 1, 1], dtype=float)
    walk_y = np.zeros(7)
    walk_z = np.zeros(7)

    smv2, peaks2 = detect_candidates(walk_x, walk_y, walk_z, threshold=2.0)
    print("WALK  -> smoothed SMV:", np.round(smv2, 2))
    print("WALK  -> candidate peak indices:", peaks2, "(empty = no fall suspected)")
    print("WALK  -> feature vector:", np.round(extract_features(walk_x, walk_y, walk_z), 2))
