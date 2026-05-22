"""
=============================================================================
 STAGE A:  SIGNAL SMOOTHING  (Moving Average / Sliding Window)
=============================================================================
WHAT THIS DOES (in plain words):
    Raw accelerometer data is "noisy" - it jitters up and down even when
    nothing important is happening. Before we look for a fall, we smooth
    the signal so that small random spikes do not fool us.

    A "moving average" replaces each data point with the average of itself
    and its neighbours inside a small window. This flattens out the jitter
    while keeping the big, important shape of the signal (like a fall).

WHY IT MAPS TO OUR COURSE (Lecture 1):
    - It is a single linear pass over the data  ->  O(n) time.
    - It works on a CONTIGUOUS numpy array, not a Python list. This gives
      "locality of reference" (data lined up in memory = cache hits = fast),
      exactly the hardware idea from Lecture 1.

COMPLEXITY:
    Time:  O(n)   - we touch each of the n samples a constant number of times.
    Space: O(n)   - we return a new smoothed array of the same length.
=============================================================================
"""

import numpy as np


def moving_average(signal, window=5):
    """
    Smooth a 1-D signal using a simple moving average.

    Parameters
    ----------
    signal : np.ndarray
        The raw 1-D signal (for example, the magnitude of acceleration).
    window : int
        How many neighbouring samples to average together.
        Bigger window = smoother but blurrier signal.

    Returns
    -------
    np.ndarray
        The smoothed signal, SAME length as the input.
    """
    # ---- Edge case: empty input -> nothing to smooth, return as-is. -------
    if len(signal) == 0:
        return signal

    # ---- Edge case: window bigger than the signal -> shrink it. ----------
    # (Otherwise we would try to average more points than we actually have.)
    if window > len(signal):
        window = len(signal)

    # ---- Build the averaging "kernel". -----------------------------------
    # A kernel of [1/w, 1/w, ..., 1/w] (w copies) means:
    #   new_point = (point + its w-1 neighbours) / w   <- the average.
    kernel = np.ones(window) / window

    # ---- np.convolve slides the kernel across the signal in ONE pass. ----
    # mode="same" makes the output the same length as the input, which keeps
    # our indexes aligned with the original timestamps.
    # This is a vectorised operation (Lecture 1: NumPy uses SIMD under the
    # hood) so it is much faster than a hand-written Python for-loop.
    smoothed = np.convolve(signal, kernel, mode="same")

    return smoothed


# -----------------------------------------------------------------------------
# Quick self-test so you can run "python smoothing.py" and SEE that it works.
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    # A spiky fake signal: a flat line with one sharp noisy spike.
    raw = np.array([1, 1, 1, 9, 1, 1, 1], dtype=float)
    print("Raw signal:     ", raw)
    print("Smoothed (w=3): ", np.round(moving_average(raw, window=3), 2))
    # You should see the lonely "9" spike get pulled down toward its
    # neighbours - that is the noise being reduced.
