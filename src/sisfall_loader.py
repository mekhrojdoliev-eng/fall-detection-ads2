"""
=============================================================================
 REAL DATA LOADER:  Reading the SisFall Dataset
=============================================================================
WHAT THIS DOES (in plain words):
    SisFall is a real, published dataset of people wearing a waist sensor.
    They recorded FALLS and normal DAILY ACTIVITIES. Each recording is a
    .txt file of comma-separated numbers.

    This loader reads those files and turns them into the SAME (x, y, z)
    arrays our pipeline already expects - so NOTHING else in the project
    has to change. We just swap the synthetic generator for this loader.

THE FILE FORMAT (from the official SisFall documentation):
    - Each row holds several sensor readings separated by commas, ending
      with a semicolon. The FIRST THREE numbers are the ADXL345
      accelerometer's x, y, z. We ignore the rest (other sensors).
    - The numbers are raw sensor "bits", NOT in g units yet. The ADXL345
      is set to +/-16 g with 13-bit resolution, so we convert with:

          acceleration_in_g = (2 * 16 / 2**13) * raw_bits
                            = (32 / 8192) * raw_bits

    - Sampled at 200 Hz (200 rows per second).
    - File NAMES tell us the label:
          starts with 'F'  ->  a Fall            (label 1)
          starts with 'D'  ->  a Daily activity  (label 0)

HOW TO GET THE DATA:
    1. Download SisFall from the official site (search "SisFall dataset").
    2. Unzip it. You will get folders of .txt files named like F01, D05, ...
    3. Put some of those .txt files into this project's  data/  folder
       (or point load_sisfall_folder at the unzipped directory).
=============================================================================
"""

import os
import glob

import numpy as np

# Conversion factor from raw ADXL345 bits to g (gravity units).
# Range = +/-16 g, Resolution = 13 bits  ->  (2*16) / 2**13.
BITS_TO_G = (2 * 16) / (2 ** 13)   # = 32 / 8192 = 0.00390625


def load_sisfall_file(path):
    """
    Read ONE SisFall .txt recording and return (x, y, z) in g units.

    Parameters
    ----------
    path : str
        Path to a SisFall .txt file.

    Returns
    -------
    x, y, z : np.ndarray
        Acceleration along each axis, converted to g.
    """
    xs, ys, zs = [], [], []

    with open(path, "r") as f:
        for line in f:
            # Clean up: SisFall rows end with ';' and use ',' separators.
            line = line.strip().rstrip(";").strip()
            if not line:
                continue  # skip blank lines

            # Split on commas and take the first three numbers (ADXL345 x,y,z).
            parts = line.split(",")
            if len(parts) < 3:
                continue  # skip malformed lines safely

            try:
                raw_x = float(parts[0])
                raw_y = float(parts[1])
                raw_z = float(parts[2])
            except ValueError:
                continue  # skip any line with non-numeric junk

            xs.append(raw_x)
            ys.append(raw_y)
            zs.append(raw_z)

    # Convert lists -> numpy arrays and scale raw bits into g units.
    x = np.array(xs) * BITS_TO_G
    y = np.array(ys) * BITS_TO_G
    z = np.array(zs) * BITS_TO_G

    return x, y, z


def label_from_filename(path):
    """
    Work out the label from a SisFall filename.

    'F...' -> 1 (Fall),  'D...' -> 0 (Daily activity),  otherwise -> None.
    """
    name = os.path.basename(path)
    first = name[:1].upper()
    if first == "F":
        return 1
    if first == "D":
        return 0
    return None  # unknown naming -> caller decides what to do


def load_sisfall_folder(folder):
    """
    Load EVERY SisFall .txt file in a folder into our pipeline's format.

    Parameters
    ----------
    folder : str
        Directory containing SisFall .txt files (named F.. or D..).

    Returns
    -------
    recordings : list[tuple(np.ndarray, np.ndarray, np.ndarray)]
        One (x, y, z) tuple per file.
    labels : np.ndarray
        1 for falls, 0 for daily activities, aligned with `recordings`.
    """
    recordings = []
    labels = []

    # Find all .txt files in the folder, sorted for reproducibility.
    paths = sorted(glob.glob(os.path.join(folder, "*.txt")))

    for path in paths:
        label = label_from_filename(path)
        if label is None:
            # Filename does not start with F or D -> skip with a note.
            print(f"  (skipping {os.path.basename(path)}: unknown label)")
            continue

        x, y, z = load_sisfall_file(path)

        # Edge case: an empty or unreadable file -> skip it safely.
        if len(x) == 0:
            print(f"  (skipping {os.path.basename(path)}: no data rows)")
            continue

        recordings.append((x, y, z))
        labels.append(label)

    return recordings, np.array(labels)


# -----------------------------------------------------------------------------
# Quick self-test on the sample files shipped in data/.
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(here, "data")

    print(f"Loading SisFall-format files from: {data_dir}")
    recordings, labels = load_sisfall_folder(data_dir)

    print(f"\nLoaded {len(recordings)} recordings.")
    print(f"  falls (label 1):      {int(np.sum(labels == 1))}")
    print(f"  activities (label 0): {int(np.sum(labels == 0))}")

    if len(recordings) > 0:
        x, y, z = recordings[0]
        smv_peak = np.max(np.sqrt(x**2 + y**2 + z**2))
        print(f"\nFirst recording: {len(x)} samples, peak SMV ~ {smv_peak:.2f} g")
