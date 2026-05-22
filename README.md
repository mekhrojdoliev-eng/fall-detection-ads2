# Wearable Fall Detection for Elderly Care

**Algorithms for Data Science — Final Project (Algorithmic Systems Design)**

A wearable sensor system that detects when an elderly person falls, by chaining
**three classic algorithms** into one pipeline. No machine-learning black box —
every stage is an algorithm and data structure straight from the course.

---

## 1. The Problem

Falls are a leading cause of injury for elderly people, and a fall that goes
unnoticed (for example, if the person lives alone) can be life-threatening.
A wearable device records acceleration; our system reads that signal and decides,
in real time, whether a **fall** just happened or it was just **normal daily
activity** (walking, sitting down, etc.).

We are **not** allowed the computational luxury of a large neural network on a
tiny wearable chip — so we solve it with efficient, explainable algorithms.

---

## 2. Data Input & Edge Cases

**Input:** three equal-length arrays `x, y, z` — acceleration along each axis,
in units of *g* (1 g ≈ 9.81 m/s², the pull of gravity at rest).

**Edge cases the system handles:**

- **Empty recording** → every stage returns safely, predicts "not a fall".
- **Very short recording** (window bigger than the signal) → the smoothing
  window automatically shrinks instead of crashing.
- **Noise / jitter** → Stage A smooths it out before any decision is made.
- **More neighbours requested than training points** → Stage C clamps `k`.
- **Calm data** → Stage B's cheap gatekeeper short-circuits and skips the
  expensive Stage C entirely.

> **Two ways to run — synthetic OR real data:**
> - `python demo.py` uses *synthetic* recordings (instant, no download).
> - `python demo_real.py` uses *real* **SisFall** `.txt` files from `data/`.
>   Two sample files ship already; drop in 20-40 real SisFall files for a
>   proper train/test split. The loader (`src/sisfall_loader.py`) converts
>   the raw sensor bits to g and reads the label from the filename
>   (`F..` = fall, `D..` = activity). The rest of the pipeline is identical.
> Other datasets with the same shape: **UMAFall, MobiAct**.

---

## 3. The Algorithmic Chain

```
   RAW (x, y, z) accelerometer
            |
            v
  +------------------------+
  | STAGE A: Smoothing     |   moving average / sliding window
  | (moving_average)       |   removes jitter
  +------------------------+
            |  smoothed signal
            v
  +------------------------+
  | STAGE B: Peak Scan     |   SMV = sqrt(x^2+y^2+z^2)
  | (detect_candidates)    |   + threshold scan
  +------------------------+
            |  4-number feature vector  [max, min, range, std]
            v
  +------------------------+
  | STAGE C: k-NN          |   k-d tree nearest-neighbour search
  | (KDTree + classify)    |   majority vote of k neighbours
  +------------------------+
            |
            v
     FALL (1)  /  NOT FALL (0)
```

### The data hand-offs (the heart of the rubric)

- **A → B:** Stage A outputs a *smoothed array*. Stage B runs the SMV
  computation and threshold scan on that clean signal, so random noise can't
  trigger a false impact.
- **B → C:** Stage B condenses thousands of raw samples into **one small
  4-number feature vector**. That vector becomes the *query point* dropped into
  the k-d tree, which finds the most similar already-labelled recordings.

---

## 4. Complexity Analysis (Big-O / Θ)

Let `n` = samples in one recording, `N` = number of training recordings,
`d` = feature dimensions (here d = 4), `k` = neighbours.

| Stage | Algorithm | Time | Space | Data structure |
|-------|-----------|------|-------|----------------|
| A | Moving average | Θ(n) | Θ(n) | Contiguous NumPy array (cache locality) |
| B | SMV + threshold scan | Θ(n) | Θ(n) | Array (single linear pass) |
| C — build | k-d tree construction | Θ(N log N) | Θ(N) | **k-d tree** |
| C — query | k-NN with pruning | ~Θ(log N) low-dim | Θ(N) | **k-d tree** |

**System bottleneck:** Stage C at scale. When `N` (stored examples) grows large,
nearest-neighbour search dominates. The k-d tree keeps it near `log N` in low
dimensions — but if we used many features (high `d`), pruning weakens and it
degrades toward brute-force `Θ(N·d)` (the **curse of dimensionality** from
Lecture 8). We deliberately keep only 4 features to stay in the k-d tree's
"good" regime.

---

## 5. Architectural Justification

**Why a k-d tree over a brute-force scan (Stage C)?**
Brute force compares the query to all `N` points: `Θ(N)` per query. A balanced
k-d tree prunes whole regions and answers in ~`Θ(log N)` for low dimensions.
Our benchmark shows the crossover clearly (see below).

**Why a contiguous array over a Python list (Stages A & B)?**
Arrays give *locality of reference* (Lecture 1): data lined up in memory means
cache hits and SIMD vectorisation, instead of pointer-chasing through a list.

**Why a cheap gatekeeper before Stage C?**
Stage B's threshold scan is `Θ(n)` and throws away calm data instantly, so the
more expensive k-d tree search only runs on genuinely suspicious spikes — the
same "fast filter before the expensive check" idea as the bank-fraud topic in
the project brief.

### Benchmark: k-d tree vs brute force (real numbers from `benchmark.py`)

| N (training points) | Brute force | k-d tree | Speed-up |
|---------------------|-------------|----------|----------|
| 100 | ~11 µs | ~104 µs | 0.1× |
| 1,000 | ~39 µs | ~209 µs | 0.2× |
| 10,000 | ~306 µs | ~307 µs | 1.0× (break-even) |
| 100,000 | ~3,242 µs | ~384 µs | **8.4×** |

**Honest takeaway:** the k-d tree has build/traversal overhead, so for *small*
datasets brute force is actually faster. The tree wins decisively only past
~10,000 examples. This is exactly the kind of trade-off Lecture 8 warned about —
the right structure depends on the data size, not just the asymptotic Big-O on
the slide.

---

## 6. Results (honest)

On 40 unseen synthetic recordings the pipeline scores **100% accuracy**.

> ⚠️ **We do not oversell this.** The synthetic data is cleanly separable by
> design, so high accuracy is expected. On messy real-world data (e.g. SisFall),
> accuracy would be lower and tuning the threshold and `k` would matter. The
> point of this project is the **algorithmic pipeline and complexity analysis**,
> not a state-of-the-art accuracy claim.

---

## 7. How to Run

```bash
pip install -r requirements.txt

python demo.py          # synthetic data: train, evaluate, walk through one fall
python demo_real.py     # REAL SisFall data from data/ folder
python benchmark.py     # k-d tree vs brute-force timing table
python make_visuals.py  # generate the two plots for the slides
```

Each module also self-tests when run directly, e.g. `python src/classifier.py`.

### Getting the real SisFall data

1. Search **"SisFall dataset"** and download it from the official source.
2. Unzip it — you get folders of `.txt` files named like `F01_...`, `D05_...`.
3. Copy 20-40 of those `.txt` files into this project's `data/` folder.
4. Run `python demo_real.py`.

The loader handles the conversion automatically: SisFall stores raw sensor
bits, and we convert to g with the factor `(2 x 16) / 2^13` for the ADXL345
sensor (±16 g, 13-bit). Files are sampled at 200 Hz.

---

## 8. Project Structure

```
fall-detection-ads/
├── README.md               <- this file
├── requirements.txt
├── demo.py                 <- synthetic-data demo (instant)
├── demo_real.py            <- REAL SisFall-data demo
├── benchmark.py            <- k-d tree vs brute force timing
├── make_visuals.py         <- generates the slide plots
├── signal_comparison.png   <- fall vs activity SMV plot
├── benchmark_plot.png      <- scaling plot
├── data/                   <- SisFall .txt files (2 samples ship here)
└── src/
    ├── smoothing.py        <- STAGE A: moving average
    ├── peak_detection.py   <- STAGE B: SMV + threshold + features
    ├── classifier.py       <- STAGE C: k-d tree + k-NN (from scratch)
    ├── data_generator.py   <- synthetic SisFall-like data
    ├── sisfall_loader.py   <- reads REAL SisFall .txt files
    └── pipeline.py         <- chains A -> B -> C
```

---

## 9. What We Learned

The three algorithms map directly onto the course:
**moving average** (Lecture 1 — vectorisation & cache locality),
**linear threshold scan** (the cheap gatekeeper), and
**k-d tree nearest-neighbour search** (Lecture 8 — spatial data structures).
The biggest lesson: the *right data structure depends on the data*. A k-d tree
is not automatically better than brute force — it only pays off once the dataset
is large enough, and it relies on the dimension staying low.
