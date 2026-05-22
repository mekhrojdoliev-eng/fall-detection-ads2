// =============================================================================
//  Slide deck generator for the Fall Detection project
//  Palette: Teal Trust (medical / care feel) - teal dominant, mint accent
// =============================================================================
const pptxgen = require("pptxgenjs");
const path = require("path");

const DIR = "/home/claude/fall-detection-ads";

// ---- Palette --------------------------------------------------------------
const TEAL = "028090";      // dominant
const SEAFOAM = "00A896";   // secondary
const MINT = "02C39A";      // accent
const DARK = "05323A";      // dark background for title/closing
const INK = "1E293B";       // body text
const MUTE = "64748B";      // muted captions
const LIGHT = "F4F9F9";     // light panel
const WHITE = "FFFFFF";

let pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";          // 13.3 x 7.5
pres.author = "Fall Detection Team";
pres.title = "Wearable Fall Detection";

const W = 13.3;

// Reusable shadow factory (never share shadow objects - skill pitfall #7)
const makeShadow = () => ({
  type: "outer", color: "000000", blur: 8, offset: 3, angle: 135, opacity: 0.18,
});

// Small helper: a numbered stage chip
function stageChip(slide, x, y, label, color) {
  slide.addShape(pres.shapes.OVAL, {
    x, y, w: 0.55, h: 0.55, fill: { color },
    shadow: makeShadow(),
  });
  slide.addText(label, {
    x, y, w: 0.55, h: 0.55, align: "center", valign: "middle",
    fontFace: "Arial", fontSize: 22, bold: true, color: WHITE, margin: 0,
  });
}

// =============================================================================
// SLIDE 1 — Title
// =============================================================================
{
  let s = pres.addSlide();
  s.background = { color: DARK };

  // Big heartbeat-style accent oval cluster (visual motif)
  s.addShape(pres.shapes.OVAL, { x: 11.2, y: -1.0, w: 3.2, h: 3.2, fill: { color: TEAL, transparency: 35 } });
  s.addShape(pres.shapes.OVAL, { x: 12.2, y: 5.2, w: 2.6, h: 2.6, fill: { color: MINT, transparency: 55 } });

  s.addText("ALGORITHMS FOR DATA SCIENCE — FINAL PROJECT", {
    x: 0.7, y: 1.2, w: 10, h: 0.4, fontFace: "Arial", fontSize: 14,
    bold: true, color: MINT, charSpacing: 2, margin: 0,
  });

  s.addText("Wearable Fall Detection", {
    x: 0.7, y: 1.8, w: 11.5, h: 1.1, fontFace: "Georgia", fontSize: 52,
    bold: true, color: WHITE, margin: 0,
  });
  s.addText("for Elderly Care", {
    x: 0.7, y: 2.85, w: 11.5, h: 0.9, fontFace: "Georgia", fontSize: 40,
    italic: true, color: SEAFOAM, margin: 0,
  });

  s.addText("Detecting falls in real time by chaining three classic algorithms — no black-box ML.", {
    x: 0.7, y: 4.0, w: 10.5, h: 0.6, fontFace: "Calibri", fontSize: 18,
    color: "CFE8E8", margin: 0,
  });

  // Pipeline mini-strip
  s.addText([
    { text: "Smoothing", options: { color: WHITE } },
    { text: "   ►   ", options: { color: MINT } },
    { text: "Peak Scan", options: { color: WHITE } },
    { text: "   ►   ", options: { color: MINT } },
    { text: "k-NN (k-d tree)", options: { color: WHITE } },
  ], { x: 0.7, y: 5.0, w: 11, h: 0.5, fontFace: "Consolas", fontSize: 16, bold: true, margin: 0 });

  s.addText("Presented by both partners  ·  Algorithms for Data Science", {
    x: 0.7, y: 6.7, w: 11, h: 0.4, fontFace: "Calibri", fontSize: 12,
    color: MUTE, margin: 0,
  });
}

// =============================================================================
// SLIDE 2 — Problem + Input & Edge Cases  (0:00 - 1:30)
// =============================================================================
{
  let s = pres.addSlide();
  s.background = { color: WHITE };

  s.addText("The Problem & The Data", {
    x: 0.6, y: 0.4, w: 12, h: 0.7, fontFace: "Georgia", fontSize: 34,
    bold: true, color: TEAL, margin: 0,
  });

  // Left card: problem
  s.addShape(pres.shapes.RECTANGLE, {
    x: 0.6, y: 1.4, w: 5.9, h: 5.4, fill: { color: LIGHT }, shadow: makeShadow(),
  });
  s.addShape(pres.shapes.RECTANGLE, { x: 0.6, y: 1.4, w: 0.12, h: 5.4, fill: { color: TEAL } });
  s.addText("Why it matters", {
    x: 0.9, y: 1.6, w: 5.4, h: 0.5, fontFace: "Arial", fontSize: 20, bold: true, color: INK, margin: 0,
  });
  s.addText([
    { text: "Falls are a leading cause of injury for elderly people.", options: { bullet: true, breakLine: true } },
    { text: "A fall that goes unnoticed (person living alone) can be life-threatening.", options: { bullet: true, breakLine: true } },
    { text: "A wearable chip is tiny — no room for a large neural network.", options: { bullet: true, breakLine: true } },
    { text: "Goal: decide FALL vs NORMAL ACTIVITY in real time, with cheap, explainable algorithms.", options: { bullet: true } },
  ], { x: 0.95, y: 2.2, w: 5.3, h: 4.4, fontFace: "Calibri", fontSize: 16, color: INK, paraSpaceAfter: 12, valign: "top", margin: 0 });

  // Right card: input & edge cases
  s.addShape(pres.shapes.RECTANGLE, {
    x: 6.8, y: 1.4, w: 5.9, h: 5.4, fill: { color: LIGHT }, shadow: makeShadow(),
  });
  s.addShape(pres.shapes.RECTANGLE, { x: 6.8, y: 1.4, w: 0.12, h: 5.4, fill: { color: MINT } });
  s.addText("Input & edge cases", {
    x: 7.1, y: 1.6, w: 5.4, h: 0.5, fontFace: "Arial", fontSize: 20, bold: true, color: INK, margin: 0,
  });
  s.addText([
    { text: "Input: 3 arrays x, y, z — acceleration per axis (units of g).", options: { bullet: true, breakLine: true } },
    { text: "Empty / very short recording → handled safely, no crash.", options: { bullet: true, breakLine: true } },
    { text: "Noise & jitter → smoothed away before any decision.", options: { bullet: true, breakLine: true } },
    { text: "Calm data → cheap gatekeeper skips the expensive stage.", options: { bullet: true, breakLine: true } },
    { text: "Datasets with this shape: SisFall, UMAFall, MobiAct.", options: { bullet: true } },
  ], { x: 7.15, y: 2.2, w: 5.3, h: 4.4, fontFace: "Calibri", fontSize: 16, color: INK, paraSpaceAfter: 12, valign: "top", margin: 0 });
}

// =============================================================================
// SLIDE 3 — The Algorithmic Chain (the pipeline)  (1:30 - 2:15)
// =============================================================================
{
  let s = pres.addSlide();
  s.background = { color: WHITE };

  s.addText("The Algorithmic Chain", {
    x: 0.6, y: 0.4, w: 12, h: 0.7, fontFace: "Georgia", fontSize: 34, bold: true, color: TEAL, margin: 0,
  });
  s.addText("Each stage's output is the next stage's input — that is the system.", {
    x: 0.6, y: 1.1, w: 12, h: 0.4, fontFace: "Calibri", fontSize: 16, italic: true, color: MUTE, margin: 0,
  });

  const cardY = 2.0, cardW = 3.7, cardH = 3.4, gap = 0.55;
  const xs = [0.6, 0.6 + cardW + gap, 0.6 + 2 * (cardW + gap)];
  const colors = [TEAL, SEAFOAM, MINT];
  const titles = ["STAGE A\nSmoothing", "STAGE B\nPeak Scan", "STAGE C\nk-NN Classify"];
  const bodies = [
    "Moving average over a sliding window removes sensor jitter.\n\nWorks on a contiguous array → cache-friendly (Lecture 1).",
    "SMV = √(x²+y²+z²), then a threshold scan finds impact spikes.\n\nCondenses the recording into a 4-number feature vector.",
    "A k-d tree finds the k most similar labelled recordings; they vote.\n\nSpatial search straight from Lecture 8.",
  ];

  for (let i = 0; i < 3; i++) {
    s.addShape(pres.shapes.RECTANGLE, {
      x: xs[i], y: cardY, w: cardW, h: cardH, fill: { color: LIGHT }, shadow: makeShadow(),
    });
    s.addShape(pres.shapes.RECTANGLE, { x: xs[i], y: cardY, w: cardW, h: 0.9, fill: { color: colors[i] } });
    s.addText(titles[i], {
      x: xs[i], y: cardY + 0.08, w: cardW, h: 0.78, align: "center", valign: "middle",
      fontFace: "Arial", fontSize: 17, bold: true, color: WHITE, margin: 0,
    });
    s.addText(bodies[i], {
      x: xs[i] + 0.25, y: cardY + 1.05, w: cardW - 0.5, h: cardH - 1.2,
      fontFace: "Calibri", fontSize: 14, color: INK, margin: 0,
    });

    // Arrow between cards
    if (i < 2) {
      s.addText("►", {
        x: xs[i] + cardW - 0.05, y: cardY + cardH / 2 - 0.3, w: gap + 0.1, h: 0.6,
        align: "center", valign: "middle", fontFace: "Arial", fontSize: 26, bold: true, color: MUTE, margin: 0,
      });
    }
  }

  // Hand-off labels below
  s.addText([
    { text: "A → B:  ", options: { bold: true, color: TEAL } },
    { text: "smoothed signal      ", options: { color: INK } },
    { text: "B → C:  ", options: { bold: true, color: MINT } },
    { text: "4-number feature vector  [max, min, range, std]", options: { color: INK } },
  ], { x: 0.6, y: 5.7, w: 12.2, h: 0.6, fontFace: "Consolas", fontSize: 15, align: "center", margin: 0 });
}

// =============================================================================
// SLIDE 4 — The signal (visual proof) + Big-O table  (2:15 - 3:30)
// =============================================================================
{
  let s = pres.addSlide();
  s.background = { color: WHITE };

  s.addText("What the System Sees + Complexity", {
    x: 0.6, y: 0.4, w: 12.2, h: 0.7, fontFace: "Georgia", fontSize: 32, bold: true, color: TEAL, margin: 0,
  });

  // Left: the SMV comparison image
  s.addImage({
    path: path.join(DIR, "signal_comparison.png"),
    x: 0.5, y: 1.3, w: 7.4, h: 2.7,
  });
  s.addText("A fall = free-fall dip then impact spike. Normal activity stays calm.", {
    x: 0.5, y: 4.0, w: 7.4, h: 0.4, fontFace: "Calibri", fontSize: 12, italic: true, color: MUTE, margin: 0,
  });

  // Big-O table (right)
  const tblX = 8.2;
  s.addText("Big-O per stage", {
    x: tblX, y: 1.3, w: 4.6, h: 0.4, fontFace: "Arial", fontSize: 18, bold: true, color: INK, margin: 0,
  });
  const rows = [
    [{ text: "Stage", options: { bold: true, color: WHITE, fill: { color: TEAL } } },
     { text: "Time", options: { bold: true, color: WHITE, fill: { color: TEAL } } },
     { text: "Space", options: { bold: true, color: WHITE, fill: { color: TEAL } } }],
    ["A · Smoothing", "Θ(n)", "Θ(n)"],
    ["B · Peak scan", "Θ(n)", "Θ(n)"],
    ["C · build tree", "Θ(N log N)", "Θ(N)"],
    ["C · query", "~Θ(log N)", "Θ(N)"],
  ];
  s.addTable(rows, {
    x: tblX, y: 1.8, w: 4.6, colW: [2.0, 1.5, 1.1],
    fontFace: "Calibri", fontSize: 14, color: INK, valign: "middle",
    border: { pt: 1, color: "D7E6E6" }, fill: { color: LIGHT }, rowH: 0.45,
  });

  // Bottleneck callout
  s.addShape(pres.shapes.RECTANGLE, { x: tblX, y: 4.4, w: 4.6, h: 2.3, fill: { color: DARK }, shadow: makeShadow() });
  s.addText("PRIMARY BOTTLENECK", {
    x: tblX + 0.25, y: 4.6, w: 4.1, h: 0.4, fontFace: "Arial", fontSize: 13, bold: true, color: MINT, charSpacing: 1, margin: 0,
  });
  s.addText("Stage C at scale. As stored examples N grows, nearest-neighbour search dominates. The k-d tree keeps it near log N — but only while the dimension stays low (curse of dimensionality, Lecture 8).", {
    x: tblX + 0.25, y: 5.05, w: 4.1, h: 1.5, fontFace: "Calibri", fontSize: 13, color: "DDEDED", margin: 0,
  });
}

// =============================================================================
// SLIDE 5 — Architectural justification + benchmark  (3:30 - 4:30)
// =============================================================================
{
  let s = pres.addSlide();
  s.background = { color: WHITE };

  s.addText("Why These Data Structures?", {
    x: 0.6, y: 0.4, w: 12, h: 0.7, fontFace: "Georgia", fontSize: 32, bold: true, color: TEAL, margin: 0,
  });

  // Left: justification rows
  const items = [
    ["k-d tree over brute force", "Brute force is Θ(N) per query; a balanced k-d tree prunes to ~Θ(log N) in low dimensions."],
    ["Array over Python list", "Contiguous memory → cache hits + SIMD (Lecture 1), not pointer-chasing."],
    ["Gatekeeper before Stage C", "Cheap Θ(n) threshold scan discards calm data so the costly search runs only on spikes."],
  ];
  let y = 1.4;
  for (let i = 0; i < items.length; i++) {
    s.addShape(pres.shapes.RECTANGLE, { x: 0.6, y, w: 6.2, h: 1.55, fill: { color: LIGHT }, shadow: makeShadow() });
    s.addShape(pres.shapes.RECTANGLE, { x: 0.6, y, w: 0.12, h: 1.55, fill: { color: SEAFOAM } });
    s.addText(items[i][0], { x: 0.95, y: y + 0.15, w: 5.7, h: 0.4, fontFace: "Arial", fontSize: 16, bold: true, color: TEAL, margin: 0 });
    s.addText(items[i][1], { x: 0.95, y: y + 0.6, w: 5.7, h: 0.85, fontFace: "Calibri", fontSize: 13.5, color: INK, margin: 0 });
    y += 1.75;
  }

  // Right: benchmark image + takeaway
  s.addImage({ path: path.join(DIR, "benchmark_plot.png"), x: 7.1, y: 1.4, w: 5.6, h: 3.6 });
  s.addShape(pres.shapes.RECTANGLE, { x: 7.1, y: 5.2, w: 5.6, h: 1.5, fill: { color: LIGHT }, shadow: makeShadow() });
  s.addShape(pres.shapes.RECTANGLE, { x: 7.1, y: 5.2, w: 0.12, h: 1.5, fill: { color: MINT } });
  s.addText([
    { text: "Honest trade-off: ", options: { bold: true, color: TEAL } },
    { text: "the k-d tree only wins past ~10,000 examples (8.4× at N=100k). For tiny data, brute force is simpler and faster. The right structure depends on the data size — not just the Big-O on the slide.", options: { color: INK } },
  ], { x: 7.4, y: 5.35, w: 5.1, h: 1.25, fontFace: "Calibri", fontSize: 13, margin: 0 });
}

// =============================================================================
// SLIDE 6 — Live demo + closing  (4:30 - 5:00)
// =============================================================================
{
  let s = pres.addSlide();
  s.background = { color: DARK };

  s.addShape(pres.shapes.OVAL, { x: -1.0, y: 5.0, w: 3.0, h: 3.0, fill: { color: TEAL, transparency: 45 } });
  s.addShape(pres.shapes.OVAL, { x: 11.6, y: -1.0, w: 3.0, h: 3.0, fill: { color: MINT, transparency: 55 } });

  s.addText("Live Demo", {
    x: 0.7, y: 0.5, w: 11, h: 0.8, fontFace: "Georgia", fontSize: 34, bold: true, color: WHITE, margin: 0,
  });

  // Terminal-style card showing the demo output
  s.addShape(pres.shapes.RECTANGLE, { x: 0.7, y: 1.5, w: 7.4, h: 4.6, fill: { color: "0A2026" }, shadow: makeShadow() });
  s.addText("$ python demo.py", {
    x: 0.95, y: 1.7, w: 7, h: 0.4, fontFace: "Consolas", fontSize: 15, bold: true, color: MINT, margin: 0,
  });
  s.addText([
    { text: "Training on 80 recordings (40 falls, 40 activities)", options: { breakLine: true, color: "CFE8E8" } },
    { text: "", options: { breakLine: true } },
    { text: "ACCURACY: 100.0% (40/40 unseen recordings)", options: { breakLine: true, color: WHITE, bold: true } },
    { text: "  caught falls .......... 20", options: { breakLine: true, color: "CFE8E8" } },
    { text: "  missed falls .......... 0", options: { breakLine: true, color: "CFE8E8" } },
    { text: "  false alarms ......... 0", options: { breakLine: true, color: "CFE8E8" } },
    { text: "", options: { breakLine: true } },
    { text: "NEW FALL → peaks: 8 → votes [1,1,1]", options: { breakLine: true, color: MINT } },
    { text: "FINAL DECISION: FALL DETECTED", options: { color: WHITE, bold: true } },
  ], { x: 0.95, y: 2.2, w: 7, h: 3.7, fontFace: "Consolas", fontSize: 13.5, margin: 0 });

  // Right: takeaways
  s.addText("What to remember", {
    x: 8.4, y: 1.6, w: 4.3, h: 0.5, fontFace: "Arial", fontSize: 19, bold: true, color: MINT, margin: 0,
  });
  s.addText([
    { text: "3 chained algorithms: smoothing → peak scan → k-NN.", options: { bullet: true, breakLine: true } },
    { text: "Output of each stage feeds the next.", options: { bullet: true, breakLine: true } },
    { text: "k-d tree (Lecture 8) is the bottleneck and the smart fix.", options: { bullet: true, breakLine: true } },
    { text: "Right structure depends on data size, not just Big-O.", options: { bullet: true } },
  ], { x: 8.4, y: 2.2, w: 4.3, h: 3.4, fontFace: "Calibri", fontSize: 15, color: "DDEDED", paraSpaceAfter: 12, margin: 0 });

  s.addText("Thank you — questions?", {
    x: 8.4, y: 5.8, w: 4.3, h: 0.6, fontFace: "Georgia", fontSize: 20, italic: true, bold: true, color: WHITE, margin: 0,
  });
}

pres.writeFile({ fileName: path.join(DIR, "fall_detection_slides.pptx") })
  .then(() => console.log("Saved fall_detection_slides.pptx"));
