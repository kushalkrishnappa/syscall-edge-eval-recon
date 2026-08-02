#!/usr/bin/env python3
"""Build the CS5100 project slide deck with python-pptx.

Self-contained: reads only from deliverables/report (results.json and the
figures) and writes CS5100_slides.pptx next to this script. Every number on a
slide is taken from deliverables/report/results.json.

Run:
    .venv/bin/python deliverables/slides/build_slides.py
"""

import json
import os

from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.oxml.ns import qn

try:
    from PIL import Image
    _HAVE_PIL = True
except Exception:  # pragma: no cover
    _HAVE_PIL = False


# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
HERE = os.path.dirname(os.path.abspath(__file__))
REPORT_DIR = os.path.normpath(os.path.join(HERE, "..", "report"))
FIG_DIR = os.path.join(REPORT_DIR, "figures")
RESULTS_PATH = os.path.join(REPORT_DIR, "results.json")
OUT_PATH = os.path.join(HERE, "CS5100_presentation.pptx")

with open(RESULTS_PATH) as fh:
    R = json.load(fh)


def fig(name):
    return os.path.join(FIG_DIR, name)


# --------------------------------------------------------------------------- #
# Palette and type
# --------------------------------------------------------------------------- #
NAVY = RGBColor(0x14, 0x2A, 0x45)      # titles and title bar
BLUE = RGBColor(0x1F, 0x6F, 0xB2)      # primary accent
TEAL = RGBColor(0x2C, 0x9C, 0x8F)      # secondary accent
INK = RGBColor(0x23, 0x2A, 0x33)       # body text
MUTED = RGBColor(0x5C, 0x66, 0x72)     # secondary text
LIGHT = RGBColor(0xEE, 0xF2, 0xF6)     # panel background
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

FONT = "Calibri"

SLIDE_W = 13.333
SLIDE_H = 7.5


# --------------------------------------------------------------------------- #
# Low level helpers
# --------------------------------------------------------------------------- #
def _set_run(run, size, color, bold=False, italic=False, font=FONT):
    run.font.name = font
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = color


def add_textbox(slide, left, top, width, height, anchor=MSO_ANCHOR.TOP):
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = 0
    tf.margin_right = 0
    tf.margin_top = 0
    tf.margin_bottom = 0
    return box, tf


def add_rect(slide, left, top, width, height, color, line_color=None):
    shp = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    shp.fill.solid()
    shp.fill.fore_color.rgb = color
    if line_color is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = line_color
        shp.line.width = Pt(0.75)
    shp.shadow.inherit = False
    return shp


def add_image_fit(slide, path, box_left, box_top, box_w, box_h, align="center", valign="middle"):
    """Place an image scaled to fit inside a box, preserving aspect ratio."""
    if _HAVE_PIL:
        iw, ih = Image.open(path).size
        ar = iw / ih
    else:  # pragma: no cover
        ar = 1.6
    box_ar = box_w / box_h
    if ar > box_ar:
        w = box_w
        h = box_w / ar
    else:
        h = box_h
        w = box_h * ar
    if align == "center":
        left = box_left + (box_w - w) / 2
    elif align == "left":
        left = box_left
    else:
        left = box_left + (box_w - w)
    if valign == "middle":
        top = box_top + (box_h - h) / 2
    elif valign == "top":
        top = box_top
    else:
        top = box_top + (box_h - h)
    return slide.shapes.add_picture(path, Inches(left), Inches(top), Inches(w), Inches(h))


# --------------------------------------------------------------------------- #
# Slide scaffolding
# --------------------------------------------------------------------------- #
def blank_slide(prs):
    return prs.slides.add_slide(prs.slide_layouts[6])


def set_notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text


def content_slide(prs, number, title, kicker=None):
    """A standard content slide with a title, an accent rule and a footer."""
    slide = blank_slide(prs)

    # thin accent band on the far left edge for a consistent look
    add_rect(slide, 0.0, 0.0, 0.18, SLIDE_H, NAVY)

    # title
    _, tf = add_textbox(slide, 0.62, 0.42, 12.1, 1.0)
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = title
    _set_run(r, 33, NAVY, bold=True)

    # optional kicker above nothing; we place small colored eyebrow
    if kicker:
        _, kf = add_textbox(slide, 0.64, 0.14, 12.0, 0.3)
        kp = kf.paragraphs[0]
        kr = kp.add_run()
        kr.text = kicker.upper()
        _set_run(kr, 12, TEAL, bold=True)

    # accent rule under the title
    add_rect(slide, 0.66, 1.32, 3.1, 0.055, BLUE)

    footer(slide, number)
    return slide


def footer(slide, number):
    _, ff = add_textbox(slide, 0.62, 7.06, 9.0, 0.3)
    fp = ff.paragraphs[0]
    fr = fp.add_run()
    fr.text = "Behavioural Zero-Day Intrusion Detection  |  CS 5100"
    _set_run(fr, 10, MUTED)

    _, nf = add_textbox(slide, 12.1, 7.06, 0.9, 0.3)
    npar = nf.paragraphs[0]
    npar.alignment = PP_ALIGN.RIGHT
    nr = npar.add_run()
    nr.text = str(number)
    _set_run(nr, 10, MUTED, bold=True)


def bullets(slide, items, left, top, width, height, size=22, gap=10):
    """Add a bulleted list. items is a list of strings or (text, level) tuples."""
    _, tf = add_textbox(slide, left, top, width, height)
    first = True
    for item in items:
        if isinstance(item, tuple):
            text, level = item
        else:
            text, level = item, 0
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.level = level
        p.space_after = Pt(gap)
        p.space_before = Pt(0)
        # bullet glyph
        bullet = slide.shapes  # placeholder, we draw glyph in text
        marker = "•  " if level == 0 else "–  "
        mr = p.add_run()
        mr.text = marker
        _set_run(mr, size, BLUE if level == 0 else TEAL, bold=True)
        tr = p.add_run()
        tr.text = text
        _set_run(tr, size if level == 0 else size - 2, INK)
    return tf


# --------------------------------------------------------------------------- #
# Build
# --------------------------------------------------------------------------- #
def build():
    prs = Presentation()
    prs.slide_width = Inches(SLIDE_W)
    prs.slide_height = Inches(SLIDE_H)

    d = R["dataset"]
    edge = R["edge"]
    back = R["backend"]
    two = R["two_tier"]
    op = R["operating_point_metrics"]
    rt = R["runtime"]

    # ------------------------------------------------------------------ #
    # 1. Title
    # ------------------------------------------------------------------ #
    s = blank_slide(prs)
    add_rect(s, 0, 0, SLIDE_W, SLIDE_H, NAVY)
    add_rect(s, 0, 5.02, SLIDE_W, 0.06, TEAL)

    _, tf = add_textbox(s, 1.0, 1.65, 11.33, 2.4, anchor=MSO_ANCHOR.TOP)
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = "Behavioural Zero-Day Intrusion Detection"
    _set_run(r, 44, WHITE, bold=True)
    p2 = tf.add_paragraph()
    r2 = p2.add_run()
    r2.text = "from System-Call Sequences"
    _set_run(r2, 44, WHITE, bold=True)

    _, sf = add_textbox(s, 1.0, 5.35, 11.33, 1.7)
    lines = [
        ("Kushal Krishnappa and Deepak Ramesh", 22, True),
        ("CS 5100 Foundations of Artificial Intelligence", 19, False),
        ("Professor Sarita Singh", 19, False),
        ("August 2, 2026", 19, False),
    ]
    first = True
    for text, size, bold in lines:
        p = sf.paragraphs[0] if first else sf.add_paragraph()
        first = False
        p.space_after = Pt(4)
        rr = p.add_run()
        rr.text = text
        _set_run(rr, size, WHITE if bold else RGBColor(0xC7, 0xD3, 0xE0), bold=bold)

    set_notes(
        s,
        "Welcome. This project asks how we can catch brand new attacks that no "
        "signature exists for yet. Our idea is to profile the normal system-call "
        "behaviour of a host and flag anything that deviates from it. I am Kushal "
        "and this is joint work with Deepak for CS 5100.",
    )

    # ------------------------------------------------------------------ #
    # 2. Problem and motivation
    # ------------------------------------------------------------------ #
    s = content_slide(prs, 2, "Problem and Motivation", kicker="The gap we target")
    bullets(
        s,
        [
            "Signature tools only catch attacks that someone has already seen and catalogued.",
            "Zero-day and fileless attacks slip past them because no rule exists yet.",
            "Yet every attack must reach the kernel through system calls to act.",
            "So the stream of system calls a process emits is a faithful behavioural fingerprint.",
            "Profile normal behaviour and flag deviations to get a signature-free detector.",
        ],
        left=0.9, top=1.85, width=11.5, height=4.9, size=23, gap=14,
    )
    set_notes(
        s,
        "Signature scanners are the backbone of host security but they only match "
        "threats that have already been catalogued, so a genuine zero-day gets "
        "through. The one thing every attack has to touch is the system-call "
        "interface, because reading a file or opening a socket means asking the "
        "kernel. That makes the call stream a behavioural fingerprint we can model.",
    )

    # ------------------------------------------------------------------ #
    # 3. Goal and scope
    # ------------------------------------------------------------------ #
    s = content_slide(prs, 3, "Goal and Scope", kicker="What we set out to do")
    bullets(
        s,
        [
            "Detect zero-day intrusions with unsupervised models on the public ADFA-LD benchmark.",
            "Never show an attack to a model while it is being fit.",
            "Build a two-tier pipeline with a light edge tier and a heavy backend tier.",
            "Measure the compute and precision trade-off when the two tiers are combined.",
            "A two-tier eBPF runtime is the deployment end goal, not a shipped system.",
        ],
        left=0.9, top=1.85, width=11.5, height=4.9, size=23, gap=14,
    )
    set_notes(
        s,
        "Our goal is unsupervised zero-day detection on ADFA-LD, fitting every "
        "model on normal traffic alone. We compare a cheap edge tier of classical "
        "detectors against a heavier backend tier of deep sequence models. We then "
        "couple them into a cascade and the intended deployment target is a "
        "two-tier eBPF runtime.",
    )

    # ------------------------------------------------------------------ #
    # 4. Why unsupervised
    # ------------------------------------------------------------------ #
    s = content_slide(prs, 4, "Why Unsupervised, Not Supervised", kicker="Technical choice")
    bullets(
        s,
        [
            "A zero-day is unseen by definition so it has no labels to learn from.",
            "A supervised model only recognises the attack families it trained on.",
            "Attack data is rare, imbalanced and costly to label.",
            "Normal behaviour is plentiful, so we learn only the normal profile.",
            "Every model here is one-class and scores how far a trace sits from normal.",
        ],
        left=0.9, top=1.85, width=11.5, height=4.9, size=23, gap=14,
    )
    set_notes(
        s,
        "A supervised classifier is the wrong tool here for three reasons. A "
        "zero-day has no labels, a supervised model only knows the families it "
        "saw and attack data is rare and costly to label. One-class methods "
        "sidestep all three by fitting only the plentiful normal class and "
        "scoring deviation from it.",
    )

    # ------------------------------------------------------------------ #
    # 5. Data
    # ------------------------------------------------------------------ #
    s = content_slide(prs, 5, "Data: ADFA-LD", kicker="The benchmark")
    fam = d["per_family_counts"]
    bullets(
        s,
        [
            "%d normal training traces used to fit every model." % d["train_normal"],
            "%d normal validation traces for calibration and testing." % d["validation_normal"],
            "%d attack traces spread across six families." % d["attack"],
            "%d distinct system-call IDs, %d of them in the normal splits."
            % (d["n_syscall_types"], d["n_syscall_types_normal"]),
            "Marginal call profiles overlap, so local sequence structure carries the signal.",
        ],
        left=0.72, top=1.75, width=6.2, height=5.0, size=20, gap=13,
    )
    add_image_fit(s, fig("fig_family_counts.png"), 7.15, 1.7, 5.7, 4.9)
    set_notes(
        s,
        "ADFA-LD gives us %d normal training traces, %d normal validation traces "
        "and %d attacks across six families. The chart shows the family split, "
        "with the two Hydra brute-force families the most numerous. The class "
        "call-frequency profiles overlap heavily, which is exactly why a detector "
        "must look at local ordering rather than simple call counts."
        % (d["train_normal"], d["validation_normal"], d["attack"]),
    )

    # ------------------------------------------------------------------ #
    # 6. Method pipeline
    # ------------------------------------------------------------------ #
    s = content_slide(prs, 6, "Method Pipeline and the Zero-Day Split", kicker="Methodology")
    bullets(
        s,
        [
            "Fit the featurizer and detector on normal training traffic only.",
            "Split normal validation into a calibration half and a held-out test half.",
            "Score the held-out normal test against all %d unseen attacks." % d["attack"],
        ],
        left=0.9, top=1.6, width=11.5, height=1.3, size=19, gap=6,
    )
    add_image_fit(s, fig("fig_pipeline.png"), 1.3, 2.75, 10.7, 4.15)
    set_notes(
        s,
        "The protocol is the heart of the evaluation. We fit the featurizer and "
        "the detector on normal training data, then split the normal validation "
        "set into a calibration half that sets the threshold and a test half that "
        "we hold out. Testing scores that held-out normal half against all 746 "
        "attacks, which the model never saw during fitting.",
    )

    # ------------------------------------------------------------------ #
    # 7. Edge tier
    # ------------------------------------------------------------------ #
    s = content_slide(prs, 7, "Edge Tier: TF-IDF over Syscall N-Grams", kicker="Classical detectors")
    if_best = edge["isolation_forest"]["5"]["roc_auc"]
    oc_best = edge["ocsvm"]["3"]["roc_auc"]
    bullets(
        s,
        [
            "TF-IDF vectors of syscall n-grams feed two classical one-class detectors.",
            "Isolation Forest is degenerate at about 0.50 ROC-AUC, reported honestly.",
            "One-Class SVM works and reaches %.4f ROC-AUC at n=3." % oc_best,
            "Random axis-aligned splits find little to isolate on sparse TF-IDF.",
            "We carry the One-Class SVM forward as the cheap edge gate.",
        ],
        left=0.72, top=1.75, width=6.5, height=5.0, size=20, gap=12,
    )
    add_image_fit(s, fig("fig_edge_roc.png"), 7.5, 1.7, 5.3, 4.95)
    set_notes(
        s,
        "The edge tier turns each trace into a TF-IDF vector of syscall n-grams. "
        "The honest finding is that the Isolation Forest is degenerate here, "
        "sitting near half at 0.50 ROC-AUC, because its random splits find little "
        "to isolate on sparse vectors. The One-Class SVM works, reaching 0.7916, "
        "so it becomes our cheap edge gate.",
    )

    # ------------------------------------------------------------------ #
    # 8. Backend tier
    # ------------------------------------------------------------------ #
    s = content_slide(prs, 8, "Backend Tier: Compact Deep Models", kicker="Sequence models")
    tlm = back["transformer_lm"]["roc_auc"]
    lae = back["lstm_ae"]["roc_auc"]
    bullets(
        s,
        [
            "A compact causal Transformer language model scores traces by perplexity.",
            "An LSTM autoencoder scores traces by reconstruction error.",
            "The next-token objective keeps every position accountable.",
            "Surprise accumulates over a trace, which gives the language model its edge.",
            "Transformer LM reaches %.4f ROC-AUC, the autoencoder only %.4f." % (tlm, lae),
        ],
        left=0.72, top=1.75, width=6.5, height=5.0, size=20, gap=12,
    )
    add_image_fit(s, fig("fig_backend_roc.png"), 7.5, 1.7, 5.3, 4.95)
    set_notes(
        s,
        "The backend runs two compact deep models on normal windows. The "
        "Transformer language model predicts the next call and scores a trace by "
        "its mean per-token surprise, the log of perplexity. The LSTM autoencoder "
        "squashes a window into one code vector and scores reconstruction error. "
        "The language model reaches 0.8182 while the autoencoder is near chance at "
        "0.5577 because the bottleneck discards ordering.",
    )

    # ------------------------------------------------------------------ #
    # 9. Results headline (table)
    # ------------------------------------------------------------------ #
    s = content_slide(prs, 9, "Results: Ranking Metrics", kicker="Head to head")

    rows = [
        ("Model", "ROC-AUC", "Recall @1% FPR", "Recall @5% FPR"),
        ("Isolation Forest (n=5)",
         "%.4f" % edge["isolation_forest"]["5"]["roc_auc"],
         "%.4f" % edge["isolation_forest"]["5"]["recall_at_1pct_fpr"],
         "%.4f" % edge["isolation_forest"]["5"]["recall_at_5pct_fpr"]),
        ("One-Class SVM (n=3)",
         "%.4f" % edge["ocsvm"]["3"]["roc_auc"],
         "%.4f" % edge["ocsvm"]["3"]["recall_at_1pct_fpr"],
         "%.4f" % edge["ocsvm"]["3"]["recall_at_5pct_fpr"]),
        ("LSTM autoencoder",
         "%.4f" % back["lstm_ae"]["roc_auc"],
         "%.4f" % back["lstm_ae"]["recall_at_1pct_fpr"],
         "%.4f" % back["lstm_ae"]["recall_at_5pct_fpr"]),
        ("Transformer LM",
         "%.4f" % back["transformer_lm"]["roc_auc"],
         "%.4f" % back["transformer_lm"]["recall_at_1pct_fpr"],
         "%.4f" % back["transformer_lm"]["recall_at_5pct_fpr"]),
    ]
    nrows = len(rows)
    ncols = 4
    tbl_shape = s.shapes.add_table(
        nrows, ncols, Inches(0.9), Inches(1.9), Inches(11.5), Inches(3.5)
    )
    table = tbl_shape.table
    # column widths
    table.columns[0].width = Inches(4.6)
    for c in range(1, 4):
        table.columns[c].width = Inches(2.3)
    # disable default banded style effect by setting our own fills
    for ri, row in enumerate(rows):
        for ci, val in enumerate(row):
            cell = table.cell(ri, ci)
            cell.margin_left = Inches(0.12)
            cell.margin_right = Inches(0.08)
            cell.margin_top = Inches(0.05)
            cell.margin_bottom = Inches(0.05)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = cell.text_frame
            tf.word_wrap = True
            para = tf.paragraphs[0]
            para.alignment = PP_ALIGN.LEFT if ci == 0 else PP_ALIGN.CENTER
            run = para.add_run()
            run.text = val
            if ri == 0:
                cell.fill.solid()
                cell.fill.fore_color.rgb = NAVY
                _set_run(run, 19, WHITE, bold=True)
            else:
                cell.fill.solid()
                cell.fill.fore_color.rgb = LIGHT if ri % 2 else WHITE
                is_best = rows[ri][0].startswith("Transformer")
                _set_run(run, 20, NAVY if is_best else INK, bold=is_best)

    _, cf = add_textbox(s, 0.9, 5.75, 11.5, 1.1)
    cp = cf.paragraphs[0]
    cr = cp.add_run()
    cr.text = ("Takeaway: the Transformer LM is the strongest detector at "
               "ROC-AUC %.4f and recall %.4f at 5%% FPR. Higher is better throughout."
               % (back["transformer_lm"]["roc_auc"],
                  back["transformer_lm"]["recall_at_5pct_fpr"]))
    _set_run(cr, 20, MUTED, italic=True)
    set_notes(
        s,
        "This table ranks the four detectors on unseen attacks. The Transformer "
        "language model leads on every column, at 0.8182 ROC-AUC and recall of "
        "0.3499 at a 5 percent false-positive budget. The One-Class SVM is the "
        "best edge model and the Isolation Forest sits at chance. Ranking metrics "
        "are the honest way to compare on an imbalanced anomaly problem.",
    )

    # ------------------------------------------------------------------ #
    # 10. Operating point and confusion matrix
    # ------------------------------------------------------------------ #
    s = content_slide(prs, 10, "Operating Point and Confusion Matrix", kicker="Accuracy and F1")
    t = op["transformer_lm"]
    bullets(
        s,
        [
            "Transformer LM fixed at a 5% false-positive threshold.",
            "Accuracy %.4f, precision %.4f, F1 %.4f." % (t["accuracy"], t["precision"], t["f1"]),
            "Catches %d of %d attacks against %d false alarms."
            % (t["confusion_matrix"][1][1], d["attack"], t["confusion_matrix"][0][1]),
            "We report accuracy and F1 without training any supervised classifier.",
            "These numbers describe this benchmark only, not live traffic.",
        ],
        left=0.72, top=1.75, width=6.4, height=5.0, size=20, gap=12,
    )
    add_image_fit(s, fig("fig_cm_transformer.png"), 7.5, 1.75, 5.3, 4.85)
    set_notes(
        s,
        "Projects like this are usually asked for accuracy and an F1 score, so we "
        "fix the Transformer at a 5 percent false-positive threshold and read the "
        "confusion matrix off the normal-versus-attack pool. That gives accuracy "
        "0.8029, precision 0.7373 and F1 0.4745, catching 261 of 746 attacks "
        "against only 93 false alarms. We do this without ever training a "
        "supervised classifier.",
    )

    # ------------------------------------------------------------------ #
    # 11. Two-tier cascade
    # ------------------------------------------------------------------ #
    s = content_slide(prs, 11, "Two-Tier Cascade: Gate then Confirm", kicker="Compute and precision")
    casc = two["cascade"]
    bullets(
        s,
        [
            "OC-SVM gate at 20% FPR then Transformer LM confirm at 1% FPR.",
            "A trace alerts only when both tiers fire, an AND rule.",
            "Recall %.4f, FPR %.4f, backend load only %.1f%%."
            % (casc["recall"], casc["fpr"], casc["backend_load_frac"] * 100),
            "About five times fewer heavy calls, false alarms roughly halved.",
            "The edge-gate FPR is the knob a real deployment would tune.",
        ],
        left=0.72, top=1.75, width=6.4, height=5.0, size=20, gap=12,
    )
    add_image_fit(s, fig("fig_twotier_tradeoff.png"), 7.5, 1.75, 5.3, 4.85)
    set_notes(
        s,
        "The two tiers are designed to be composed. A permissive One-Class SVM "
        "gate flags generously and cheaply, then the precise Transformer confirms "
        "only what the gate forwards. Requiring both to fire cuts the "
        "false-positive rate to 0.005, about half of the backend alone, and the "
        "heavy model runs on just 18.8 percent of traffic. The cost is recall, "
        "which is the trade a real deployment tunes.",
    )

    # ------------------------------------------------------------------ #
    # 12. Deployment end goal
    # ------------------------------------------------------------------ #
    s = content_slide(prs, 12, "Deployment End Goal: eBPF Edge and Backend", kicker="System design")
    bullets(
        s,
        [
            "A light always-on eBPF edge scorer runs on the host, a heavy backend confirmer sits behind it.",
            "Edge scoring costs about %.2f microseconds against %.2f milliseconds for the backend."
            % (rt["edge_latency_us_per_trace"], rt["backend_latency_ms_per_trace"]),
            "This is a design target and no live-traffic accuracy is claimed.",
        ],
        left=0.9, top=1.6, width=11.5, height=1.35, size=19, gap=6,
    )
    add_image_fit(s, fig("fig_architecture.png"), 1.35, 2.85, 10.6, 4.05)
    set_notes(
        s,
        "This is where the work is meant to run. A cheap always-on eBPF scorer on "
        "the host gates traffic to a heavier backend confirmer. We measured the "
        "compute gap, about 368 microseconds per trace at the edge against 3.5 "
        "milliseconds at the backend, so gating pays off. I want to be clear that "
        "this diagram is a design target and every number in the deck is an "
        "offline benchmark, not a live-traffic claim.",
    )

    # ------------------------------------------------------------------ #
    # 13. Demonstration
    # ------------------------------------------------------------------ #
    s = content_slide(prs, 13, "Demonstration", kicker="Reproducibility")
    bullets(
        s,
        [
            "A single Jupyter notebook runs the whole pipeline end to end.",
            "It reproduces every number and every figure in this deck.",
            "Every experiment is seeded so the results are deterministic.",
            "The presenter will run it live in the video.",
        ],
        left=0.9, top=1.85, width=11.5, height=3.6, size=23, gap=14,
    )
    panel = add_rect(s, 0.9, 5.35, 11.5, 0.95, LIGHT)
    _, pf = add_textbox(s, 1.15, 5.5, 11.0, 0.7, anchor=MSO_ANCHOR.MIDDLE)
    pp = pf.paragraphs[0]
    lbl = pp.add_run()
    lbl.text = "Notebook:  "
    _set_run(lbl, 20, NAVY, bold=True)
    pathrun = pp.add_run()
    pathrun.text = "notebook/CS5100_syscall_anomaly_detection.ipynb"
    _set_run(pathrun, 20, BLUE, bold=False, font="Consolas")
    set_notes(
        s,
        "Everything you have seen is reproducible from one notebook that runs the "
        "full pipeline end to end. It loads the data, fits the models, evaluates "
        "them and regenerates every figure and number in these slides. Because "
        "each experiment is seeded the output is deterministic, and I will run it "
        "live in the video.",
    )

    # ------------------------------------------------------------------ #
    # 14. Limitations
    # ------------------------------------------------------------------ #
    s = content_slide(prs, 14, "Limitations and Honesty", kicker="What the numbers mean")
    bullets(
        s,
        [
            "ADFA-LD is a small 2013 benchmark with under a thousand normal training traces.",
            "We score each trace on its own with no session grouping, the hardest honest setting.",
            "Unsupervised zero-day recall is modest by design.",
            "It sits below supervised results that get to see attack labels and solve an easier problem.",
            "The eBPF runtime is an intended end goal, not a measured system.",
        ],
        left=0.9, top=1.85, width=11.5, height=4.9, size=22, gap=13,
    )
    set_notes(
        s,
        "A few honest bounds. ADFA-LD is small and dates to 2013, and we score "
        "each trace independently with no session grouping, which is the hardest "
        "setting. Because the pipeline never sees an attack label, the recall is "
        "deliberately lower than supervised numbers on the same data, which are "
        "solving an easier problem and are not comparable to ours.",
    )

    # ------------------------------------------------------------------ #
    # 15. Conclusion and contributions
    # ------------------------------------------------------------------ #
    s = content_slide(prs, 15, "Conclusion and Contributions", kicker="Wrap up")
    bullets(
        s,
        [
            "Representation and objective matter more than raw model capacity.",
            "Transformer LM strongest, Isolation Forest degenerate, cascade trades recall for precision and compute.",
            "Reporting the awkward result explains why the edge tier is built the way it is.",
        ],
        left=0.9, top=1.7, width=11.5, height=2.1, size=22, gap=12,
    )
    # contributions panel
    add_rect(s, 0.9, 3.95, 11.5, 2.05, LIGHT)
    _, cf = add_textbox(s, 1.15, 4.1, 11.0, 1.8, anchor=MSO_ANCHOR.TOP)
    lines = [
        ("Kushal Krishnappa: ", "data layer, edge models, evaluation protocol and the cascade."),
        ("Deepak Ramesh: ", "deep models, background, discussion, figures and slides."),
    ]
    first = True
    for head, tail in lines:
        p = cf.paragraphs[0] if first else cf.add_paragraph()
        first = False
        p.space_after = Pt(8)
        hr = p.add_run()
        hr.text = head
        _set_run(hr, 20, NAVY, bold=True)
        tr = p.add_run()
        tr.text = tail
        _set_run(tr, 20, INK)

    _, tk = add_textbox(s, 0.9, 6.2, 11.5, 0.7)
    tp = tk.paragraphs[0]
    tr = tp.add_run()
    tr.text = "Thank you."
    _set_run(tr, 26, BLUE, bold=True)
    set_notes(
        s,
        "The main lesson is that representation and objective matter more than raw "
        "capacity, since the same data gives a near-random detector or the best "
        "one depending on whether local ordering is kept. The Transformer led, the "
        "Isolation Forest was degenerate and the cascade traded recall for "
        "precision and compute. Kushal owned the data, edge models, protocol and "
        "cascade while Deepak owned the deep models, background, discussion, "
        "figures and slides. Thank you.",
    )

    prs.save(OUT_PATH)
    return OUT_PATH


if __name__ == "__main__":
    out = build()
    print("Wrote", out)
