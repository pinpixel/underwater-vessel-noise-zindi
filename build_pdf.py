#!/usr/bin/env python3
"""Render WRITEUP.md + figures into WRITEUP.pdf (matplotlib only)."""
import re
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

FIGS = [("fig1_synthetic_window.png",
         "Figure 1. Synthetic mixed window: spectrogram and band envelopes."),
        ("fig2_validation.png",
         "Figure 2. Calibration and baseline comparison, held-out synthetic."),
        ("fig3_activity_map_demo.png",
         "Figure 3. Relative acoustic activity map - method demonstration "
         "on synthetic sites (not real station locations).")]

lines = []
for raw in open("WRITEUP.md"):
    s = raw.rstrip("\n")
    s = re.sub(r"\*\*(.+?)\*\*", r"\1", s)
    s = re.sub(r"`([^`]+)`", r"\1", s)
    if s.startswith("# "):
        lines += ["", s[2:], "=" * min(len(s) - 2, 78), ""]
    elif s.startswith("## "):
        lines += ["", s[3:], "-" * min(len(s) - 3, 78)]
    elif s.startswith("- ") or re.match(r"\d+\. ", s):
        lines += textwrap.wrap(s, 92, subsequent_indent="   ")
    elif s.strip():
        lines += textwrap.wrap(s, 92)
    else:
        lines.append("")

PER_PAGE = 52
with PdfPages("WRITEUP.pdf") as pdf:
    for start in range(0, len(lines), PER_PAGE):
        fig = plt.figure(figsize=(8.27, 11.69))
        fig.text(0.07, 0.96, "\n".join(lines[start:start + PER_PAGE]),
                 va="top", ha="left", fontsize=8.2, family="DejaVu Sans",
                 linespacing=1.45)
        fig.text(0.5, 0.02, f"PIN MEDIA (@pinmedia) - Underwater Vessel Noise "
                            f"Challenge write-up - page {start // PER_PAGE + 1}",
                 ha="center", fontsize=7, color="grey")
        pdf.savefig(fig); plt.close(fig)
    for path, caption in FIGS:
        fig = plt.figure(figsize=(8.27, 11.69))
        ax = fig.add_axes([0.06, 0.35, 0.88, 0.55]); ax.axis("off")
        ax.imshow(plt.imread(path))
        fig.text(0.5, 0.30, "\n".join(textwrap.wrap(caption, 95)),
                 ha="center", va="top", fontsize=9)
        pdf.savefig(fig); plt.close(fig)
print("WRITEUP.pdf written")
