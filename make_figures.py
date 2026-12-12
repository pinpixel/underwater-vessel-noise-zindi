#!/usr/bin/env python3
"""Figures for the write-up. All data shown are SYNTHETIC (labelled as such);
no challenge test data is used anywhere in this script."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from model import BANDS_HZ, SEED, auc, make_mixes, train

plt.rcParams.update({"font.size": 9, "axes.titlesize": 10})

# --- Fig 1: one synthetic mix, spectrograms --------------------------------
rng = np.random.default_rng(7)
X, y = make_mixes(200, rng)
i = int(np.argmax(np.abs(y - 0.45)))
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8),
                       gridspec_kw={"width_ratios": [3, 1]})
im = ax[0].imshow(X[i].T, aspect="auto", origin="lower", cmap="viridis",
                  extent=[1, 15, 0, 24])
ax[0].set_yticks([0, 5, 10, 15, 20, 24])
ax[0].set_yticklabels([f"{BANDS_HZ[k]:.0f}" for k in [0, 5, 10, 15, 20, 24]])
ax[0].set_xlabel("minute in window"); ax[0].set_ylabel("band centre (Hz)")
ax[0].set_title(f"Synthetic mixed window (true added share = {y[i]:.2f})")
fig.colorbar(im, ax=ax[0], label="dB", shrink=0.9)
E = np.where(np.isfinite(X[i]), 10 ** (X[i] / 10), 0)
ax[1].plot(10 * np.log10(E[:, BANDS_HZ <= 250].sum(1)), "o-", label="<=250 Hz")
ax[1].plot(10 * np.log10(E[:, BANDS_HZ >= 2000].sum(1)), "s-", label=">=2 kHz")
ax[1].set_xlabel("minute"); ax[1].set_ylabel("band energy (dB)")
ax[1].set_title("Temporal envelope"); ax[1].legend(fontsize=7)
fig.tight_layout(); fig.savefig("fig1_synthetic_window.png", dpi=200)

# --- Fig 2: calibration + baseline comparison -------------------------------
model = train()
Xv, yv = make_mixes(5000, np.random.default_rng(SEED + 1))
share, score = model.predict(Xv)
E = np.where(np.isfinite(Xv), 10 ** (Xv / 10), 0)
naive = E[:, :, BANDS_HZ <= 250].sum(axis=(1, 2)) / E.sum(axis=(1, 2))
rmse = lambda a: float(np.sqrt(np.mean((a - yv) ** 2)))
metrics = {"rmse_model": rmse(share), "rmse_constant": rmse(np.full_like(yv, yv.mean())),
           "rmse_naive_lowband": rmse(naive), "auc_score": auc(score, yv > 0.05),
           "bias": float(np.mean(share - yv))}
json.dump(metrics, open("metrics.json", "w"), indent=2)
print(metrics)

fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
bins = np.linspace(0, 0.9, 10)
idx = np.digitize(yv, bins)
centres = [yv[idx == k].mean() for k in range(1, 10)]
preds = [share[idx == k].mean() for k in range(1, 10)]
ax[0].plot([0, 0.9], [0, 0.9], "--", color="grey", label="perfect")
ax[0].plot(centres, preds, "o-", label="model (binned mean)")
ax[0].set_xlabel("true added share"); ax[0].set_ylabel("predicted share")
ax[0].set_title("Calibration, held-out synthetic (n=5,000)"); ax[0].legend(fontsize=7)
names = ["constant\nmean", "naive low-band\nenergy ratio", "this model"]
vals = [metrics["rmse_constant"], metrics["rmse_naive_lowband"], metrics["rmse_model"]]
ax[1].bar(names, vals, color=["#999999", "#c98a2d", "#2d6a9f"])
for j, v in enumerate(vals):
    ax[1].text(j, v + 0.01, f"{v:.3f}", ha="center", fontsize=8)
ax[1].set_ylabel("RMSE on share (lower is better)")
ax[1].set_title("Baseline comparison, held-out synthetic")
ax[1].tick_params(axis="x", labelsize=7)
fig.tight_layout(); fig.savefig("fig2_validation.png", dpi=200)

# --- Fig 3: relative acoustic activity map (method demonstration) ----------
# Illustrative synthetic sites along a generic coastline. In the real run,
# site coordinates come from stations.csv and activity from the 1.7M
# unlabelled records; see write-up Section 5. NOT real station locations.
rng = np.random.default_rng(11)
lon = np.linspace(16.5, 32.5, 10)
lat = -34.5 + 2.2 * np.sin((lon - 16.5) / 16 * np.pi) + rng.normal(0, 0.25, 10)
activity = rng.uniform(0.15, 1.0, 10)          # relative, synthetic
uncertainty = rng.uniform(0.08, 0.3, 10)
fig, ax = plt.subplots(figsize=(7.2, 3.0))
coast_x = np.linspace(16, 33, 200)
coast_y = -33.6 + 2.2 * np.sin((coast_x - 16.5) / 16 * np.pi)
ax.fill_between(coast_x, coast_y, -29, color="#e8e2d4", label="land (schematic)")
ax.fill_between(coast_x, coast_y, -37, color="#cfe3f2", label="ocean (schematic)")
sc = ax.scatter(lon, lat, s=420 * activity, c=activity, cmap="YlOrRd",
                edgecolors="k", linewidths=0.5, zorder=5)
for j in range(10):
    circ = plt.Circle((lon[j], lat[j]), uncertainty[j] * 2.2,
                      fill=False, ls="--", color="grey", lw=0.7)
    ax.add_patch(circ)
    ax.annotate(f"S{j+1}", (lon[j], lat[j]), fontsize=7,
                xytext=(4, 4), textcoords="offset points")
fig.colorbar(sc, ax=ax, label="relative vessel-band activity (synthetic demo)")
ax.set_xlabel("longitude (deg E, illustrative)"); ax.set_ylabel("latitude (deg)")
ax.set_title("Relative acoustic activity map — METHOD DEMONSTRATION on synthetic "
             "sites\n(marker size/colour = activity, dashed circle = uncertainty)")
ax.legend(fontsize=7, loc="lower left"); ax.set_ylim(-37, -29)
fig.tight_layout(); fig.savefig("fig3_activity_map_demo.png", dpi=200)
print("figures written")
