#!/usr/bin/env python3
"""
Simulation-trained estimator for the Underwater Vessel Noise Challenge.

Why simulation: the challenge supplies 1,715,779 *unlabelled* real acoustic
records and no labelled Train.csv; the test set itself is built by adding a
controlled vessel component (known added energy) to real backgrounds.
We mirror that construction: synthetic backgrounds + synthetic vessel
passages mixed at known shares, then a ridge regression on physically
motivated spectral/temporal features learns to recover the share.

Honesty / limits: our backgrounds and vessel templates are parametric
approximations, NOT the released South African recordings or HearMyShip /
ONC passages. Parameter ranges are deliberately randomised widely so the
model cannot memorise one spectrum. The natural upgrade (documented in the
write-up) is to replace `make_mixes` components with (a) background windows
sampled from South_African_Real_Acoustics.zip and (b) vessel templates from
declared public corpora (ONC, HearMyShip), keeping features and training
identical. No test input is ever fitted, tuned or pseudo-labelled on.

Usage:
  python3 model.py --test Test.csv --sample SampleSubmission.csv --out submission.csv
  python3 model.py --validate          # held-out synthetic validation only
Dependencies: numpy, pandas (open source only).
"""
import argparse
import re

import numpy as np
import pandas as pd

BANDS_HZ = 10 ** (1.5 + 0.1 * np.arange(25))     # 31.6 Hz .. 7.94 kHz
LOGF = np.log10(BANDS_HZ)
SEED = 20261212
N_TRAIN = 30000
RIDGE_LAMBDA = 10.0


# ---------------------------------------------------------------- generator
def make_mixes(n, rng, shift=False):
    """Return (X_db[n,15,25], true_share[n]). Wide parameter randomisation;
    `shift=True` draws from offset ranges to probe domain robustness."""
    d = 1.0 if shift else 0.0
    # background: sea-state spectrum + wind bump + AR(1) wander + band noise
    level = rng.normal(88 + 4 * d, 6, size=(n, 1, 1))
    slope = rng.uniform(-15, -4, size=(n, 1, 1)) * (LOGF - 2)[None, None, :]
    wind_amp = rng.uniform(0, 8, size=(n, 1, 1))
    wind_c = rng.uniform(2.4, 3.0, size=(n, 1, 1))
    wind = wind_amp * np.exp(-0.5 * ((LOGF[None, None, :] - wind_c) / 0.35) ** 2)
    wander = np.zeros((n, 15, 1))
    eps = rng.normal(0, 1, size=(n, 15, 1)) * rng.uniform(0.6, 1.8, size=(n, 1, 1))
    rho = rng.uniform(0.4, 0.9, size=(n, 1, 1))
    for t in range(1, 15):
        wander[:, t] = rho[:, 0] * wander[:, t - 1] + eps[:, t]
    noise = rng.normal(0, 1, size=(n, 15, 25)) * rng.uniform(0.8, 2.5, size=(n, 1, 1))
    # occasional biological / transient bumps in background
    bio = (rng.random((n, 15, 1)) < 0.05) * rng.uniform(0, 6, size=(n, 15, 1)) * \
        np.exp(-0.5 * ((LOGF[None, None, :] - rng.uniform(2.6, 3.6, size=(n, 1, 1))) / 0.15) ** 2)
    bg = 10 ** ((level + slope + wind + wander + noise + bio) / 10)

    # vessel: radiated-noise template, peak 40-400 Hz, tonals, HF tail
    peak = rng.uniform(1.6 + 0.15 * d, 2.6, size=(n, 1))
    width = rng.uniform(0.3, 0.85, size=(n, 1))
    shape = np.exp(-0.5 * ((LOGF[None, :] - peak) / width) ** 2)
    for k in (0.3, 0.6):
        shape += rng.uniform(0, 0.4, size=(n, 1)) * np.exp(
            -0.5 * ((LOGF[None, :] - peak - k) / 0.07) ** 2)
    shape += rng.uniform(0.01, 0.12, size=(n, 1)) / (1 + (BANDS_HZ[None, :] / 700) ** 2)
    shape /= shape.sum(axis=1, keepdims=True)

    t = np.arange(15)[None, :]
    centre = rng.uniform(2, 12, size=(n, 1))
    ewidth = rng.uniform(1.5, 7.0, size=(n, 1))
    env = np.exp(-0.5 * ((t - centre) / ewidth) ** 2) + rng.uniform(0, 0.15, size=(n, 1))
    env = np.where(rng.random((n, 1)) < 0.25, 1.0, env)     # constant passages
    env /= env.sum(axis=1, keepdims=True)

    target = np.where(rng.random(n) < 0.30, 0.0,
                      rng.beta(1.6, 2.2, size=n) * 0.92)
    bg_total = bg.sum(axis=(1, 2))
    scale = np.where(target > 0, target / np.maximum(1 - target, 1e-9) * bg_total, 0.0)
    ves = shape[:, None, :] * env[:, :, None] * scale[:, None, None]
    total = bg + ves
    true_share = ves.sum(axis=(1, 2)) / total.sum(axis=(1, 2))
    X = 10 * np.log10(total)
    X[rng.random(X.shape) < rng.uniform(0, 0.05, size=(n, 1, 1))] = np.nan   # missing cells
    return X, true_share


# ----------------------------------------------------------------- features
def features(X):
    """Physically motivated features; NaN-safe. X: (n,15,25) dB."""
    E = np.where(np.isfinite(X), 10 ** (X / 10.0), 0.0)
    tot = E.sum(axis=2)                                        # (n,15)
    p = E / np.maximum(tot[:, :, None], 1e-30)                 # spectrum shape
    order = np.argsort(tot, axis=1)
    quiet = np.take_along_axis(p, order[:, :3, None], axis=1).mean(axis=1)
    loud = np.take_along_axis(p, order[:, -3:, None], axis=1).mean(axis=1)
    bb = 10 * np.log10(np.maximum(tot, 1e-30))
    low = 10 * np.log10(np.maximum(E[:, :, BANDS_HZ <= 250].sum(axis=2), 1e-30))
    mid = 10 * np.log10(np.maximum(
        E[:, :, (BANDS_HZ > 250) & (BANDS_HZ <= 1000)].sum(axis=2), 1e-30))
    high = 10 * np.log10(np.maximum(E[:, :, BANDS_HZ >= 2000].sum(axis=2), 1e-30))

    def stats(a):
        return np.column_stack([a.mean(1), a.std(1),
                                a.max(1) - np.median(a, axis=1),
                                np.percentile(a, 90, axis=1) -
                                np.percentile(a, 10, axis=1)]) / 10.0

    ratio = low - high
    r = ratio - ratio.mean(1, keepdims=True)
    lag1 = ((r[:, :-1] * r[:, 1:]).mean(1) / (r.var(1) + 1e-9))[:, None]
    db_sd = np.nanstd(np.where(np.isfinite(X), X, np.nan), axis=1) / 10.0
    F = np.hstack([
        np.log10(p.mean(axis=1) + 1e-12),          # mean spectral shape (25)
        np.log10((loud + 1e-9) / (quiet + 1e-9)),  # loud-vs-quiet shape (25)
        np.nan_to_num(db_sd),                      # per-band variability (25)
        stats(bb), stats(ratio), stats(low), stats(mid - high),
        lag1,
        np.isnan(X).mean(axis=(1, 2))[:, None],    # missingness
    ])
    return np.nan_to_num(F)


# -------------------------------------------------------------------- model
class RidgeShare:
    def fit(self, X, y):
        F = features(X)
        self.mu, self.sd = F.mean(0), F.std(0) + 1e-9
        A = np.hstack([(F - self.mu) / self.sd, np.ones((len(F), 1))])
        self.w = np.linalg.solve(
            A.T @ A + RIDGE_LAMBDA * np.eye(A.shape[1]), A.T @ y)
        return self

    def raw(self, X):
        F = features(X)
        A = np.hstack([(F - self.mu) / self.sd, np.ones((len(F), 1))])
        return A @ self.w

    def predict(self, X):
        # linear recalibration fitted on a separate synthetic set (train())
        a, b = getattr(self, "cal", (1.0, 0.0))
        share = np.clip(a * self.raw(X) + b, 0.0, 1.0)
        # evidence score: monotone in share, boosted by temporal coherence
        E = np.where(np.isfinite(X), 10 ** (X / 10.0), 0.0)
        low = E[:, :, BANDS_HZ <= 250].sum(axis=2)
        env = low / np.maximum(low.sum(axis=1, keepdims=True), 1e-30)
        coherence = 1.0 - env.max(axis=1)
        score = np.clip(1 - np.exp(-4 * share) * (1 - 0.25 * coherence), 0, 1)
        return share, score


def train(seed=SEED, n=N_TRAIN):
    rng = np.random.default_rng(seed)
    X, y = make_mixes(n, rng)
    model = RidgeShare().fit(X, y)
    Xc, yc = make_mixes(8000, np.random.default_rng(seed + 999))
    pc = model.raw(Xc)
    A = np.column_stack([pc, np.ones_like(pc)])
    model.cal = tuple(np.linalg.lstsq(A, yc, rcond=None)[0])
    print(f"recalibration (synthetic only): share = "
          f"{model.cal[0]:.3f}*raw + {model.cal[1]:+.3f}")
    return model


def auc(scores, labels):
    order = np.argsort(scores)
    ranks = np.empty(len(scores)); ranks[order] = np.arange(1, len(scores) + 1)
    pos = labels.astype(bool)
    return float((ranks[pos].sum() - pos.sum() * (pos.sum() + 1) / 2)
                 / (pos.sum() * (~pos).sum()))


def validate(model):
    for name, seed, shift in [("held-out synthetic", SEED + 1, False),
                              ("shifted synthetic", SEED + 2, True)]:
        rng = np.random.default_rng(seed)
        X, y = make_mixes(5000, rng, shift=shift)
        share, score = model.predict(X)
        rmse = float(np.sqrt(np.mean((share - y) ** 2)))
        const = float(np.sqrt(np.mean((y.mean() - y) ** 2)))
        print(f"{name}: RMSE={rmse:.4f} 1-RMSE={1-rmse:.4f} "
              f"(constant baseline RMSE={const:.4f}) bias={np.mean(share-y):+.4f} "
              f"AUC(score, share>0.05)={auc(score, y > 0.05):.4f}")
        for lo, hi in [(0, 0.001), (0.001, 0.2), (0.2, 0.5), (0.5, 1.0)]:
            m = (y >= lo) & (y < hi)
            if m.sum():
                print(f"  true [{lo:.3f},{hi:.3f}) n={m.sum():4d} "
                      f"mean pred={share[m].mean():.3f} "
                      f"RMSE={np.sqrt(np.mean((share[m]-y[m])**2)):.3f}")


def load_test(path):
    df = pd.read_csv(path)
    pat = re.compile(r"^m(\d+)_TOL_([\d.]+)$")
    cols = {(int(m.group(1)), float(m.group(2))): c
            for c in df.columns[1:] if (m := pat.match(str(c).strip()))}
    if not cols:
        raise ValueError(f"No m<minute>_TOL_<freq> columns in {path}")
    minutes = sorted({k[0] for k in cols}); freqs = sorted({k[1] for k in cols})
    X = np.full((len(df), len(minutes), len(freqs)), np.nan)
    for (minute, freq), c in cols.items():
        X[:, minutes.index(minute), freqs.index(freq)] = \
            pd.to_numeric(df[c], errors="coerce").to_numpy()
    return df[df.columns[0]].astype(str).tolist(), X


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--test"); ap.add_argument("--sample")
    ap.add_argument("--out", default="submission.csv")
    ap.add_argument("--validate", action="store_true")
    args = ap.parse_args()
    model = train()
    validate(model)
    if args.validate and not args.test:
        raise SystemExit
    if not args.test:
        ap.error("--test required (or --validate)")
    ids, X = load_test(args.test)
    print(f"loaded {len(ids)} windows shape={X.shape} "
          f"missing={np.isnan(X).mean():.2%}")
    share, score = model.predict(X)
    sub = pd.DataFrame({"ID": ids, "share_added_vessel": np.round(share, 6),
                        "score_added_vessel": np.round(score, 6)})
    if args.sample:
        sample = pd.read_csv(args.sample, dtype={"ID": str})
        sub = sample[["ID"]].merge(sub, on="ID", how="left").fillna(0.0)
    assert sub[["share_added_vessel", "score_added_vessel"]].apply(
        lambda s: s.between(0, 1).all()).all()
    sub.to_csv(args.out, index=False)
    print(f"wrote {args.out}: {len(sub)} rows share mean="
          f"{sub.share_added_vessel.mean():.3f} median="
          f"{sub.share_added_vessel.median():.3f} max="
          f"{sub.share_added_vessel.max():.3f}")
