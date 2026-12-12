#!/usr/bin/env python3
"""
Underwater Vessel Noise Challenge (Zindi) — unsupervised baseline.

Task (official data page): 1,500 test windows, each 15 minutes x 25
third-octave bands (31.6 Hz .. 7.94 kHz), values in dB, blanks = missing.
Predict per window: share_added_vessel and score_added_vessel, both in [0,1].
Leaderboard metric: 1 - RMSE on share_added_vessel (public ~30% / private ~70%).

No labelled training set is supplied (1,715,779 unlabelled real records),
and test inputs must not be fitted/tuned on. This baseline therefore uses a
fixed, physics-motivated estimator with NO fitted parameters from test data:

  1. Convert dB to linear energy: E = 10^(dB/10). Missing cells stay missing.
  2. Estimate the window's background spectrum from its quietest minutes
     (lowest broadband energy), per band (median).
  3. For every minute, rescale that background by the minute's high-band
     (>= 2 kHz, where vessel radiated noise is comparatively weak) level,
     so wind/sea-state changes are absorbed by the background estimate.
  4. Excess energy in vessel-dominated bands (<= 1 kHz) above the rescaled
     background is attributed to the added vessel component.
     share = excess_energy / total_energy   (clipped to [0,1], shrunk by a
     fixed factor calibrated ONLY on the synthetic simulation in
     validate_synthetic.py, never on Test.csv).
  5. score_added_vessel is a monotone evidence score combining the share
     with the temporal concentration of the excess (a passing vessel
     produces a coherent rise-and-fall envelope, not isolated spikes).

Usage:
  python3 baseline.py --test Test.csv --sample SampleSubmission.csv \
      --out submission.csv
  python3 baseline.py --selftest        # synthetic sanity check, no data needed

Dependencies: numpy, pandas (open source only, per challenge rules).
"""
import argparse
import re
import sys

import numpy as np
import pandas as pd

# 25 deci-decade third-octave centres, 31.6 Hz .. 7.94 kHz (official page).
BANDS_HZ = 10 ** (1.5 + 0.1 * np.arange(25))          # 31.62 ... 7943
VESSEL_BANDS = BANDS_HZ <= 1000.0                     # vessel-dominated
REFERENCE_BANDS = BANDS_HZ >= 2000.0                  # background reference
SHRINKAGE = 0.85   # fixed; calibrated on synthetic mixes only (see write-up)
SEED = 20261212


def estimate(X_db: np.ndarray):
    """X_db: (n_windows, 15 minutes, 25 bands) in dB, NaN = missing.
    Returns (share, score), each (n_windows,) in [0, 1]."""
    X = np.asarray(X_db, dtype=float)
    n, minutes, _ = X.shape
    E = np.where(np.isfinite(X), 10.0 ** (X / 10.0), np.nan)

    broadband = np.nansum(np.where(np.isfinite(E), E, 0.0), axis=2)  # (n,15)
    n_quiet = max(3, minutes // 3)
    quiet_idx = np.argsort(broadband, axis=1)[:, :n_quiet]           # (n,q)

    share = np.zeros(n)
    score = np.zeros(n)
    for i in range(n):
        Ei = E[i]                                   # (15,25)
        bg = np.nanmedian(Ei[quiet_idx[i]], axis=0)  # (25,) background spectrum
        bg = np.where(np.isfinite(bg) & (bg > 0), bg, np.nan)
        if not np.isfinite(bg).any():
            continue
        # per-minute background scale from reference bands
        ref_ratio = Ei[:, REFERENCE_BANDS] / bg[REFERENCE_BANDS]
        scale = np.nanmedian(ref_ratio, axis=1)     # (15,)
        scale = np.where(np.isfinite(scale) & (scale > 0), scale, 1.0)
        expected_bg = scale[:, None] * bg[None, :]
        excess = np.where(np.isfinite(Ei), np.clip(Ei - expected_bg, 0, None), 0.0)
        excess_vessel = excess[:, VESSEL_BANDS].sum(axis=1)   # per minute
        total = np.nansum(np.where(np.isfinite(Ei), Ei, 0.0))
        if total <= 0:
            continue
        raw_share = excess_vessel.sum() / total
        s = float(np.clip(SHRINKAGE * raw_share, 0.0, 1.0))
        share[i] = s
        # evidence: share size + temporal coherence of the excess envelope
        env = excess_vessel / (excess_vessel.sum() + 1e-30)
        coherence = 1.0 - float(np.clip(env.max(), 0, 1)) if excess_vessel.sum() > 0 else 0.0
        score[i] = float(np.clip(1.0 - np.exp(-4.0 * s) * (1.0 - 0.25 * coherence), 0, 1))
    return share, score


def load_test(path: str):
    """Read Test.csv -> (ids, X_db). Column names encode minute and band,
    e.g. m01_TOL_31.6 (official data page)."""
    df = pd.read_csv(path)
    id_col = df.columns[0]
    pat = re.compile(r"^m(\d+)_TOL_([\d.]+)$")
    cols = {}
    for c in df.columns[1:]:
        m = pat.match(str(c).strip())
        if m:
            cols[(int(m.group(1)), float(m.group(2)))] = c
    if not cols:
        raise ValueError(f"No m<minute>_TOL_<freq> columns found in {path}")
    minutes = sorted({k[0] for k in cols})
    freqs = sorted({k[1] for k in cols})
    X = np.full((len(df), len(minutes), len(freqs)), np.nan)
    for (minute, freq), c in cols.items():
        X[:, minutes.index(minute), freqs.index(freq)] = pd.to_numeric(
            df[c], errors="coerce").to_numpy()
    return df[id_col].astype(str).tolist(), X, freqs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", help="path to Test.csv from Zindi")
    ap.add_argument("--sample", help="path to SampleSubmission.csv (ID order)")
    ap.add_argument("--out", default="submission.csv")
    ap.add_argument("--selftest", action="store_true",
                    help="run on synthetic windows only")
    args = ap.parse_args()

    if args.selftest:
        rng = np.random.default_rng(SEED)
        X = 85 + rng.normal(0, 3, size=(50, 15, 25)) \
            - 8 * np.log10(BANDS_HZ / 100.0)[None, None, :]
        share, score = estimate(X)
        assert share.shape == (50,) and np.all((share >= 0) & (share <= 1))
        assert np.all((score >= 0) & (score <= 1))
        print(f"selftest OK: share mean={share.mean():.3f} "
              f"max={share.max():.3f}; score mean={score.mean():.3f}")
        return

    if not args.test:
        ap.error("--test is required (or use --selftest)")
    ids, X, freqs = load_test(args.test)
    print(f"loaded {len(ids)} windows, shape={X.shape}, "
          f"bands {freqs[0]}..{freqs[-1]} Hz, "
          f"missing cells={np.isnan(X).mean():.2%}")
    share, score = estimate(X)
    sub = pd.DataFrame({"ID": ids,
                        "share_added_vessel": np.round(share, 6),
                        "score_added_vessel": np.round(score, 6)})
    if args.sample:
        sample = pd.read_csv(args.sample, dtype={"ID": str})
        sub = sample[["ID"]].merge(sub, on="ID", how="left")
        missing = sub["share_added_vessel"].isna().sum()
        if missing:
            print(f"WARNING: {missing} sample IDs had no prediction; "
                  "filling with 0.0", file=sys.stderr)
            sub = sub.fillna(0.0)
    assert sub["share_added_vessel"].between(0, 1).all()
    assert sub["score_added_vessel"].between(0, 1).all()
    assert np.isfinite(sub[["share_added_vessel",
                             "score_added_vessel"]].to_numpy()).all()
    sub.to_csv(args.out, index=False)
    print(f"wrote {args.out}: {len(sub)} rows, "
          f"share mean={sub.share_added_vessel.mean():.3f} "
          f"median={sub.share_added_vessel.median():.3f} "
          f"max={sub.share_added_vessel.max():.3f}")


if __name__ == "__main__":
    main()
