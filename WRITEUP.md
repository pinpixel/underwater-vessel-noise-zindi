# Estimating the Added-Vessel Energy Share in Unlabelled Coastal Soundscapes: A Simulation-Trained, Physics-Featured Baseline

**Underwater Vessel Noise Challenge by the French Embassy in South Africa (Zindi)**
**Participant: PIN MEDIA (@pinmedia) — research write-up**

## Abstract

The challenge asks, for each 15-minute window of one-minute third-octave band
levels (25 bands, 31.6 Hz–7.94 kHz), what share of the observed acoustic
energy comes from a controlled added vessel component
(`share_added_vessel`), plus an evidence score (`score_added_vessel`).
No labelled training set is supplied: the released South African data are
1,715,779 unlabelled real records from ten coastal sites, and the test set
is constructed by adding recorded vessel passages at known energy to real
backgrounds. We mirror that construction. We generate synthetic mixes of
parametric sea-state backgrounds and vessel-passage templates at known
added shares, extract physically motivated spectral and temporal features,
and fit a ridge regression to recover the share. On 5,000 held-out synthetic
windows the model reaches RMSE 0.116 (1 − RMSE = 0.884) against 0.248 for a
constant-mean baseline and 0.536 for a naive low-band energy ratio; the
evidence score separates windows with share > 0.05 at ROC AUC 0.946. Under a
deliberately shifted synthetic distribution RMSE is 0.118, indicating the
estimator is not memorising one spectrum. We are explicit about the central
limitation: our backgrounds and vessel templates are parametric
approximations, not the released recordings, so synthetic scores are a
behavioural validation, not a leaderboard estimate. The same pipeline
accepts real background windows and declared public vessel corpora
(ONC, HearMyShip) without structural change, which is the documented upgrade
path. No test input was fitted, tuned, calibrated or pseudo-labelled on.

## 1. Problem and target semantics

Three properties of the target shape the whole approach, all stated on the
official data page. First, a zero target means *no controlled addition*; it
does not mean the original background is vessel-free. A model that simply
detects "any vessel-like sound" will therefore over-predict on windows whose
real background already contains shipping. Second, a passage reference may
include ambient sound from its original recording, so the known added energy
is not isolated vessel-only energy; the target is the share of the *added
component*, ambient included. Third, test windows carry no station, timestamp
or AIS information, and the background periods used for the test are excluded
from the training release. Inference must therefore be a function of the
15 × 25 band-level matrix alone, and any AIS-based supervision can only shape
training, never test-time features.

Scoring is 1 − RMSE on `share_added_vessel` (public leaderboard ≈ 30% of the
1,500 test windows, private ≈ 70%), with the evidence score assessed
diagnostically. Because RMSE penalises large errors quadratically, a
well-calibrated, slightly conservative estimator beats an aggressive detector:
predicting the mean already achieves RMSE equal to the target's standard
deviation, and every confident false positive on a zero-addition window is
expensive. This motivates regression on the share itself, with shrinkage,
rather than classification followed by thresholding (which the rules also
discourage for probability-like outputs).

## 2. Data

Official inputs: `Test.csv` (1,500 windows × 375 values, columns
`m<minute>_TOL_<frequency>`, blanks = missing, not silence),
`SampleSubmission.csv` (ID, share_added_vessel, score_added_vessel), and
`South_African_Real_Acoustics.zip` (per-site Parquet tables with timestamps,
durations, TOL band levels and quality flags, plus `stations.csv`,
`recorders.csv` and a data dictionary). Levels are in dB under the original
exports' convention; absolute calibration is not independently verified, so
all features are built from *relative* spectral shape and *relative* temporal
change, never absolute level thresholds. Declared external corpora permitted
by the rules are Ocean Networks Canada (ONC) and HearMyShip, subject to
licence and declaration. **This submission uses no external data and no
challenge data for training**; training data are entirely synthetic
(Section 3). Open-source tools only (Python, NumPy, pandas, matplotlib);
no AutoML, no paid services.

## 3. Method

### 3.1 Simulation that mirrors the test construction

Each training example is a mix `total = background + vessel` in linear
energy (dB converted via E = 10^(dB/10); adding dB values directly would be
physically wrong). The vessel component is scaled so the true added share
`E_vessel / E_total` spans [0, 0.92], with 30% exact zeros, matching "some
windows have no added passage reference".

- **Background**: a sea-state spectrum with randomised level and slope
  (−15 to −4 dB/decade), a wind bump (centre 250–1,000 Hz), AR(1) minute-to-
  minute level wander, per-band noise, and occasional narrowband biological
  transients. The transients matter: they teach the model that not every
  spectral bump is a vessel.
- **Vessel**: a radiated-noise template peaking at 40–400 Hz (small craft to
  large ships) with randomised width, tonal bumps at +0.3/+0.6 decades, a
  faint high-frequency tail, and a temporal envelope that is usually a
  rise-and-fall passage (random centre and width) but constant in 25% of
  cases (moored or distant vessels), so the model cannot rely on envelope
  shape alone.
- **Missingness**: 0–5% of cells blanked, handled as missing throughout.

Parameter ranges are randomised widely and per-window. This is a deliberate
anti-overfitting choice: an early version with per-dataset scalar parameters
showed a +0.22 bias on held-out data because the model keyed on dataset-level
regime cues; per-window randomisation removed the bias (+0.005).

### 3.2 Features

From each 15 × 25 dB matrix (92 features, all NaN-safe):

1. **Mean spectral shape** — log of the energy-normalised spectrum (25).
   Vessel addition tilts energy toward 40–400 Hz relative to the background
   slope.
2. **Loud-vs-quiet spectral contrast** — log ratio of the normalised spectra
   of the three loudest and three quietest minutes (25). A passing vessel
   changes the *shape* of loud minutes; a sea-state rise mostly scales all
   bands together. This is the single most vessel-specific contrast available
   without labels.
3. **Per-band temporal variability** — standard deviation over minutes (25).
4. **Band-group dynamics** — mean, spread, peak-above-median and
   90th–10th percentile range of broadband level, low-band (≤250 Hz) level,
   low-minus-high (≥2 kHz) ratio, and mid-minus-high ratio; lag-1
   autocorrelation of the low/high ratio (a passage is temporally coherent,
   spikes are not); and the missing-cell fraction.

### 3.3 Model, calibration, evidence score

Ridge regression (λ = 10, standardised features, closed-form solve) on
30,000 synthetic mixes, followed by a linear recalibration fitted on a
separate 8,000 synthetic mixes (fitted slope 1.004, intercept −0.002 — i.e.
the ridge output is already calibrated in-simulation; the step is kept so
the same code recalibrates when real components replace synthetic ones).
Predictions are clipped to [0, 1]; one finite value per output per test ID.
The evidence score is monotone in the predicted share, modulated by the
temporal coherence of the low-band envelope, so isolated one-minute spikes
score lower than sustained passages of equal share.

### 3.4 Baselines we tried and rejected

- **Constant mean**: RMSE 0.248 on held-out synthetic data. Any model that
  cannot beat this is worse than guessing.
- **Naive low-band energy ratio** (energy ≤250 Hz / total): RMSE 0.536.
  Backgrounds are already low-frequency dominated, so the ratio saturates
  near 1 regardless of the added share.
- **Excess-energy estimator** (background spectrum from quietest minutes,
  rescaled by high bands, excess ≤1 kHz attributed to the vessel; code in
  `baseline.py`): intuitively appealing, but clipping negative excess at
  zero creates a large positive bias from ordinary band noise, and quiet
  minutes are contaminated when a passage spans the window. In simulation
  its predictions were nearly flat across true shares and its evidence AUC
  was below 0.5. We report this failure because it is instructive: in
  unlabelled soundscape problems, "subtract the background and clip" is
  biased exactly where the target is zero.

## 4. Validation

Held-out synthetic windows (n = 5,000, seed disjoint from training):
RMSE 0.116, 1 − RMSE 0.884, bias +0.005, evidence AUC 0.946 for
share > 0.05. Errors by true-share band: [0, 0.001) mean prediction 0.074,
RMSE 0.108; [0.001, 0.2) 0.172 / 0.106; [0.2, 0.5) 0.334 / 0.100;
[0.5, 1.0) 0.544 / 0.150. The pattern is classic regression shrinkage:
over-prediction at zero, under-prediction at high shares. For RMSE scoring
this is the right trade-off, but the zero-band behaviour quantifies the main
risk on real data — backgrounds that already contain vessels will look like
small additions. Under a shifted synthetic distribution (offset background
levels and vessel peaks) RMSE is 0.118 and AUC 0.942, so performance is not
an artefact of one parameter regime. Figure 2 shows calibration and the
baseline comparison; Figure 1 shows an example synthetic window.

We stress: **these numbers validate estimator behaviour in simulation; they
are not an estimate of leaderboard performance.** The domain gap between
parametric templates and real South African backgrounds plus recorded
passages is unmeasured until the upgrade in Section 6 is run.

## 5. Relative acoustic activity (pressure) map

For the research question behind the challenge — where is vessel noise
concentrated along the coast, and how sure are we? — the pipeline extends
naturally to the 1.7M unlabelled records. Procedure: (1) slice each site's
record into 15-minute windows matching the test representation, respecting
recorder coverage and quality flags; (2) predict share and evidence per
window with the frozen model; (3) aggregate per site as an energy-weighted
mean share with a bootstrap over days for uncertainty, reported alongside
coverage (fraction of minutes observed) so sparse sites are visibly less
certain; (4) plot sites from `stations.csv` with marker size/colour =
relative activity and a dashed uncertainty radius combining bootstrap spread
and coordinate uncertainty. Because absolute calibration is unverified and
recorder band coverage varies, the map is explicitly *relative* between
sites, not an absolute sound-pressure map, and cross-site comparisons should
use the common band subset. Figure 3 demonstrates the visualisation on
synthetic sites; it is labelled as a method demonstration and uses no real
station coordinates. With real data, the same figure is produced by
replacing the synthetic site table with `stations.csv` aggregates — no other
change.

## 6. Limitations and upgrade path

1. **Domain gap (main limitation).** Synthetic backgrounds/vessels vs real
   recordings. Upgrade: sample background windows from
   `South_African_Real_Acoustics.zip` (excluding nothing — test backgrounds
   are already excluded from the release) and vessel templates from declared
   ONC/HearMyShip passages converted to the 25-band one-minute
   representation, with source URLs, versions, licences and checksums
   declared, grouped splits by recording/vessel/site, and the identical
   feature/model code. This converts the method from simulation-trained to
   the same semi-synthetic construction the organisers used.
2. **AIS supervision.** AIS could label likely vessel-present periods in the
   unlabelled release for validation (not test features), with the official
   caveats: check timestamp conventions, coordinates are approximate,
   absence of AIS does not prove absence of a vessel, and proximity does not
   prove audibility. We would use AIS only as a noisy validation signal,
   never as ground truth.
3. **Model class.** Ridge on hand-built features is a floor, not a ceiling.
   A small 2-D CNN or gradient-boosted trees on the same simulated mixes,
   ensembled with the ridge, is the obvious next step once real components
   are in the generator; feature-based ridge remains the interpretable
   reference.
4. **Calibration under shift.** Recalibration is currently in-simulation.
   With real backgrounds, recalibrate on held-out semi-synthetic mixes and
   report per-site error, since recorder differences may shift spectra.

## 7. Reproducibility

`model.py` (training, features, prediction), `baseline.py` (rejected
excess-energy estimator, kept for comparison), `make_figures.py` (all
figures; synthetic only) and this write-up. Fixed seed 20261212; training
30,000 mixes + 8,000 calibration mixes takes ~15 s on one CPU core;
inference on 1,500 windows is seconds; peak memory well under 1 GB; model
size is 92 ridge weights. Dependencies: NumPy, pandas, matplotlib
(open source). To reproduce predictions:
`python3 model.py --test Test.csv --sample SampleSubmission.csv --out submission.csv`
(the script first prints synthetic validation, then writes the submission in
SampleSubmission ID order). External data declaration: **none used**.
Test inputs are used for inference only.

## References

- Zindi, *Underwater Vessel Noise Challenge by the French Embassy in South
  Africa* — official challenge and data pages (task definition, target
  semantics, rules, external-data provisions).
- Shipton et al., HearMyShip dataset, *Scientific Data* 12, 289 (2025),
  doi:10.1038/s41597-025-04584-x; data doi:10.57760/sciencedb.13099
  (declared permitted corpus; not used in this submission).
- Ocean Networks Canada data access (declared permitted corpus; not used in
  this submission).

## Figures

- Figure 1 (`fig1_synthetic_window.png`): synthetic mixed window spectrogram
  and low/high band envelopes.
- Figure 2 (`fig2_validation.png`): calibration and baseline comparison on
  held-out synthetic data.
- Figure 3 (`fig3_activity_map_demo.png`): relative acoustic activity map,
  method demonstration on synthetic sites with uncertainty radii.
