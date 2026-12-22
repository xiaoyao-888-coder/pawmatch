# PawMatch 🐾

**The pets most likely to be overlooked, matched with people most likely to help.**

<!-- TODO: replace Kaggle/video badge URLs once the writeup and video are public -->
[![Kaggle: AI Fur Good](https://img.shields.io/badge/Kaggle-AI%20Fur%20Good-20BEFF?logo=kaggle&logoColor=white)](TODO_KAGGLE_WRITEUP_URL)
[![Live demo](https://img.shields.io/badge/demo-live-brightgreen)](https://xiaoyao-888-coder.github.io/pawmatch/)
[![Video](https://img.shields.io/badge/video-3%20min-red?logo=youtube&logoColor=white)](TODO_VIDEO_URL)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
[![Inference cost](https://img.shields.io/badge/inference-%240%20%2F%201k%20users-success)](#cost-budget-deployment)

Entry for the Kaggle PetFinder.my **“AI Fur Good”** hackathon (Main Track + Budget
Deployment; deadline 2027-03-01 07:59 Beijing time).
PawMatch is a near-zero-cost digital fundraising system: a model trained on 14,993 real
PetFinder.my adoption profiles predicts each pet's **neglect risk** — P(waits 31+ days or
never adopted) — and sponsorships buy exposure for exactly the highest-risk pets, plus
supplies for their shelter.

**▶ Live demo:** https://xiaoyao-888-coder.github.io/pawmatch/ · **🎬 Video (≤3 min):** TODO_VIDEO_URL ·
**📓 Kaggle notebook:** TODO_NOTEBOOK_URL · **✍️ Writeup:** [`submission/writeup.md`](submission/writeup.md)

> ⚠️ **Demo honesty note:** sponsorships in the demo are **simulated** and labelled as
> such in the UI — no real money moves. Sample pets are historical starter profiles with
> gradient avatars, not live listings. We claim no partnership with PetFinder.my or any
> shelter today.

<!-- TODO: replace with real screenshots before submitting -->
| Home — ranked by neglect risk | Sponsor flow (simulated) | Daily pet + share |
|---|---|---|
| ![Screenshot placeholder: home page](TODO_SCREENSHOT_HOME.png) | ![Screenshot placeholder: sponsor dialog](TODO_SCREENSHOT_SPONSOR.png) | ![Screenshot placeholder: daily pet](TODO_SCREENSHOT_DAILY.png) |

## How it works

1. **Rank** — pets are sorted by modelled neglect risk, highest first, with the score
   explained in plain language on every card.
2. **Sponsor** — a supporter gives a small one-off amount for a named pet
   (simulated checkout in this demo).
3. **Split** — in the production design, a licensed payment provider holds and settles
   funds (PawMatch never holds money): **70%** of the net funds risk-weighted promoted
   exposure for that pet, **30%** is paid to the verified shelter/rescuer for supplies
   against a public receipt.
4. **Spread** — daily pet (drawn from the highest-risk quartile), share cards naming the
   pet and its risk, and a support streak turn one-off givers into repeat distribution.

## Architecture

```mermaid
flowchart LR
    subgraph Offline["Offline (notebook / ml/train.py)"]
        DATA["Starter data<br/>14,993 labelled profiles"] --> TRAIN["Train + stratified<br/>5-fold CV"]
        TRAIN --> GB["Hist. gradient boosting<br/>AUC 0.747 (reference)"]
        TRAIN --> LR["Logistic regression<br/>AUC 0.718 (shipped)"]
        LR --> EXPORT["Export weights<br/>model.json + ONNX"]
        TRAIN --> METRICS["ml/metrics.json"]
    end
    subgraph Browser["Visitor's browser (static hosting, no server)"]
        EXPORT --> APP["web/app.js<br/>in-browser inference"]
        PETS["web/pets.json<br/>sample profiles"] --> APP
        APP --> UI["Risk-ranked cards<br/>daily pet · share · streak"]
        UI --> SPONSOR["Sponsor dialog<br/>(simulated in demo)"]
        SPONSOR --> BOOST["Risk-weighted<br/>exposure boost"]
    end
    subgraph Production["Production design (not in demo)"]
        SPONSOR -.-> PROVIDER["Payment provider<br/>holds + settles funds"]
        PROVIDER -.->|"70% net"| EXPOSURE["Promoted exposure<br/>for that pet"]
        PROVIDER -.->|"30% net"| SHELTER["Verified shelter<br/>supplies + public receipt"]
    end
```

## Model & validation

Target: `AdoptionSpeed >= 3` (waits 31+ days or never adopted); base rate **49.7%**
of 14,993 profiles. Stratified 5-fold cross-validation, out-of-fold metrics from
[`ml/metrics.json`](ml/metrics.json) (current run — refresh before submitting):

| Model | AUC (neglect risk) | Log loss | Accuracy @0.5 | Role |
|---|---|---|---|---|
| Logistic regression | 0.718 | 0.615 | 0.656 | **Shipped** — 18 KB JSON weights, runs in browser |
| Histogram gradient boosting | 0.747 | 0.594 | 0.681 | Offline reference / analysis |

Features: engineered age/fee/photo/quantity transforms and interactions, care and
colour summaries, breed flags, description/name text features with a small hand
sentiment lexicon, plus target/frequency encodings (breed, state, breed×colour,
rescuer) fitted inside each CV fold — target encoders use inner out-of-fold
encoding so no row's own label leaks into its feature. The browser model ships a
top-512 rescuer target encoding to stay under 20 KB. **Caveat:** rescuer identity
only helps for rescuers seen in training; under GroupKFold by RescuerID
(unseen rescuers) both models score AUC ≈ 0.68. Previous feature set scored
0.654 (logistic) / 0.698 (boosting).

Top permutation-importance features (boosting, AUC drop): rescuer target encoding
0.218, rescuer frequency 0.032, then age/photo×age/sentiment ≈ 0.008 each. Photo
count and description quality are *fixable* listing features — part of the
product argument. Tests (`tests/test_scoring.js`) check scoring/split/boost/
daily-pet behaviour, Python↔JS feature parity, model size < 20 KB, and that
browser-model rankings correlate with the boosting reference (Spearman 0.88).
AUC 0.68–0.75 is useful ranking signal, not clairvoyance; we do not claim otherwise.

### Calibration, slices, and exposure coverage (phase 3)

Reproducible via `ml/phase3_analysis.py` → `ml/phase3_metrics.json`, all from
out-of-fold predictions of the same pipelines.

**Calibration is already good; no calibrator shipped.** Logistic regression:
ECE (10 bins) **0.012**, Brier **0.214** (base-rate-only: 0.250), largest bin
gap 2.5 pp, mean prediction 0.495 vs observed 0.497. HistGB reference: ECE
0.007, Brier 0.204. Platt and isotonic calibrators, evaluated honestly with a
second 5-fold split over the OOF predictions (never fitted on scored labels),
did not help: Platt left Brier unchanged (0.214) with slightly worse ECE
(0.014); isotonic lowered ECE (0.004) but worsened Brier (0.214), log loss
(0.621 vs 0.615) and AUC (ties). So the browser model ships uncalibrated —
adding a calibrator would cost bytes and complexity for no measured gain.

**Subgroup slices (logistic AUC; HistGB in `phase3_metrics.json`).** Dogs
0.718 (n=8,132) vs cats 0.712 (n=6,861); free listings 0.715 (n=12,663) vs
paid 0.736 (n=2,330). Weakest slices: **no-photo listings 0.635** (n=341,
base rate 72% — the model correctly rates them high-risk on average, mean
prediction 0.723, but ranks poorly *within* the group) and **3–5-month-olds
0.677** (n=3,670), then babies ≤2 months 0.683 (n=5,986); seniors ≥36 months
are the strongest age band (0.729). No slice is systematically over- or
under-predicted: every slice's mean-prediction gap is within 0.5 pp. Slice
AUCs are not perfectly comparable across groups with different base rates,
but the no-photo and young-age weakness is real and reported as-is.

**Exposure-coverage simulation (offline only).** If a fixed budget promotes
10% of listings, what share of the truly long-waiting pets (7,456 of 14,993)
would each rule have covered, using OOF risk scores?

| Allocation rule (10% budget, 1,499 slots) | Recall of true 31+ day pets | Precision |
|---|---|---|
| Random (expected) | 10.0% | 49.7% |
| Original file order (first-come proxy*) | 9.5% | 47.1% |
| Risk-weighted sampling (P ∝ risk, 500 sims) | 11.4% | 56.8% |
| Top-K by risk (deterministic ceiling) | **16.8%** | **83.5%** |

At 5%/20% budgets, top-K recall is 8.9%/31.3% vs 5%/20% random; proportional
risk-weighted sampling only reaches 5.7%/22.7% — it dilutes the budget, which
is why the site ranks deterministically, highest risk first. \*The starter
data has no timestamp, so file order is only a first-come proxy. **This is an
offline coverage simulation on historical labels, not evidence that exposure
shortens waiting time** — that causal claim still needs a live A/B test.

## Cost (Budget Deployment)

Illustrative assumptions, not measurements:

| Item | Cost per 1,000 monthly users | Assumption |
|---|---|---|
| Model inference | **$0** | Logistic weights run in the visitor's browser; no inference server, no paid APIs |
| Hosting | ~$0–0.50 | Static files only; free tier at demo scale, or $5/month serving 10,000 users |
| **Total running cost** | **≈ $0–0.50 / month** | Excludes payment-provider fees, taken from donations before the 70/30 split |
| Illustrative fundraising | $100 gross | 2% of 1,000 users sponsor avg. $5 (0.5% → $25; 5% → $250) |

Conversion rate and whether exposure shortens waits are unproven and need a live
pilot with an A/B test — see limitations in the [writeup](submission/writeup.md).

## Run it

```bash
# 1) train + export (needs data/train.csv, see below)
python3 -m venv ../pawmatch-venv && ../pawmatch-venv/bin/pip install scikit-learn pandas numpy skl2onnx packaging
../pawmatch-venv/bin/python ml/train.py
../pawmatch-venv/bin/python ml/phase3_analysis.py   # calibration / slices / coverage

# 2) serve the static site
python3 -m http.server 8765 --directory .
# open http://localhost:8765/web/

# 3) tests
node tests/test_scoring.js
```

## Data

Starter data is the PetFinder.my Adoption Prediction set (14,993 labelled profiles).
Competition data requires a Kaggle account: download from the competition Data tab and
place `train.csv` at `data/train.csv` — the training script and notebook pick it up
unchanged. The notebook is fully self-contained (no repo imports): on Kaggle it
finds `train.csv` automatically under `/kaggle/input/...` and writes its outputs
flat to the working directory. For local development we used the same public dataset via AutoGluon's public
tutorial mirror (`automl-mm-bench.s3.amazonaws.com/petfinder_kaggle.zip`).
We never scrape petfinder.my (prohibited by the rules). Sample pets shown in the demo are
historical starter profiles with gradient avatars, not live listings.

## Money flow (production design)

Sponsor pays via a payment provider → 70% of net funds promoted exposure for that pet
(risk-weighted), 30% paid out to the verified shelter/rescuer for supplies with a public
receipt. The provider holds and settles funds; PawMatch never holds funds.
**In this demo, sponsorships are simulated** and clearly labelled as such in the UI.
Production anti-abuse (payment-verified boosts only, velocity limits, capped boosts,
chargeback clawback, verified payout accounts) is specified in the
[writeup](submission/writeup.md) and requires a server-side ledger before real money moves.

## Layout

- `ml/train.py` — training, 5-fold CV, permutation importance, JSON + ONNX export
- `ml/metrics.json` — honest CV metrics from the latest run
- `ml/phase3_analysis.py` / `ml/phase3_metrics.json` — calibration, subgroup slices, exposure-coverage simulation
- `pawmatch-training.ipynb` — self-contained reproducible notebook (Kaggle submission attachment); regenerated from `ml/train.py` by `ml/build_notebook.py`
- `web/` — static site (aurora theme, English UI), `model.json`, `pets.json`
- `tests/test_scoring.js` — scoring/boost/daily-pet/model-parity tests
- `submission/writeup.md` — Kaggle Writeup draft (≤1,500 words)
- `submission/video-script.md` — 3-minute demo video storyboard

## License

MIT — see `LICENSE`.
