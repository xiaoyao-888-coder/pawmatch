"""Regenerate pawmatch-training.ipynb by slicing ml/train.py verbatim.

Run after any ml/train.py change, then re-execute the notebook
(jupyter nbconvert --to notebook --execute --inplace pawmatch-training.ipynb)
so the committed outputs match the code. Regeneration strips outputs.

Only notebook-only differences vs ml/train.py:
  - ROOT/data/output path handling (Kaggle /kaggle/input discovery, flat
    outputs outside the repo layout)
  - main() returns metrics so the last cell can print a summary table
Model logic / feature engineering / metric definitions are byte-identical
slices of ml/train.py (asserted below: no ROOT left, replacements counted).
"""
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
lines = (ROOT / "ml" / "train.py").read_text().splitlines(keepends=True)


def sl(a, b):  # 1-indexed inclusive
    return "".join(lines[a - 1:b]).rstrip() + "\n"


def repl(text, old, new, n=1):
    assert text.count(old) == n, (old, text.count(old))
    return text.replace(old, new)


imports = sl(31, 46)
constants = sl(55, 101)          # RNG .. RAW_FIELDS
derive = sl(103, 177)            # derive_features
encoders = sl(179, 251)          # FrequencyEncoder, TopKTargetEncoder, load
pipelines = sl(253, 302)         # make_pipeline .. binary_metrics
export = sl(304, 401)            # smoothed_te_map .. export_onnx
main = sl(403, 527)              # main()

path_block = '''
# --- Path handling (the only notebook-only code; everything else mirrors
# --- ml/train.py in the repo verbatim) -------------------------------------
# Data: on Kaggle the competition data is mounted read-only under
# /kaggle/input/... and is found automatically; locally we fall back to
# data/train.csv next to this notebook (or one level up).
# Outputs: inside the repo layout they go to web/ + ml/ exactly as
# ml/train.py writes them; anywhere else (e.g. /kaggle/working, where no
# repo folders exist) they are written flat into the current directory.
def _looks_like_petfinder(path):
    """Header check so an unrelated attached dataset's train.csv is skipped."""
    try:
        with open(path, encoding="utf-8", errors="ignore") as fh:
            header = fh.readline()
    except OSError:
        return False
    return "AdoptionSpeed" in header and "PetID" in header


def find_train_csv():
    kaggle_input = pathlib.Path("/kaggle/input")
    if kaggle_input.is_dir():
        hits = [p for p in sorted(kaggle_input.rglob("train.csv"))
                if _looks_like_petfinder(p)]
        if hits:
            # Prefer a path that looks like the PetFinder competition data
            # if several matching datasets are attached.
            hits.sort(key=lambda p: ("petfinder" not in str(p).lower(),
                                     len(str(p))))
            return hits[0]
    for cand in (pathlib.Path("data/train.csv"),
                 pathlib.Path("../data/train.csv"),
                 pathlib.Path("data/petfinder_processed/train.csv")):
        if cand.exists():
            return cand
    raise FileNotFoundError(
        "train.csv not found: attach the competition data on Kaggle "
        "(searched /kaggle/input/**/train.csv) or place the starter "
        "train.csv at data/train.csv next to this notebook.")


CWD = pathlib.Path.cwd()
IN_REPO = (CWD / "web").is_dir() and (CWD / "ml").is_dir()
OUTPUTS = {
    "model_json": pathlib.Path("web/model.json") if IN_REPO else pathlib.Path("model.json"),
    "pets_json": pathlib.Path("web/pets.json") if IN_REPO else pathlib.Path("pets.json"),
    "metrics_json": pathlib.Path("ml/metrics.json") if IN_REPO else pathlib.Path("metrics.json"),
    "model_onnx": pathlib.Path("ml/model.onnx") if IN_REPO else pathlib.Path("model.onnx"),
}
for _p in OUTPUTS.values():
    _p.parent.mkdir(parents=True, exist_ok=True)
print("outputs:", "repo layout (web/ + ml/)" if IN_REPO
      else "flat in current directory (Kaggle-style)")
'''

setup = imports + """
import warnings

# sklearn >=1.9 deprecates TargetEncoder(shuffle=, random_state=) in favour of
# passing a CV splitter; the behaviour is unchanged, so silence the repeat
# warning (27 copies) in the executed output.
warnings.filterwarnings("ignore", category=FutureWarning,
                        message=r".*TargetEncoder.*deprecated.*")
""" + path_block + "\n" + constants

export = repl(export, '(ROOT / "web" / "model.json").write_text(text)',
              'OUTPUTS["model_json"].write_text(text)')
export = repl(export, '(ROOT / "ml" / "model.onnx").write_bytes(data)',
              'OUTPUTS["model_onnx"].write_bytes(data)')

main = repl(main, '''    candidates = [ROOT / "data" / "train.csv",
                  ROOT / "data" / "petfinder_processed" / "train.csv"]
    src = next((p for p in candidates if p.exists()), None)
    if src is None:
        raise SystemExit("No data/train.csv found — see README for data swap-in path.")
''', '    src = find_train_csv()\n')
main = repl(main, 'print(f"web/model.json {model_bytes} bytes")',
            'print(f"{OUTPUTS[\'model_json\']} {model_bytes} bytes")')
main = repl(main, '(ROOT / "web" / "pets.json").write_text(json.dumps(pets, indent=1))',
            'OUTPUTS["pets_json"].write_text(json.dumps(pets, indent=1))')
main = repl(main, '(ROOT / "ml" / "metrics.json").write_text(json.dumps(metrics, indent=2))',
            'OUTPUTS["metrics_json"].write_text(json.dumps(metrics, indent=2))')
main = main.rstrip() + "\n    return metrics\n"

for name, code in [("setup", setup), ("derive", derive), ("encoders", encoders),
                   ("pipelines", pipelines), ("export", export), ("main", main)]:
    assert "ROOT" not in code, name
    compile(code, name, "exec")  # syntax check each cell

MD = []
def md(s): return {"cell_type": "markdown", "metadata": {}, "source": s.strip() + "\n"}
def code(s): return {"cell_type": "code", "execution_count": None, "metadata": {},
                     "outputs": [], "source": s.rstrip() + "\n"}

cells = [
md("""
# PawMatch — neglect-risk model (self-contained training notebook)

Kaggle PetFinder.my **AI Fur Good** entry. This notebook trains the adoption-speed
model on the 14,993-profile starter data and exports a browser-runnable model.
**It is fully self-contained** — no repo files are imported; the training code
below mirrors `ml/train.py` in the project repo verbatim, apart from the
data/output path handling in §1.

**Target:** neglect risk = P(AdoptionSpeed ≥ 3) — the pet waits 31+ days or is
never adopted. Sponsorship exposure is weighted by this risk, so help goes to
the most-overlooked pets.

**How to run**

- **On Kaggle:** attach the competition data and Run All. `train.csv` is found
  automatically under `/kaggle/input/...`; outputs (`model.json`, `pets.json`,
  `metrics.json`, `model.onnx`) are written to the working directory.
- **Locally:** put the starter `train.csv` at `data/train.csv` next to this
  notebook and Run All. Inside the project repo the outputs land in `web/` +
  `ml/` exactly as `ml/train.py` writes them.

No scraping of petfinder.my. Dependencies: `numpy`, `pandas`, `scikit-learn`
(ONNX export is optional and reports honestly if `onnx` is unavailable).

**Honest headline numbers** (stratified 5-fold CV, out-of-fold; §6 reproduces
them): logistic regression (shipped, 18 KB JSON) AUC **0.718**, histogram
gradient boosting (offline reference) AUC **0.747**. Under GroupKFold by
RescuerID — i.e. for a rescuer never seen in training — both fall to
**≈ 0.68**. Both numbers are reported everywhere; the second is the honest
expectation for a brand-new rescuer.
"""),
md("""
## 1. Setup, data discovery, constants

Imports, the Kaggle/local data-path logic, output locations, and the shared
constants: random seed, target-encoding smoothing, the hand sentiment lexicon
(exported into `model.json` so the browser uses exactly the same word lists),
and the numeric/categorical feature lists.
"""),
code(setup),
md("""
## 2. Feature engineering (deterministic, per-row)

Pure functions of the raw row — no fitted state, so nothing can leak. The
browser's `computeFeatures()` mirrors this exactly and is parity-tested
against it.

- **Age/fee/photo/quantity:** log transforms, age bins, baby/young/senior
  flags, free-fee flag, photo==0, log-photo × log-age interaction, quantity>1.
- **Care & colours:** vaccinated+dewormed+sterilized count, unknown-care
  count, colour count, has-black / has-white / black-only.
- **Breed:** mixed-breed and purebred flags, second-breed present.
- **Text:** description length/words (log), average word length, caps ratio,
  exclamation/question/digit rates, small hand-lexicon sentiment score
  (positive/negative word rates), name length/words/generic-name flag.
- **Interactions:** type×age, size×age, sterilized×age.

Alias columns (`*_te`, `*_freqsrc`) let the ColumnTransformer route one source
column to several encoders without duplicate-name errors.
"""),
code(derive),
md("""
## 3. Fitted encoders — leakage discipline

Every fitted encoding (target encoding, frequency encoding, top-K rescuer
encoding, imputation, scaling, one-hot vocabulary) is fitted **inside each CV
fold** via sklearn Pipelines (§4). Target encoders additionally use inner
5-fold out-of-fold encoding for their own training rows, so no row's own label
enters its feature.

**Rescuer identity** is the strongest signal (repeat posters have track
records), but only for rescuers seen in training — hence the GroupKFold
unseen-rescuer check in §6. The browser model ships a top-512 rescuer target
encoding (everyone else, including unseen rescuers, gets the pooled "other"
value) to stay under 20 KB.
"""),
code(encoders),
md("""
## 4. Pipelines and cross-validation helpers

Two models on the same feature machinery: **logistic regression** (the shipped
browser model — compact JSON weights, zero marginal inference cost) and
**histogram gradient boosting** (offline reference; also gets breed×colour and
full rescuer target encodings the browser budget cannot ship).
`cv_proba` is stratified 5-fold, or GroupKFold by RescuerID when `groups` is
given.
"""),
code(pipelines),
md("""
## 5. Export: browser JSON model + ONNX linear head

`export_browser_model` flattens the fitted logistic pipeline into a <20 KB
JSON (weights, scaler statistics, categorical weights with infrequent
categories expanded, breed/state/rescuer encodings, lexicon) that the static
site scores in the visitor's browser. Rescuers are keyed by their first 8 hex
chars (asserted unique among the top-K). The ONNX graph is the linear head
over the engineered feature vector; if `onnx` is unavailable the run reports
that honestly and the JSON path is unaffected.
"""),
code(export),
md("""
## 6. Train, honest CV, export

Stratified 5-fold out-of-fold metrics for both models, GroupKFold-by-rescuer
(unseen-rescuer) check, a 5-class boosting sanity check, permutation
importance (indicative ranking on a holdout slice, not a generalisation
estimate), final fit on all data, JSON + ONNX export, and sample pets for the
demo scored with **out-of-fold** boosting risk (never in-sample).
"""),
code(main),
code('''
metrics = main()

print("\\n=== Summary (stratified 5-fold, out-of-fold) ===")
for _name in ("logistic_regression", "hist_gradient_boosting"):
    _m = metrics[_name]
    _g = _m["groupkfold_unseen_rescuer"]
    print(f"{_name}: AUC {_m['auc_neglect_risk']:.4f} | "
          f"log loss {_m['log_loss']:.4f} | accuracy@0.5 {_m['accuracy_at_05']:.4f} | "
          f"unseen-rescuer AUC {_g['auc_neglect_risk']:.4f}")
print(f"browser model: {metrics['browser_model_bytes']} bytes -> {OUTPUTS['model_json']}")
print(f"metrics -> {OUTPUTS['metrics_json']}")
'''),
md("""
## Reading the results

Latest run (also in `metrics.json`), stratified 5-fold out-of-fold:

| Model | AUC | Log loss | Accuracy @0.5 | Unseen-rescuer AUC (GroupKFold) |
|---|---|---|---|---|
| Logistic regression (shipped, 18 KB JSON) | 0.7184 | 0.6152 | 0.656 | 0.6776 |
| Histogram gradient boosting (reference) | 0.7470 | 0.5938 | 0.681 | 0.6765 |

Previous feature set: logistic 0.6539 / boosting 0.6976 AUC. Most of the gain
comes from rescuer/breed/state target encoding plus the engineered features;
under unseen-rescuer GroupKFold both models fall back to ≈0.68, which is the
honest number for a brand-new rescuer. An LR+HGB ensemble was also tested
offline (AUC ≈ 0.748 at 70% boosting weight) but cannot ship in the browser
budget, so the shipped model stays pure logistic.

- Permutation importance is dominated by rescuer target encoding; after that,
  age, photo×age, description sentiment/caps and state matter most. Photo
  count and description quality are *fixable* listing features — part of the
  product argument.
- Calibration, subgroup slices and an offline exposure-coverage simulation
  (phase 3, same OOF predictions) live in the repo's `ml/phase3_analysis.py`;
  headline: logistic ECE 0.012 (no calibrator needed), weakest slice is
  no-photo listings (AUC 0.635).
- Limitations: historical profiles, no live-listing feedback loop yet; risk
  is a ranking signal for exposure allocation, not a judgement of the pet.
"""),
]

nb = {"cells": cells,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                  "name": "python3"},
                   "language_info": {"name": "python", "version": "3.12"}},
      "nbformat": 4, "nbformat_minor": 5}
out = ROOT / "pawmatch-training.ipynb"
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
print(f"wrote {out}: {len(cells)} cells "
      f"({sum(c['cell_type']=='code' for c in cells)} code, "
      f"{sum(c['cell_type']=='markdown' for c in cells)} markdown)")
