"""PawMatch phase 3 — calibration, subgroup slices, exposure-coverage simulation.

All inputs are out-of-fold (OOF) predictions from the exact pipelines in
ml/train.py (stratified 5-fold CV, encodings fitted inside folds). Nothing
here refits the shipped browser model or changes web/model.json.

1. Calibration: reliability bins (10 equal-width), Brier score, ECE/MCE for
   the shipped logistic regression and the HistGB reference. Platt and
   isotonic calibrators are evaluated honestly with a second level of
   5-fold splitting *over the OOF predictions*: a calibrator is fitted on
   4/5 of the OOF rows and applied to the held-out 1/5, so it never sees
   the labels it is scored on. (Fitting a calibrator on all OOF rows and
   scoring it on the same rows would be optimistic, especially isotonic.)
2. Subgroup slices: AUC / base rate / calibration gap by Type, age band,
   Fee=0 vs Fee>0, and PhotoAmt=0 vs >0. Weak slices are reported as-is.
3. Exposure-coverage simulation: with a fixed exposure budget (top 5/10/20%
   of listings get promoted), how many of the true "waits 31+ days" pets
   would each allocation rule cover, using OOF risk scores?
   Strategies: random (analytic expectation), original file order
   (first-come proxy — the starter data has no timestamp, so file order is
   only a proxy), risk-weighted sampling without replacement
   (probability proportional to OOF risk, simulated), and deterministic
   top-K by risk as a coverage ceiling.
   This is an OFFLINE COVERAGE simulation on historical labels. It does
   NOT estimate any causal effect of exposure on waiting time.

Output: ml/phase3_metrics.json (and a printed summary).
Run: ../pawmatch-venv/bin/python ml/phase3_analysis.py
"""
import json
import pathlib
import sys

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from train import RNG, ROOT, browser_pipeline, boosting_pipeline, cv_proba, load  # noqa: E402

EPS = 1e-9


def brier(y, p):
    return float(np.mean((p - y) ** 2))


def reliability(y, p, n_bins=10):
    """Equal-width bins over [0,1]; ECE = sample-weighted |mean_pred - rate|."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)
    bins, ece, mce = [], 0.0, 0.0
    for b in range(n_bins):
        m = idx == b
        n = int(m.sum())
        if n == 0:
            bins.append({"bin": f"{edges[b]:.1f}-{edges[b+1]:.1f}", "n": 0,
                         "mean_pred": None, "observed_rate": None})
            continue
        mp, obs = float(p[m].mean()), float(y[m].mean())
        ece += n / len(y) * abs(mp - obs)
        mce = max(mce, abs(mp - obs))
        bins.append({"bin": f"{edges[b]:.1f}-{edges[b+1]:.1f}", "n": n,
                     "mean_pred": round(mp, 4), "observed_rate": round(obs, 4)})
    return bins, float(ece), float(mce)


def calibration_block(y, p):
    bins, ece, mce = reliability(y, p)
    return {
        "auc": round(float(roc_auc_score(y, p)), 4),
        "brier": round(brier(y, p), 4),
        "brier_base_rate_only": round(brier(y, np.full_like(p, y.mean())), 4),
        "log_loss": round(float(log_loss(y, np.clip(p, EPS, 1 - EPS))), 4),
        "ece_10bin": round(ece, 4),
        "mce_10bin": round(mce, 4),
        "mean_pred": round(float(p.mean()), 4),
        "observed_rate": round(float(y.mean()), 4),
        "reliability_bins": bins,
    }


def honest_calibrated(y, p, method):
    """Second-level 5-fold over OOF predictions: fit calibrator on 4/5,
    apply to held-out 1/5. Returns calibrated probabilities for all rows."""
    out = np.zeros_like(p)
    skf = StratifiedKFold(5, shuffle=True, random_state=RNG)
    logit = np.log(np.clip(p, EPS, 1 - EPS) / (1 - np.clip(p, EPS, 1 - EPS)))
    for tr, va in skf.split(p.reshape(-1, 1), y):
        if method == "platt":
            cal = LogisticRegression(max_iter=1000, C=1e6)  # ~unregularised 2-param fit
            cal.fit(logit[tr].reshape(-1, 1), y[tr])
            out[va] = cal.predict_proba(logit[va].reshape(-1, 1))[:, 1]
        elif method == "isotonic":
            cal = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
            cal.fit(p[tr], y[tr])
            out[va] = cal.predict(p[va])
        else:
            raise ValueError(method)
    return np.clip(out, EPS, 1 - EPS)


def slice_block(df, y, p_lr, p_hgb, label, mask):
    n = int(mask.sum())
    if n == 0:
        return {"slice": label, "n": 0}
    yy, pl, ph = y[mask], p_lr[mask], p_hgb[mask]
    def auc(pp):
        return round(float(roc_auc_score(yy, pp)), 4) if 0 < yy.sum() < n else None
    return {
        "slice": label, "n": n,
        "share": round(n / len(y), 4),
        "base_rate": round(float(yy.mean()), 4),
        "auc_logistic": auc(pl), "auc_histgb": auc(ph),
        "brier_logistic": round(brier(yy, pl), 4),
        "mean_pred_logistic": round(float(pl.mean()), 4),
        "calibration_gap_logistic": round(float(pl.mean() - yy.mean()), 4),
    }


def exposure_simulation(y, p, budgets=(0.05, 0.10, 0.20), n_sims=500):
    """Offline coverage only — not a causal effect. See module docstring."""
    rng = np.random.default_rng(RNG)
    n, total_pos = len(y), int(y.sum())
    order_risk = np.argsort(-p)          # deterministic top-K
    results = []
    for frac in budgets:
        k = int(round(frac * n))
        def cov(selected_idx):
            hits = int(y[selected_idx].sum())
            return {"recall_at_budget": round(hits / total_pos, 4),
                    "precision_at_budget": round(hits / k, 4),
                    "covered_true_long_wait": hits}
        # Risk-weighted sampling without replacement, P(select) ∝ risk.
        # Efraimidis–Spirakis keys: u^(1/w), take top-k. Vectorised in chunks.
        w = np.clip(p, 1e-6, None)
        recalls, precisions = [], []
        for _ in range(n_sims):
            keys = rng.random(n) ** (1.0 / w)
            sel = np.argpartition(-keys, k - 1)[:k]
            hits = int(y[sel].sum())
            recalls.append(hits / total_pos)
            precisions.append(hits / k)
        results.append({
            "budget_fraction": frac, "budget_slots": k,
            "random_expected": {  # analytic expectation
                "recall_at_budget": round(k / n, 4),
                "precision_at_budget": round(float(y.mean()), 4)},
            "original_order_first_come_proxy": cov(np.arange(k)),
            "risk_weighted_sampling": {
                "recall_at_budget_mean": round(float(np.mean(recalls)), 4),
                "recall_at_budget_sd": round(float(np.std(recalls)), 4),
                "precision_at_budget_mean": round(float(np.mean(precisions)), 4),
                "n_simulations": n_sims,
                "note": "sampling without replacement, P(select) proportional to OOF risk"},
            "top_k_by_risk_ceiling": cov(order_risk[:k]),
        })
    return results


def main():
    src = ROOT / "data" / "train.csv"
    df = load(src)
    y = (df["AdoptionSpeed"] >= 3).astype(int).to_numpy()
    print(f"rows={len(df)} base_rate={y.mean():.4f}", flush=True)

    lr_pipe, lr_cols = browser_pipeline()
    hgb_pipe, hgb_cols = boosting_pipeline()
    p_lr = cv_proba(clone(lr_pipe), df, lr_cols, y)
    print("logistic OOF done, AUC", round(roc_auc_score(y, p_lr), 4), flush=True)
    p_hgb = cv_proba(clone(hgb_pipe), df, hgb_cols, y)
    print("histgb OOF done, AUC", round(roc_auc_score(y, p_hgb), 4), flush=True)

    out = {
        "n_rows": int(len(df)),
        "target": "P(AdoptionSpeed>=3) — waits 31+ days or never adopted",
        "method": ("OOF predictions from ml/train.py pipelines (stratified 5-fold, "
                   "encodings fitted inside folds). Calibrators evaluated with a "
                   "second 5-fold split over the OOF predictions (fit on 4/5, "
                   "score held-out 1/5) — never fitted on scored labels."),
        "calibration": {},
        "slices": {},
        "exposure_simulation": {
            "warning": ("OFFLINE COVERAGE simulation on historical labels using OOF "
                        "risk scores. It shows which already-long-waiting pets a "
                        "budget would have covered; it is NOT evidence that "
                        "exposure shortens waiting time (that needs a live A/B test)."),
            "model": "logistic_regression (shipped browser model), OOF scores",
            "total_true_long_wait": int(y.sum()),
            "budgets": exposure_simulation(y, p_lr),
        },
    }

    for name, p in [("logistic_regression", p_lr), ("hist_gradient_boosting", p_hgb)]:
        block = {"raw": calibration_block(y, p)}
        for method in ("platt", "isotonic"):
            block[method + "_honest_nested"] = calibration_block(
                y, honest_calibrated(y, p, method))
        out["calibration"][name] = block
        r = block["raw"]
        print(name, "ECE", r["ece_10bin"], "Brier", r["brier"],
              "| Platt ECE/Brier", block["platt_honest_nested"]["ece_10bin"],
              block["platt_honest_nested"]["brier"],
              "| isotonic ECE/Brier", block["isotonic_honest_nested"]["ece_10bin"],
              block["isotonic_honest_nested"]["brier"], flush=True)

    age = df["Age"].to_numpy()
    slice_defs = {
        "by_type": [("Dog (Type=1)", df["Type"].to_numpy() == 1),
                    ("Cat (Type=2)", df["Type"].to_numpy() == 2)],
        "by_age_months": [("<=2 (baby)", age <= 2), ("3-5", (age >= 3) & (age <= 5)),
                          ("6-11", (age >= 6) & (age <= 11)),
                          ("12-35", (age >= 12) & (age <= 35)),
                          (">=36 (senior)", age >= 36)],
        "by_fee": [("Fee=0 (free)", df["Fee"].to_numpy() == 0),
                   ("Fee>0", df["Fee"].to_numpy() > 0)],
        "by_photo": [("PhotoAmt=0", df["PhotoAmt"].to_numpy() == 0),
                     ("PhotoAmt>0", df["PhotoAmt"].to_numpy() > 0)],
    }
    for group, defs in slice_defs.items():
        out["slices"][group] = [slice_block(df, y, p_lr, p_hgb, label, mask)
                                for label, mask in defs]
        for s in out["slices"][group]:
            print(group, s, flush=True)

    for b in out["exposure_simulation"]["budgets"]:
        print("budget", b["budget_fraction"], "random recall",
              b["random_expected"]["recall_at_budget"], "| order",
              b["original_order_first_come_proxy"]["recall_at_budget"],
              "| risk-weighted", b["risk_weighted_sampling"]["recall_at_budget_mean"],
              "| top-k", b["top_k_by_risk_ceiling"]["recall_at_budget"], flush=True)

    dest = ROOT / "ml" / "phase3_metrics.json"
    dest.write_text(json.dumps(out, indent=2))
    print("wrote", dest)


if __name__ == "__main__":
    main()
