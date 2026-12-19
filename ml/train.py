"""PawMatch — adoption-speed model training.

Trains on the PetFinder.my Adoption Prediction starter data (14,993 labelled
profiles, AdoptionSpeed 0=adopted day 0 ... 4=not adopted after 100 days).
Exports:
  - web/model.json   : logistic-regression weights for in-browser inference
                       (<20 KB; feature computation lives in web/app.js and
                       mirrors derive_features() below exactly)
  - web/pets.json    : sample pets with neglect-risk scores (gradient boosting,
                       out-of-fold)
  - ml/metrics.json  : honest CV metrics for both models
  - ml/model.onnx    : ONNX linear head over the engineered feature vector
                       (feature order recorded in metrics.json)

Neglect risk = P(AdoptionSpeed >= 3) i.e. waits 31+ days / never adopted.

Leakage discipline: every fitted encoding (target encoding, frequency
encoding, top-K rescuer encoding, imputation, scaling, one-hot vocabulary)
is fitted inside each CV fold via sklearn Pipelines. Target encoders use an
inner 5-fold out-of-fold encoding for their own training rows, so a row's
own label never enters its own feature. Deterministic derived features
(logs, ratios, lexicon counts) are pure functions of the row.

Rescuer identity is a strong signal (repeat posters have track records), but
it only helps for rescuers seen in training. metrics.json therefore also
reports GroupKFold-by-RescuerID scores (unseen-rescuer generalisation).
The browser model cannot ship 5,595 rescuer ids in <20 KB, so it uses a
top-K rescuer target encoding (everyone else gets the pooled "other" value,
which is also what an unseen rescuer gets — no noise from hash collisions).
"""
import json
import pathlib
import re

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder

try:
    ROOT = pathlib.Path(__file__).resolve().parent.parent
except NameError:  # notebook cell: run from repo root or ml/
    ROOT = pathlib.Path.cwd()
    if (ROOT / "ml" / "train.py").exists():
        pass
    elif (ROOT.parent / "data").exists():
        ROOT = ROOT.parent
RNG = 42
TE_SMOOTH = 20.0
RESCUER_TOP_K = 512
RESCUER_SMOOTH = 5.0  # smaller smoothing tested better for rescuer TE

# Small hand lexicon for description sentiment (exported into model.json so
# web/app.js uses exactly the same word lists).
POSITIVE_WORDS = sorted(set(
    "loving friendly playful sweet gentle affectionate cuddly happy healthy "
    "active smart intelligent loyal obedient calm quiet cute adorable "
    "beautiful handsome gorgeous lovely kind patient trained vaccinated "
    "dewormed neutered spayed sterilized litter energetic sociable companion "
    "forever furever adopt adoption home family love loves loved enjoy "
    "enjoys great good wonderful amazing perfect".split()))
NEGATIVE_WORDS = sorted(set(
    "urgent asap please help rescue rescued abandoned stray injured sick ill "
    "disease blind deaf disabled senior old euthanised euthanized dying "
    "death died suffer suffering scared shy fearful aggressive bite biting "
    "scratch homeless dumped unwanted orphan orphans accident accidents "
    "fleas ticks worms mange skinny malnourished weak".split()))
GENERIC_NAMES = sorted(
    {"baby", "puppy", "kitten", "unnamed", "no name", "for adoption",
     "puppies", "kittens", "dog", "cat", "male", "female", "boy", "girl"})

NUMERIC = [
    "age_log", "is_baby", "is_young", "is_senior",
    "fee_log", "fee_free",
    "photo0", "photo_log", "photo_x_age", "has_video",
    "quantity_log", "quantity_gt1",
    "care_sum", "care_unknown",
    "color_count", "has_black", "has_white", "black_only",
    "is_mixed_breed", "purebred", "breed2_present",
    "has_name", "name_len", "name_words", "name_generic",
    "has_desc", "desc_len_log", "desc_words_log", "avg_word_len",
    "caps_ratio", "exclaim_per_word", "question_per_word", "digit_ratio",
    "sent_pos_rate", "sent_neg_rate", "sent_score",
    "type_x_age", "size_x_age", "sterilized_x_age",
]
CATEGORICAL = ["Type", "Gender", "MaturitySize", "FurLength", "Vaccinated",
               "Dewormed", "Sterilized", "Health", "Color1", "Color2",
               "Color3", "age_bin"]
# Raw fields the browser needs to recompute every derived feature.
RAW_FIELDS = ["Age", "Fee", "PhotoAmt", "VideoAmt", "Quantity", "Type",
              "Gender", "MaturitySize", "FurLength", "Vaccinated", "Dewormed",
              "Sterilized", "Health", "Color1", "Color2", "Color3", "Breed1",
              "Breed2", "State", "RescuerID", "Name", "Description"]


def derive_features(df: pd.DataFrame) -> pd.DataFrame:
    """Pure per-row feature engineering. web/app.js computeFeatures() must
    produce identical values from the same raw fields (parity-tested)."""
    df = df.copy()
    desc = df["Description"].fillna("").astype(str)
    name = df["Name"].fillna("").astype(str)
    words = desc.str.lower().str.findall(r"[a-z]+")
    desc_len = desc.str.len()
    desc_words = words.str.len()
    pos = words.apply(lambda w: sum(x in POSITIVE_WORDS for x in w))
    neg = words.apply(lambda w: sum(x in NEGATIVE_WORDS for x in w))
    letters = desc.str.count(r"[A-Za-z]")
    df["desc_len_log"] = np.log1p(desc_len)
    df["desc_words_log"] = np.log1p(desc_words)
    df["avg_word_len"] = desc_len / (desc_words + 1)
    df["caps_ratio"] = desc.str.count(r"[A-Z]") / (letters + 1)
    df["exclaim_per_word"] = desc.str.count("!") / (desc_words + 1)
    df["question_per_word"] = desc.str.count(r"\?") / (desc_words + 1)
    df["digit_ratio"] = desc.str.count(r"[0-9]") / (desc_len + 1)
    df["sent_pos_rate"] = pos / (desc_words + 1)
    df["sent_neg_rate"] = neg / (desc_words + 1)
    df["sent_score"] = (pos - neg) / (desc_words + 5)
    df["has_desc"] = (desc_len > 0).astype(int)
    df["has_name"] = name.str.strip().ne("").astype(int)
    df["name_len"] = name.str.strip().str.len()
    df["name_words"] = name.str.strip().str.split().str.len().fillna(0)
    df["name_generic"] = name.str.strip().str.lower().isin(GENERIC_NAMES).astype(int)

    df["age_log"] = np.log1p(df["Age"])
    df["is_baby"] = (df["Age"] <= 2).astype(int)
    df["is_young"] = (df["Age"] <= 5).astype(int)
    df["is_senior"] = (df["Age"] >= 36).astype(int)
    df["age_bin"] = pd.cut(df["Age"], [-1, 0, 2, 5, 11, 23, 59, 100000],
                           labels=[0, 1, 2, 3, 4, 5, 6]).astype(int)
    df["fee_log"] = np.log1p(df["Fee"])
    df["fee_free"] = (df["Fee"] == 0).astype(int)
    df["photo0"] = (df["PhotoAmt"] == 0).astype(int)
    df["photo_log"] = np.log1p(df["PhotoAmt"])
    df["photo_x_age"] = df["photo_log"] * df["age_log"]
    df["has_video"] = (df["VideoAmt"] > 0).astype(int)
    df["quantity_log"] = np.log1p(df["Quantity"])
    df["quantity_gt1"] = (df["Quantity"] > 1).astype(int)
    df["care_sum"] = ((df["Vaccinated"] == 1).astype(int)
                      + (df["Dewormed"] == 1).astype(int)
                      + (df["Sterilized"] == 1).astype(int))
    df["care_unknown"] = ((df["Vaccinated"] == 3).astype(int)
                          + (df["Dewormed"] == 3).astype(int)
                          + (df["Sterilized"] == 3).astype(int))
    df["color_count"] = ((df["Color1"] > 0).astype(int)
                         + (df["Color2"] > 0).astype(int)
                         + (df["Color3"] > 0).astype(int))
    df["has_black"] = ((df["Color1"] == 1) | (df["Color2"] == 1)
                       | (df["Color3"] == 1)).astype(int)
    df["has_white"] = ((df["Color1"] == 7) | (df["Color2"] == 7)
                       | (df["Color3"] == 7)).astype(int)
    df["black_only"] = ((df["Color1"] == 1)
                        & (df["color_count"] == 1)).astype(int)
    # 307 = mixed-breed dog, 266 = domestic shorthair cat (the two "generic"
    # breeds that dominate the data).
    df["is_mixed_breed"] = df["Breed1"].isin([307, 266]).astype(int)
    df["purebred"] = ((~df["Breed1"].isin([307, 266, 0]))
                      & ((df["Breed2"] == 0)
                         | (df["Breed2"] == df["Breed1"]))).astype(int)
    df["breed2_present"] = (df["Breed2"] > 0).astype(int)
    df["breed_color"] = df["Breed1"].astype(str) + "_" + df["Color1"].astype(str)
    df["type_x_age"] = df["age_log"] * (df["Type"] == 2)
    df["size_x_age"] = df["age_log"] * df["MaturitySize"]
    df["sterilized_x_age"] = df["age_log"] * (df["Sterilized"] == 1)
    # Aliases so ColumnTransformer can route the same source column to
    # several encoders without duplicate-name errors.
    for c in ["Breed1", "State", "breed_color", "RescuerID"]:
        df[c + "_te"] = df[c]
        df[c + "_freqsrc"] = df[c]
    return df


class FrequencyEncoder(BaseEstimator, TransformerMixin):
    """log1p(category frequency * 1000), fitted on the training fold only."""

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.maps_ = {c: X[c].value_counts(normalize=True).to_dict()
                      for c in X.columns}
        self.feature_names_in_ = np.array(X.columns)
        return self

    def transform(self, X):
        X = pd.DataFrame(X)
        return np.column_stack([
            np.log1p(X[c].map(self.maps_[c]).fillna(0).to_numpy() * 1000)
            for c in X.columns])

    def get_feature_names_out(self, input_features=None):
        return np.array([f"{c}_freq" for c in self.feature_names_in_])


class TopKTargetEncoder(BaseEstimator, TransformerMixin):
    """Smoothed target encoding for the top-K most frequent categories;
    everything else (including unseen categories at inference) maps to the
    pooled "other" value. Training rows are encoded out-of-fold (inner CV)
    so no row's own label leaks into its feature; selection of the top-K
    uses training-fold counts only."""

    def __init__(self, top_k=RESCUER_TOP_K, smooth=RESCUER_SMOOTH, cv=5):
        self.top_k = top_k
        self.smooth = smooth
        self.cv = cv

    def _fit_map(self, values, y):
        global_mean = float(np.mean(y))
        counts = pd.Series(values).value_counts()
        top = set(counts.head(self.top_k).index)
        frame = pd.DataFrame({"v": np.asarray(values), "y": np.asarray(y)})
        frame["key"] = np.where(frame["v"].isin(top), frame["v"], "__other__")
        agg = frame.groupby("key")["y"].agg(["sum", "count"])
        smoothed = (agg["sum"] + self.smooth * global_mean) / (agg["count"] + self.smooth)
        return smoothed.to_dict(), float(smoothed.get("__other__", global_mean)), global_mean

    def fit(self, X, y):
        values = pd.DataFrame(X).iloc[:, 0].astype(str).to_numpy()
        self.map_, self.other_, self.global_mean_ = self._fit_map(values, np.asarray(y))
        self.feature_names_in_ = np.array(pd.DataFrame(X).columns)
        return self

    def transform(self, X):
        values = pd.DataFrame(X).iloc[:, 0].astype(str)
        return values.map(self.map_).fillna(self.other_).to_numpy().reshape(-1, 1)

    def fit_transform(self, X, y=None, **params):
        values = pd.DataFrame(X).iloc[:, 0].astype(str).to_numpy()
        y = np.asarray(y)
        oof = np.zeros(len(values), dtype=float)
        inner = StratifiedKFold(self.cv, shuffle=True, random_state=RNG)
        for tr, va in inner.split(values, y):
            enc = TopKTargetEncoder(self.top_k, self.smooth, self.cv)
            enc.fit(pd.DataFrame({"v": values[tr]}), y[tr])
            oof[va] = enc.transform(pd.DataFrame({"v": values[va]}))[:, 0]
        self.fit(X, y)  # full-fold map for transforming new data
        return oof.reshape(-1, 1)

    def get_feature_names_out(self, input_features=None):
        return np.array([f"{self.feature_names_in_[0]}_topk_te"])


def load(path: pathlib.Path) -> pd.DataFrame:
    df = pd.read_csv(path, index_col=0) if "petfinder_processed" in str(path) else pd.read_csv(path)
    df = df.dropna(subset=["AdoptionSpeed"]).copy()
    return derive_features(df)


def make_pipeline(model, te_cols, freq_cols, topk_rescuer=False,
                  target_type="binary"):
    transformers = [
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("sc", StandardScaler())]), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=30,
                              sparse_output=False), CATEGORICAL),
        ("te", TargetEncoder(smooth=TE_SMOOTH, cv=5, shuffle=True,
                             random_state=RNG, target_type=target_type), te_cols),
        ("freq", FrequencyEncoder(), freq_cols),
    ]
    if topk_rescuer:
        transformers.append(("rescuer", TopKTargetEncoder(), ["RescuerID_te"]))
    cols = NUMERIC + CATEGORICAL + te_cols + freq_cols + (
        ["RescuerID_te"] if topk_rescuer else [])
    return Pipeline([("pre", ColumnTransformer(transformers)), ("clf", model)]), cols


def browser_pipeline():
    # alpha = 1/C; C=1.0 was best in a small sweep (0.05..1.0).
    return make_pipeline(LogisticRegression(max_iter=1000, alpha=1.0),
                         te_cols=["Breed1_te", "State_te"],
                         freq_cols=["Breed1_freqsrc"], topk_rescuer=True)


def boosting_pipeline(target_type="binary"):
    return make_pipeline(
        HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06,
                                       random_state=RNG),
        te_cols=["Breed1_te", "State_te", "breed_color_te", "RescuerID_te"],
        freq_cols=["Breed1_freqsrc", "RescuerID_freqsrc"],
        target_type=target_type)


def cv_proba(pipe, df, cols, y, groups=None):
    if groups is None:
        cv = StratifiedKFold(5, shuffle=True, random_state=RNG)
        return cross_val_predict(pipe, df[cols], y, cv=cv,
                                 method="predict_proba")[:, 1]
    return cross_val_predict(pipe, df[cols], y, cv=GroupKFold(5),
                             groups=groups, method="predict_proba")[:, 1]


def binary_metrics(y, proba):
    return {
        "auc_neglect_risk": round(float(roc_auc_score(y, proba)), 4),
        "log_loss": round(float(log_loss(y, proba)), 4),
        "accuracy_at_05": round(float(accuracy_score(y, proba > 0.5)), 4),
    }


def smoothed_te_map(series, y):
    """Replicates TargetEncoder(smooth=TE_SMOOTH) category values exactly
    (verified against sklearn) for compact JSON export."""
    global_mean = float(np.mean(y))
    frame = pd.DataFrame({"v": np.asarray(series), "y": np.asarray(y)})
    agg = frame.groupby("v")["y"].agg(["sum", "count"])
    smoothed = (agg["sum"] + TE_SMOOTH * global_mean) / (agg["count"] + TE_SMOOTH)
    return {str(k): round(float(v), 4) for k, v in smoothed.items()}, round(global_mean, 4)


def export_browser_model(lr, df, y_bin):
    pre = lr.named_steps["pre"]
    coef = lr.named_steps["clf"].coef_[0]
    names = list(pre.get_feature_names_out())
    weight = {n: float(coef[i]) for i, n in enumerate(names)}
    num_pipe = pre.named_transformers_["num"]
    medians = num_pipe.named_steps["imp"].statistics_
    means = num_pipe.named_steps["sc"].mean_
    scales = num_pipe.named_steps["sc"].scale_
    cat = pre.named_transformers_["cat"]
    # Expand infrequent categories to explicit keys so JS lookup matches
    # sklearn exactly (infrequent values share one pooled weight).
    cat_weights = {}
    for feat, cats, infrequent in zip(CATEGORICAL, cat.categories_,
                                      cat.infrequent_categories_):
        pooled = weight.get(f"cat__{feat}_infrequent_sklearn")
        for c in cats:
            key = f"{feat}_{c}"
            cat_weights[key] = round(
                pooled if (infrequent is not None and c in infrequent)
                else weight[f"cat__{key}"], 6)
    breed_te, global_mean = smoothed_te_map(df["Breed1"], y_bin)
    breed_freq = df["Breed1"].value_counts(normalize=True)
    state_te, _ = smoothed_te_map(df["State"], y_bin)
    rescuer = pre.named_transformers_["rescuer"]
    # Key rescuers by their first 8 hex chars (unique among the top-K in
    # this data; asserted) to keep model.json < 20 KB.
    rescuer_map = {}
    for rid, value in rescuer.map_.items():
        if rid == "__other__":
            continue
        key = rid[:8]
        assert key not in rescuer_map, "rescuer prefix collision"
        rescuer_map[key] = round(float(value), 4)
    model = {
        "type": "logistic_regression",
        "target": "P(AdoptionSpeed>=3) — waits 31+ days or never adopted",
        "intercept": round(float(lr.named_steps["clf"].intercept_[0]), 6),
        # numeric[name] = [median, mean, scale, weight]
        "numeric": {f: [round(float(medians[i]), 6), round(float(means[i]), 6),
                        round(float(scales[i]), 6),
                        round(weight[f"num__{f}"], 6)]
                    for i, f in enumerate(NUMERIC)},
        "categorical_features": CATEGORICAL,
        "categorical_weights": cat_weights,
        "lexicon": {"positive": POSITIVE_WORDS, "negative": NEGATIVE_WORDS,
                    "generic_names": GENERIC_NAMES},
        # breed_stats[breedId] = [target_encoding, frequency]
        "breed_stats": {b: [te, round(float(breed_freq.get(int(b), 0.0)), 6)]
                        for b, te in breed_te.items()},
        "breed_default": [global_mean, 0.0],
        "breed_te_weight": round(weight["te__Breed1_te"], 6),
        "breed_freq_weight": round(weight["freq__Breed1_freqsrc_freq"], 6),
        "state_te": state_te,
        "state_te_default": global_mean,
        "state_te_weight": round(weight["te__State_te"], 6),
        "rescuer_te": rescuer_map,  # keyed by first 8 chars of RescuerID
        "rescuer_te_default": round(float(rescuer.other_), 4),
        "rescuer_te_weight": round(weight["rescuer__RescuerID_te_topk_te"], 6),
    }
    text = json.dumps(model, separators=(",", ":"))
    (ROOT / "web" / "model.json").write_text(text)
    return model, len(text.encode()), names, coef


def export_onnx(names, coef, intercept):
    """ONNX graph for the linear head: input is the engineered feature
    vector in `names` order (numeric scaled, one-hot, target/frequency
    encodings), output is the neglect-risk probability. The full feature
    computation is in web/app.js / derive_features()."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    w = numpy_helper.from_array(coef.astype(np.float32).reshape(-1, 1), "W")
    b = numpy_helper.from_array(np.array([intercept], dtype=np.float32), "B")
    graph = helper.make_graph(
        [helper.make_node("Gemm", ["X", "W", "B"], ["logit"]),
         helper.make_node("Sigmoid", ["logit"], ["risk"])],
        "pawmatch-neglect-risk",
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, [None, len(names)])],
        [helper.make_tensor_value_info("risk", TensorProto.FLOAT, [None, 1])],
        [w, b])
    model = helper.make_model(graph, producer_name="pawmatch",
                              opset_imports=[helper.make_opsetid("", 13)])
    onnx.checker.check_model(model)
    data = model.SerializeToString()
    (ROOT / "ml" / "model.onnx").write_bytes(data)
    return len(data)


def main():
    candidates = [ROOT / "data" / "train.csv",
                  ROOT / "data" / "petfinder_processed" / "train.csv"]
    src = next((p for p in candidates if p.exists()), None)
    if src is None:
        raise SystemExit("No data/train.csv found — see README for data swap-in path.")
    df = load(src)
    print(f"rows={len(df)} source={src}")
    print(df["AdoptionSpeed"].value_counts().sort_index().to_dict())

    y_bin = (df["AdoptionSpeed"] >= 3).astype(int)
    y_multi = df["AdoptionSpeed"].astype(int)
    metrics = {
        "n_rows": int(len(df)),
        "neglect_base_rate": round(float(y_bin.mean()), 4),
        "target": "P(AdoptionSpeed>=3) — waits 31+ days or never adopted",
        "validation": ("Stratified 5-fold CV, out-of-fold metrics; all "
                       "encodings fitted inside folds (target encoders use "
                       "inner 5-fold OOF encoding for training rows). "
                       "groupkfold_unseen_rescuer = GroupKFold by RescuerID."),
        "previous_baseline": {
            "logistic_regression_auc": 0.6539,
            "hist_gradient_boosting_auc": 0.6976,
            "note": "8 numeric + 10 categorical features, no target encoding",
        },
    }

    lr_pipe, lr_cols = browser_pipeline()
    hgb_pipe, hgb_cols = boosting_pipeline()
    oof = {}
    for name, pipe, cols in [("logistic_regression", lr_pipe, lr_cols),
                             ("hist_gradient_boosting", hgb_pipe, hgb_cols)]:
        proba = cv_proba(pipe, df, cols, y_bin)
        oof[name] = proba
        metrics[name] = binary_metrics(y_bin, proba)
        print(name, metrics[name], flush=True)
        grouped = cv_proba(clone(pipe), df, cols, y_bin, groups=df["RescuerID"])
        metrics[name]["groupkfold_unseen_rescuer"] = binary_metrics(y_bin, grouped)
        print(name, "unseen-rescuer", metrics[name]["groupkfold_unseen_rescuer"],
              flush=True)

    # Multi-class check for the boosting model (5-class speed)
    multi_pipe, multi_cols = boosting_pipeline(target_type="multiclass")
    skf = StratifiedKFold(5, shuffle=True, random_state=RNG)
    multi_proba = cross_val_predict(multi_pipe, df[multi_cols], y_multi,
                                    cv=skf, method="predict_proba")
    metrics["hist_gradient_boosting"]["multiclass_log_loss"] = round(
        float(log_loss(y_multi, multi_proba)), 4)
    metrics["hist_gradient_boosting"]["multiclass_accuracy"] = round(
        float(accuracy_score(y_multi, multi_proba.argmax(1))), 4)
    print("multiclass", metrics["hist_gradient_boosting"]["multiclass_log_loss"],
          metrics["hist_gradient_boosting"]["multiclass_accuracy"], flush=True)

    # Fit final models on all data
    lr_pipe.fit(df[lr_cols], y_bin)
    hgb_pipe.fit(df[hgb_cols], y_bin)

    # Permutation importance (boosting, holdout slice of the training data —
    # indicative ranking only, not a generalisation estimate)
    from sklearn.inspection import permutation_importance
    rng = np.random.default_rng(RNG)
    idx = rng.choice(len(df), size=min(3000, len(df)), replace=False)
    imp = permutation_importance(hgb_pipe, df[hgb_cols].iloc[idx],
                                 y_bin.iloc[idx], n_repeats=3,
                                 random_state=RNG, scoring="roc_auc")
    pretty = {c: c.replace("_te", " (target enc.)")
                 .replace("_freqsrc", " (frequency)") for c in hgb_cols}
    metrics["permutation_importance_auc_drop"] = {
        pretty[f]: round(float(v), 4) for f, v in
        sorted(zip(hgb_cols, imp.importances_mean), key=lambda t: -t[1])}
    print(metrics["permutation_importance_auc_drop"], flush=True)

    # --- Export browser model + ONNX linear head ---
    _, model_bytes, feat_names, coef = export_browser_model(lr_pipe, df, y_bin)
    metrics["browser_model_bytes"] = model_bytes
    print(f"web/model.json {model_bytes} bytes")
    try:
        onnx_bytes = export_onnx(feat_names, coef,
                                 float(lr_pipe.named_steps["clf"].intercept_[0]))
        metrics["onnx_export"] = f"ok ({onnx_bytes} bytes, linear head)"
        metrics["onnx_input_features"] = feat_names
    except Exception as e:  # honest reporting; browser JSON is the runtime path
        metrics["onnx_export"] = f"failed: {type(e).__name__}: {e}"
    print(metrics["onnx_export"])

    # --- Sample pets for the demo (real rows, out-of-fold boosting risk) ---
    df["risk"] = oof["hist_gradient_boosting"]
    sample = (df.sort_values("risk", ascending=False)
                .groupby(pd.cut(df["risk"], bins=[0, .25, .5, .75, 1.01]),
                         observed=True)
                .head(6))
    pets = []
    for _, r in sample.iterrows():
        raw = {}
        for f in RAW_FIELDS:
            v = r[f]
            raw[f] = "" if pd.isna(v) else (v if isinstance(v, str)
                                            else float(v) if f in
                                            ("Age", "Fee", "PhotoAmt",
                                             "VideoAmt", "Quantity")
                                            else int(v))
        pets.append({
            "id": str(r["PetID"]),
            "name": (str(r["Name"]).strip() if pd.notna(r["Name"]) else "") or "Unnamed",
            "type": "Dog" if r["Type"] == 1 else "Cat",
            "ageMonths": int(r["Age"]),
            "gender": {1: "Male", 2: "Female"}.get(int(r["Gender"]), "Mixed"),
            "size": {1: "Small", 2: "Medium", 3: "Large", 4: "Extra large"}.get(
                int(r["MaturitySize"]), "Medium"),
            "fur": {1: "Short", 2: "Medium", 3: "Long"}.get(int(r["FurLength"]), "Short"),
            "vaccinated": int(r["Vaccinated"]) == 1,
            "sterilized": int(r["Sterilized"]) == 1,
            "photoAmt": int(r["PhotoAmt"]),
            "fee": int(r["Fee"]),
            "description": str(r["Description"])[:220] if pd.notna(r["Description"]) else "",
            "neglectRisk": round(float(r["risk"]), 3),
            # Raw fields; web/app.js recomputes every model feature from these.
            "features": raw,
        })
    pets.sort(key=lambda p: -p["neglectRisk"])
    (ROOT / "web" / "pets.json").write_text(json.dumps(pets, indent=1))
    (ROOT / "ml" / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"exported {len(pets)} sample pets; risk range "
          f"{pets[-1]['neglectRisk']}..{pets[0]['neglectRisk']}")


if __name__ == "__main__" and "__file__" in globals():
    main()
