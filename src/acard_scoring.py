"""A Card scoring library (spec 13.1, 13.2, 13.3): the single scoring code path for offline use AND the API.

    bundle = load_bundle(cfg, project_root)          # verifies the locked registry, loads models, calibration, RC map
    out = score(raw_df, bundle)                       # pd, score, reason_codes, model_version, data_status, features

Scoring = the E13 path (benchmark_utils.score_e13): Model A = OptBinning WoE (locked BinningProcess) + logistic
regression; Models B / C = common.prepare_raw (special values -> NaN + indicator) + locked EBM / LightGBM; then
common.apply_platt (DEV-OOF Platt of the registry) and common.pd_to_score (config.scaling). Nothing is refitted here.

Reason codes (spec 13.2), aggregated by reason_group of config.review_files.reason_code_map, never by single feature:
  A, B (additive): gap_i = max_points_i - points_i, max over every bin incl. missing / special; sum by group;
                   top config.reason_codes.n_codes groups with gap > 0.
  C (LightGBM):    shap.TreeExplainer (log-odds); special-value indicators added to their parent feature; sum by group;
                   top groups with contribution > 0. Baseline = explainer expected_value (recorded in the bundle).
  Ties: values are rounded to ROUND_DP decimals, then ordered by group code (ascending) -> deterministic.

INTERIM (2026-11-27): the bundle loads the LOCKED DEV models and the E13 DEV-OOF Platt file, because E15 (intercept
adjustment, 9.2) and E16 (full refit, Ch. 10) have not run. bundle['status'] says so; see reports/open_questions.md
[E18-production-model]. When E16 exists, load_bundle must point to the production model files instead.
READ ONLY: nothing here writes a file or table.
"""
import json
import os
import pickle

import numpy as np
import pandas as pd

import common
import benchmark_utils as bu

MODELS = ("A", "B", "C")
ROUND_DP = 10                                   # rounding before positivity test and tie ordering
DATA_STATUS_VALUES = ("OK", "TIMEOUT", "EMPTY", "ERROR")
NO_SCORE_STATUSES = ("TIMEOUT", "ERROR")        # spec 13.3: failed lookup -> no score, manual review
DATA_STATUS_PREFIX = "data_status_"             # optional input columns data_status_<SOURCE>
STATUS_INTERIM = "INTERIM_LOCKED_DEV_MODEL (E15/E16 not run; see open_questions [E18-production-model])"


class ReasonCodeMapError(ValueError):
    """reason_code_map.csv does not cover the production features (or is malformed)."""


# ------------------------------------------------------------------ reason-code map
def load_reason_code_map(path):
    m = pd.read_csv(path, dtype={"feature": str, "reason_group": str})
    need = {"feature", "reason_group", "text_en"}
    if not need <= set(m.columns):
        raise ReasonCodeMapError(f"{path}: columns {sorted(need - set(m.columns))} missing")
    m["feature"] = m["feature"].str.strip()
    m["reason_group"] = m["reason_group"].str.strip()
    return m


def validate_reason_code_map(rc_map, features):
    """Raise ReasonCodeMapError if any production feature is unmapped, mapped twice or has an empty group,
    or a group has more than one text_en. Returns {feature: group}."""
    feats = list(features)
    dup = sorted(rc_map.loc[rc_map["feature"].duplicated(keep=False), "feature"].unique())
    if dup:
        raise ReasonCodeMapError(f"features mapped more than once: {dup}")
    fmap = dict(zip(rc_map["feature"], rc_map["reason_group"]))
    unmapped = [f for f in feats if f not in fmap or not isinstance(fmap[f], str) or not fmap[f].strip()]
    if unmapped:
        raise ReasonCodeMapError(f"{len(unmapped)} production feature(s) not mapped to a reason_group: {unmapped}")
    sub = rc_map[rc_map["feature"].isin(feats)]
    multi = sub.groupby("reason_group")["text_en"].nunique()
    if (multi > 1).any():
        raise ReasonCodeMapError(f"reason groups with more than one text_en: {sorted(multi[multi > 1].index)}")
    return {f: fmap[f] for f in feats}


# ------------------------------------------------------------------ bundle
def load_bundle(cfg, project_root, registry_path=None, rc_map_path=None, models=MODELS):
    """Verify the locked registry (sign-off, every file hash, Platt hash: benchmark_utils.load_registry), load the
    models, Platt parameters, feature dictionary, points / term tables, SHAP explainer and the reason-code map."""
    import shap
    registry_path = registry_path or os.path.join(common.artifacts_path(cfg), "model_registry.json")
    R = bu.load_registry(registry_path, "registry", list(models))
    sel = common.resolve_selected_model(R["reg"], verbose=False)
    fdict = pd.read_csv(os.path.join(project_root, "config", "feature_dict.csv"))
    fd = fdict.set_index("feature")
    cats = [f for f in R["POOL"] if str(fd.loc[f, "dtype"]).lower() == "categorical"] if "dtype" in fd else []
    if cats:      # prepare_raw needs the training category levels, which the registry does not store
        raise NotImplementedError(f"categorical B/C features need locked category levels: {cats}")

    spec = bu.read_json(R["files"]["models/model_spec.json"])
    pts = pd.read_csv(R["files"]["models/A/points_table.csv"])
    a_max = pts.groupby("Variable")["Points"].max()
    assert set(a_max.index) == set(R["A_FEATS"]), "points_table variables != locked Model A features"

    ebm = pickle.load(open(R["files"]["models/B/ebm.pkl"], "rb")) if "B" in models else None
    if ebm is not None:
        assert list(ebm.feature_names_in_) == R["BC_COLS"], "EBM columns != locked B/C columns"
        assert all(len(t) == 1 for t in ebm.term_features_), "EBM has interaction terms"

    # B/C column -> parent feature (special-value indicators belong to their feature)
    parent = {}
    for f in R["POOL"]:
        parent[f] = f
        codes = common.parse_special_codes(fd.loc[f, "special_codes"]) if f in fd.index and "special_codes" in fd else []
        for c in codes:
            parent[common.special_indicator_name(f, c)] = f
    assert set(parent) == set(R["BC_COLS"]), "B/C columns do not match pool features + special indicators"

    rc_path = rc_map_path or os.path.join(project_root, cfg["review_files"]["reason_code_map"])
    rc_map = load_reason_code_map(rc_path)
    prod = {"A": R["A_FEATS"], "B": R["POOL"], "C": R["POOL"]}
    groups = {m: validate_reason_code_map(rc_map, prod[m]) for m in models}

    explainer = shap.TreeExplainer(R["C_BST"]) if "C" in models else None
    ev = float(np.ravel(explainer.expected_value)[0]) if explainer is not None else None
    src = {f: (str(fd.loc[f, "source"]).upper() if f in fd.index and "source" in fd and pd.notna(fd.loc[f, "source"]) else "UNKNOWN")
           for f in dict.fromkeys(R["A_FEATS"] + R["POOL"])}
    fac_b = float(cfg["scaling"]["pdo"]) / np.log(2)
    return {"R": R, "cfg": cfg, "selected": sel, "default_model": sel["model"], "models": tuple(models),
            "fdict": fdict, "spec": spec, "a_factor": float(spec["A"]["factor"]), "a_offset": float(spec["A"]["offset"]),
            "a_max_points": a_max, "points_table": pts, "ebm": ebm, "b_factor": fac_b, "parent": parent,
            "rc_map": rc_map, "rc_map_path": rc_path, "rc_map_sha256": bu.sha256_file(rc_path), "groups": groups,
            "group_text": rc_map.drop_duplicates("reason_group").set_index("reason_group")["text_en"].to_dict(),
            "explainer": explainer, "shap_expected_value": ev, "source_of": src,
            "n_codes": int(cfg["reason_codes"]["n_codes"]), "status": STATUS_INTERIM,
            "registry_version": R["version"]}


def model_version(bundle, model):
    return f"{bundle['registry_version']}|{model}|locked_dev_interim"


def model_features(bundle, model):
    return list(bundle["R"]["A_FEATS"] if model == "A" else bundle["R"]["POOL"])


# ------------------------------------------------------------------ model inputs and raw PD (E13 path)
def prepare(raw_df, bundle, model):
    """Model input matrix: A -> raw numeric A features and their WoE; B/C -> common.prepare_raw columns."""
    R = bundle["R"]
    if model == "A":
        XA = raw_df[R["A_FEATS"]].apply(pd.to_numeric, errors="coerce")
        W = pd.DataFrame(np.asarray(R["A_BP"].transform(XA, metric="woe", **R["WOE_KW"]), dtype=float),
                         columns=R["A_FEATS"], index=raw_df.index)
        return {"X": XA, "W": W}
    XR = common.prepare_raw(raw_df, R["POOL"], bundle["fdict"])
    assert list(XR.columns) == R["BC_COLS"], "prepare_raw columns differ from the locked B/C columns"
    return {"X": XR}


def raw_pd(prep, bundle, model):
    R = bundle["R"]
    if model == "A":
        return R["A_LR"].predict_proba(prep["W"].to_numpy())[:, 1]
    if model == "B":
        return bundle["ebm"].predict_proba(prep["X"])[:, 1]
    return R["C_BST"].predict(prep["X"])


# ------------------------------------------------------------------ reason codes
def feature_contributions(prep, bundle, model):
    """Rows x production features. A/B: gap_i = max_points_i - points_i (>= 0). C: TreeSHAP log-odds contribution,
    special-value indicators added to the parent feature (positive = more Bad risk)."""
    R = bundle["R"]
    if model == "A":
        W = prep["W"]
        coef, b0 = R["A_LR"].coef_[0], float(R["A_LR"].intercept_[0])
        n = len(coef)
        pts = -(W * coef + b0 / n) * bundle["a_factor"] + bundle["a_offset"] / n
        return bundle["a_max_points"].reindex(W.columns).to_numpy() - pts, pts
    if model == "B":
        ebm = bundle["ebm"]
        T = pd.DataFrame(ebm.eval_terms(prep["X"]), columns=[ebm.term_names_[i] for i in range(len(ebm.term_names_))],
                         index=prep["X"].index)
        pts = -bundle["b_factor"] * T                               # log-odds -> points (higher = lower risk)
        mx = {t: -bundle["b_factor"] * float(np.min(ebm.term_scores_[i][:-1]))   # all bins incl. missing; not 'unknown'
              for i, t in enumerate(T.columns)}
        gap = pd.DataFrame({t: mx[t] - pts[t] for t in T.columns}, index=T.index)
        return gap.T.groupby(gap.columns.map(bundle["parent"])).sum().T.reindex(columns=R["POOL"]), pts
    sv = bundle["explainer"].shap_values(prep["X"])
    sv = sv[1] if isinstance(sv, list) else sv
    S = pd.DataFrame(np.asarray(sv, dtype=float), columns=list(prep["X"].columns), index=prep["X"].index)
    return S.T.groupby(S.columns.map(bundle["parent"])).sum().T.reindex(columns=R["POOL"]), S


def group_contributions(feat_contrib, bundle, model):
    """Sum feature values by reason_group (columns sorted by group code)."""
    g = feat_contrib.columns.map(bundle["groups"][model])
    G = feat_contrib.T.groupby(g).sum().T
    return G.reindex(columns=sorted(G.columns))


def top_groups(group_df, n_codes):
    """Per row: up to n_codes groups with rounded value > 0, ordered by value desc, then group code asc."""
    codes = list(group_df.columns)
    V = np.round(group_df.to_numpy(dtype=float), ROUND_DP)
    out = []
    for row in V:
        cand = [(-v, c) for v, c in zip(row, codes) if v > 0]
        out.append([c for _, c in sorted(cand)[:n_codes]])
    return out


# ------------------------------------------------------------------ data status
def data_status(raw_df, bundle, model):
    """{source: status} per row for the sources of the model features. Input columns data_status_<SOURCE> are used
    when present (values in DATA_STATUS_VALUES); otherwise OK (offline data = a completed lookup)."""
    srcs = sorted({bundle["source_of"][f] for f in model_features(bundle, model)})
    cols = {}
    for s in srcs:
        c = DATA_STATUS_PREFIX + s
        if c in raw_df.columns:
            v = raw_df[c].astype(str).str.strip().str.upper()
            bad = sorted(set(v) - set(DATA_STATUS_VALUES))
            if bad:
                raise ValueError(f"{c}: values {bad} not in {DATA_STATUS_VALUES}")
            cols[s] = v.to_numpy()
        else:
            cols[s] = np.array(["OK"] * len(raw_df), dtype=object)
    return [dict(zip(srcs, vals)) for vals in zip(*[cols[s] for s in srcs])] if srcs else [{}] * len(raw_df)


def _json(d):
    def _v(x):
        if x is None or (isinstance(x, float) and np.isnan(x)):
            return None
        return x.item() if hasattr(x, "item") else x
    return json.dumps({k: _v(v) for k, v in d.items()}, sort_keys=True)


# ------------------------------------------------------------------ public entry point
def score(raw_df, bundle, model=None, n_codes=None, return_details=False):
    """Score raw application rows (one row per application, raw master / API fields).

    Returns a DataFrame on raw_df.index with: pd (calibrated), score (int), reason_codes (list, largest first),
    reason_1..reason_n, model_version, data_status (JSON), features (JSON of the computed model inputs), raw_pd.
    Rows whose data_status has TIMEOUT / ERROR get no pd, score or reason codes (spec 13.3).
    return_details=True also returns {'feature': rows x features, 'group': rows x groups, 'points': ...}."""
    model = model or bundle["default_model"]
    if model not in bundle["models"]:
        raise ValueError(f"model {model} not loaded in the bundle")
    n_codes = int(n_codes or bundle["n_codes"])
    raw_df = raw_df.copy()
    prep = prepare(raw_df, bundle, model)
    p_raw = raw_pd(prep, bundle, model)
    cal = common.apply_platt(p_raw, bundle["R"]["platt"][model])
    sc = common.pd_to_score(cal, bundle["cfg"])
    fc, extra = feature_contributions(prep, bundle, model)
    gc = group_contributions(fc, bundle, model)
    codes = top_groups(gc, n_codes)
    ds = data_status(raw_df, bundle, model)
    no_score = np.array([any(v in NO_SCORE_STATUSES for v in d.values()) for d in ds], dtype=bool)
    X = prep["X"]
    out = pd.DataFrame(index=raw_df.index)
    out["pd"] = np.where(no_score, np.nan, cal)
    out["score"] = pd.array(np.where(no_score, pd.NA, sc), dtype="Int64")
    out["reason_codes"] = [[] if ns else c for ns, c in zip(no_score, codes)]
    for k in range(n_codes):
        out[f"reason_{k + 1}"] = [None if ns or len(c) <= k else c[k] for ns, c in zip(no_score, codes)]
    out["model_version"] = model_version(bundle, model)
    out["data_status"] = [json.dumps(d, sort_keys=True) for d in ds]
    out["features"] = [_json(r) for r in X.to_dict(orient="records")]
    out["raw_pd"] = np.where(no_score, np.nan, p_raw)
    if return_details:
        return out, {"feature": fc, "group": gc, "points_or_shap": extra, "no_score": no_score}
    return out


def reason_text(codes, bundle):
    return [bundle["group_text"].get(c) for c in codes]
