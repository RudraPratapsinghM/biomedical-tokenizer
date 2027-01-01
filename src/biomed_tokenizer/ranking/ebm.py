import pickle
from pathlib import Path

import numpy as np
import pandas as pd

FEATURE_COLUMNS = (
    "log_frequency", "log_dispersion", "domain_specificity", "npmi",
    "fragmentation_ratio", "fragmentation_pieces", "word_count",
    "npmi_missing", "shape_glued", "shape_reconstructed_hyphen",
    "shape_reconstructed_charge",
)


def build_features(A1):
    A2 = pd.DataFrame(index=A1.index)
    A2["log_frequency"] = np.log10(pd.to_numeric(A1["frequency"], errors="raise").clip(lower=1))
    A2["log_dispersion"] = np.log10(pd.to_numeric(A1["dispersion"], errors="raise").clip(lower=1))
    for B1 in ("domain_specificity", "npmi", "fragmentation_ratio", "fragmentation_pieces", "word_count"):
        A2[B1] = pd.to_numeric(A1[B1].replace("", np.nan), errors="raise").astype(float)
    A2["npmi_missing"] = A2["npmi"].isna().astype(float)
    for B1 in ("glued", "reconstructed_hyphen", "reconstructed_charge"):
        A2["shape_" + B1] = (A1["shape"] == B1).astype(float)
    return A2[list(FEATURE_COLUMNS)]


def fit_ebm(A1, interactions=10, outer_bags=8, inner_bags=0, n_jobs=-1, random_state=42):
    from interpret.glassbox import ExplainableBoostingRegressor
    if not len(A1):
        raise ValueError("Training table is empty")
    if "aggregate_label" not in A1 or "agreement_tier" not in A1:
        raise ValueError("Missing labeled-training columns")
    A2 = build_features(A1)
    A3 = pd.to_numeric(A1["aggregate_label"], errors="raise").to_numpy(dtype=float)
    A4 = np.where(A1["agreement_tier"].to_numpy() == "Low", 0.5, 1.0)
    A5 = ExplainableBoostingRegressor(interactions=interactions, outer_bags=outer_bags, inner_bags=inner_bags, n_jobs=n_jobs, random_state=random_state)
    A5.fit(A2, A3, sample_weight=A4)
    return {"model": A5, "features": list(A2.columns)}


def save_ebm(A1, A2):
    A3 = Path(A2)
    A3.parent.mkdir(parents=True, exist_ok=True)
    with A3.open("wb") as B1:
        pickle.dump(A1, B1, protocol=pickle.HIGHEST_PROTOCOL)
    return A3


def load_ebm(A1, trusted=False):
    if not trusted:
        raise ValueError("Unpickling executes code: load only a trusted, locally generated EBM model and set trusted=True")
    with Path(A1).open("rb") as A2:
        A3 = pickle.load(A2)
    if not isinstance(A3, dict) or "model" not in A3 or "features" not in A3:
        raise ValueError("Invalid EBM artifact")
    return A3


def score_pool(A1, A2, batch_size=100000):
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    A3 = list(A2["features"])
    A4 = []
    for B1 in range(0, len(A1), batch_size):
        B2 = build_features(A1.iloc[B1:B1 + batch_size])
        A4.extend(A2["model"].predict(B2[A3]).tolist())
    A5 = A1.copy()
    A5["ml_score"] = A4
    A5 = A5.sort_values("ml_score", ascending=False, kind="stable").reset_index(drop=True)
    A5["ml_rank"] = np.arange(1, len(A5) + 1)
    return A5
