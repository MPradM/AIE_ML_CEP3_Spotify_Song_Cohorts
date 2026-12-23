"""Reusable feature-engineering and correlation helpers for CEP3 Spotify Song Cohorts."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

AUDIO_PERCEPTUAL_FEATURES: tuple[str, ...] = (
    "acousticness",
    "danceability",
    "energy",
    "instrumentalness",
    "liveness",
    "loudness",
    "speechiness",
    "tempo",
    "valence",
)

CLUSTERING_AUDIO_FEATURES: tuple[str, ...] = (
    *AUDIO_PERCEPTUAL_FEATURES,
    "duration_ms",
)


def add_temporal_and_catalog_features(
    df: pd.DataFrame,
    live_threshold: float = 0.80,
) -> pd.DataFrame:
    """Derive release_year, decade, duration_sec, live flag, and repeated-name flag."""
    out = df.copy()
    release_dt = pd.to_datetime(out["release_date"], errors="coerce")
    out["release_date_dt"] = release_dt
    out["release_year"] = release_dt.dt.year
    out["decade"] = (np.floor(out["release_year"] / 10.0) * 10.0).astype("Int64")

    duration_ms = pd.to_numeric(out["duration_ms"], errors="coerce")
    out["duration_sec"] = duration_ms / 1000.0

    liveness = pd.to_numeric(out["liveness"], errors="coerce")
    out["is_likely_live"] = (liveness > live_threshold).astype(int)
    out["is_repeated_name"] = out.duplicated(subset=["name"], keep=False).astype(int)
    return out


def compute_popularity_correlations(
    df: pd.DataFrame,
    feature_cols: Sequence[str] = CLUSTERING_AUDIO_FEATURES,
    group_col: str = "decade",
) -> tuple[pd.Series, pd.DataFrame]:
    """Compute overall and era-stratified Pearson correlations against popularity."""
    cols = [c for c in feature_cols if c in df.columns]
    overall = (
        df[cols + ["popularity"]]
        .corr(numeric_only=True)["popularity"]
        .drop("popularity", errors="ignore")
        .sort_values()
    )
    by_era = (
        df.dropna(subset=[group_col])
        .groupby(group_col)[cols + ["popularity"]]
        .corr(numeric_only=True)["popularity"]
        .unstack()
        .drop(columns=["popularity"], errors="ignore")
    )
    return overall, by_era


def select_clustering_matrix(
    df: pd.DataFrame,
    feature_cols: Sequence[str] = CLUSTERING_AUDIO_FEATURES,
) -> pd.DataFrame:
    """Return the intrinsic audio feature matrix explicitly excluding popularity."""
    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        raise KeyError(f"Missing audio features for clustering: {missing}")
    return df[list(feature_cols)].copy()