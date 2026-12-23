"""Reusable data-ingestion, auditing, cleaning, and album-ranking helpers for CEP3 Spotify Song Cohorts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np
import pandas as pd

REQUIRED_RAW_COLUMNS: tuple[str, ...] = (
    "name",
    "album",
    "release_date",
    "track_number",
    "id",
    "uri",
    "acousticness",
    "danceability",
    "energy",
    "instrumentalness",
    "liveness",
    "loudness",
    "speechiness",
    "tempo",
    "valence",
    "popularity",
    "duration_ms",
)

DEFAULT_AUDIO_FEATURES: tuple[str, ...] = (
    "acousticness",
    "danceability",
    "energy",
    "instrumentalness",
    "liveness",
    "loudness",
    "speechiness",
    "tempo",
    "valence",
    "duration_ms",
)


def load_raw_spotify_catalog(csv_path: str | Path) -> pd.DataFrame:
    """Load rolling_stones_spotify.csv and validate required columns."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path}")

    df_raw = pd.read_csv(path, low_memory=False)
    normalized_cols = {c: c.strip().lower().replace(" ", "_") for c in df_raw.columns}
    df_check = df_raw.rename(columns=normalized_cols)
    missing = set(REQUIRED_RAW_COLUMNS) - set(df_check.columns)
    if missing:
        raise KeyError(f"Missing required columns: {sorted(missing)}")
    return df_raw


def audit_catalog_integrity(df_raw: pd.DataFrame) -> dict[str, int]:
    """Compute row/column counts, nulls, exact duplicates, and identifier uniqueness."""
    df_norm = df_raw.rename(columns={c: c.strip().lower().replace(" ", "_") for c in df_raw.columns})
    return {
        "rows": int(df_norm.shape[0]),
        "columns": int(df_norm.shape[1]),
        "null_cells": int(df_norm.isna().sum().sum()),
        "exact_duplicates": int(df_norm.duplicated().sum()),
        "unique_id": int(df_norm["id"].nunique()) if "id" in df_norm.columns else 0,
        "unique_uri": int(df_norm["uri"].nunique()) if "uri" in df_norm.columns else 0,
        "unique_name": int(df_norm["name"].nunique()) if "name" in df_norm.columns else 0,
    }


def clean_and_engineer_features(
    df_raw: pd.DataFrame,
    drop_cols: Iterable[str] = ("Unnamed: 0",),
    live_threshold: float = 0.80,
) -> pd.DataFrame:
    """Drop index artifacts, normalize column names, parse dates, and engineer flags."""
    df = df_raw.drop(columns=[c for c in drop_cols if c in df_raw.columns]).copy()
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

    df["release_date_dt"] = pd.to_datetime(df["release_date"], errors="coerce")
    df["release_year"] = df["release_date_dt"].dt.year
    df["decade"] = (np.floor(df["release_year"] / 10.0) * 10).astype("Int64")
    df["duration_sec"] = pd.to_numeric(df["duration_ms"], errors="coerce") / 1000.0
    df["is_likely_live"] = (pd.to_numeric(df["liveness"], errors="coerce") > live_threshold).astype(int)
    df["is_repeated_name"] = df.duplicated(subset=["name"], keep=False).astype(int)
    return df


def rank_albums_by_popularity(
    df: pd.DataFrame,
    threshold: float,
    top_n: int | None = None,
) -> pd.DataFrame:
    """Rank albums by popular-track count (ties broken by mean then max popularity)."""
    subset = df[df["popularity"] >= threshold]
    ranked = (
        subset.groupby("album", as_index=False)
        .agg(
            popular_track_count=("id", "count"),
            mean_popularity=("popularity", "mean"),
            max_popularity=("popularity", "max"),
        )
        .sort_values(
            ["popular_track_count", "mean_popularity", "max_popularity"],
            ascending=[False, False, False],
        )
        .reset_index(drop=True)
    )
    return ranked.head(top_n) if top_n is not None else ranked


def compute_popularity_correlations(
    df: pd.DataFrame,
    feature_cols: Iterable[str] = DEFAULT_AUDIO_FEATURES,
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

    grouped = (
        df.dropna(subset=[group_col])
        .groupby(group_col)[cols + ["popularity"]]
        .corr(numeric_only=True)["popularity"]
        .unstack()
        .drop(columns=["popularity"], errors="ignore")
    )
    return overall, grouped


def save_cleaned_catalog_anchor(
    df: pd.DataFrame,
    processed_dir: str | Path,
    interim_dir: str | Path,
    thresholds: Mapping[str, float] | None = None,
    audio_features: Iterable[str] = DEFAULT_AUDIO_FEATURES,
    random_state: int = 42,
) -> dict[str, object]:
    """Persist cleaned catalog (parquet with CSV fallback) and Notebook 1 JSON anchors."""
    proc_path = Path(processed_dir)
    inter_path = Path(interim_dir)
    proc_path.mkdir(parents=True, exist_ok=True)
    inter_path.mkdir(parents=True, exist_ok=True)

    parquet_file = proc_path / "rolling_stones_cleaned.parquet"
    try:
        df.to_parquet(parquet_file, index=False)
        saved_dataset = str(parquet_file)
    except Exception:
        csv_file = proc_path / "rolling_stones_cleaned.csv"
        df.to_csv(csv_file, index=False)
        saved_dataset = str(csv_file)

    active_thresholds = dict(thresholds) if thresholds is not None else {
        "top_quartile_p75": float(df["popularity"].quantile(0.75)),
        "pop_ge_40": 40.0,
        "pop_ge_50": 50.0,
    }
    sensitivity_rows = [
        {
            "rule": label,
            "threshold": float(cutoff),
            "top_2_albums": rank_albums_by_popularity(df, cutoff, top_n=2).to_dict(orient="records"),
        }
        for label, cutoff in active_thresholds.items()
    ]
    with open(inter_path / "01_top2_album_sensitivity.json", "w", encoding="utf-8") as f:
        json.dump(sensitivity_rows, f, indent=2)

    anchor: dict[str, object] = {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "audio_features": list(audio_features),
        "cleaned_dataset_path": saved_dataset,
        "random_state": int(random_state),
    }
    with open(inter_path / "01_eda_anchor.json", "w", encoding="utf-8") as f:
        json.dump(anchor, f, indent=2)
    return anchor