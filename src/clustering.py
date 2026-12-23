"""Reusable PCA, clustering, profiling, and recommendation helpers for CEP3 Spotify Song Cohorts."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler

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


def scale_audio_features(
    df: pd.DataFrame,
    feature_cols: Sequence[str] = DEFAULT_AUDIO_FEATURES,
) -> tuple[StandardScaler, np.ndarray, pd.DataFrame]:
    """Fit StandardScaler on audio features and return scaler, array, and DataFrame."""
    cols = list(feature_cols)
    scaler = StandardScaler()
    scaled = scaler.fit_transform(df[cols])
    scaled_df = pd.DataFrame(scaled, columns=cols, index=df.index)
    return scaler, scaled, scaled_df


def fit_pca_diagnostics(
    scaled_matrix: np.ndarray,
    feature_cols: Sequence[str] = DEFAULT_AUDIO_FEATURES,
    n_loading_components: int = 3,
    random_state: int = 42,
) -> tuple[PCA, np.ndarray, pd.DataFrame, pd.DataFrame]:
    """Fit full-rank PCA and return model, projection, variance table, and loadings."""
    pca = PCA(random_state=random_state)
    projected = pca.fit_transform(scaled_matrix)

    explained = pca.explained_variance_ratio_
    cumulative = np.cumsum(explained)
    variance_df = pd.DataFrame(
        {
            "component": [f"PC{i + 1}" for i in range(len(explained))],
            "explained_variance_ratio": explained,
            "cumulative_variance_ratio": cumulative,
        }
    )

    n_comp = min(n_loading_components, pca.components_.shape[0])
    loadings_df = pd.DataFrame(
        pca.components_[:n_comp].T,
        index=list(feature_cols),
        columns=[f"PC{i + 1}" for i in range(n_comp)],
    )
    return pca, projected, variance_df, loadings_df


def evaluate_kmeans_k_sweep(
    scaled_matrix: np.ndarray,
    k_values: Sequence[int] = range(2, 11),
    n_init: int = 20,
    random_state: int = 42,
) -> pd.DataFrame:
    """Compute inertia, silhouette, Davies-Bouldin, and Calinski-Harabasz across K."""
    rows: list[dict[str, float | int]] = []
    for k in k_values:
        model = KMeans(n_clusters=int(k), n_init=n_init, random_state=random_state)
        labels = model.fit_predict(scaled_matrix)
        rows.append(
            {
                "k": int(k),
                "inertia": float(model.inertia_),
                "silhouette": float(silhouette_score(scaled_matrix, labels)),
                "davies_bouldin": float(davies_bouldin_score(scaled_matrix, labels)),
                "calinski_harabasz": float(calinski_harabasz_score(scaled_matrix, labels)),
            }
        )
    return pd.DataFrame(rows)


def select_optimal_k(metrics_df: pd.DataFrame, criterion: str = "silhouette") -> int:
    """Return the K maximizing the chosen metric (or minimizing davies_bouldin)."""
    ascending = criterion == "davies_bouldin"
    best_row = metrics_df.sort_values(criterion, ascending=ascending).iloc[0]
    return int(best_row["k"])


def benchmark_kmeans_vs_agglomerative(
    scaled_matrix: np.ndarray,
    n_clusters: int,
    n_init: int = 30,
    random_state: int = 42,
) -> tuple[KMeans, np.ndarray, np.ndarray, pd.DataFrame]:
    """Fit KMeans and Ward AgglomerativeClustering and return models, labels, and metrics."""
    kmeans = KMeans(n_clusters=n_clusters, n_init=n_init, random_state=random_state)
    km_labels = kmeans.fit_predict(scaled_matrix)

    agg = AgglomerativeClustering(n_clusters=n_clusters, linkage="ward")
    agg_labels = agg.fit_predict(scaled_matrix)

    benchmark_df = pd.DataFrame(
        [
            {
                "algorithm": f"KMeans_K{n_clusters}",
                "silhouette": float(silhouette_score(scaled_matrix, km_labels)),
                "davies_bouldin": float(davies_bouldin_score(scaled_matrix, km_labels)),
                "calinski_harabasz": float(calinski_harabasz_score(scaled_matrix, km_labels)),
            },
            {
                "algorithm": f"Agglomerative_Ward_K{n_clusters}",
                "silhouette": float(silhouette_score(scaled_matrix, agg_labels)),
                "davies_bouldin": float(davies_bouldin_score(scaled_matrix, agg_labels)),
                "calinski_harabasz": float(calinski_harabasz_score(scaled_matrix, agg_labels)),
            },
        ]
    )
    return kmeans, km_labels, agg_labels, benchmark_df


def build_cohort_profiles(
    df: pd.DataFrame,
    cluster_col: str = "cluster_kmeans",
    audio_cols: Sequence[str] = DEFAULT_AUDIO_FEATURES,
) -> pd.DataFrame:
    """Summarize track counts, shares, popularity, live share, and mean audio features."""
    total_rows = max(len(df), 1)
    agg_spec: dict[str, tuple[str, object]] = {
        "track_count": ("id", "count"),
        "share_pct": ("id", lambda s: len(s) / total_rows * 100.0),
        "mean_popularity": ("popularity", "mean"),
        "median_popularity": ("popularity", "median"),
    }
    if "is_likely_live" in df.columns:
        agg_spec["live_share_pct"] = ("is_likely_live", lambda s: s.mean() * 100.0)
    if "duration_sec" in df.columns:
        agg_spec["mean_duration_sec"] = ("duration_sec", "mean")

    for col in audio_cols:
        if col != "duration_ms" and col in df.columns:
            agg_spec[f"mean_{col}"] = (col, "mean")

    return df.groupby(cluster_col, as_index=True).agg(**agg_spec)


def recommend_similar_tracks(
    df: pd.DataFrame,
    seed_track_name: str,
    cluster_col: str = "cluster_kmeans",
    top_n: int = 5,
) -> pd.DataFrame:
    """Recommend top-N tracks in the same cohort ranked by popularity (excluding exact title)."""
    query = seed_track_name.strip().lower()
    matches = df[df["name"].str.lower() == query]
    if matches.empty:
        matches = df[df["name"].str.lower().str.contains(query, na=False)]
    if matches.empty:
        raise ValueError(f"No track found matching: {seed_track_name}")

    seed = matches.sort_values("popularity", ascending=False).iloc[0]
    cohort_id = seed[cluster_col]
    cols = ["name", "album", "release_year", "popularity", cluster_col]
    if "cohort_persona" in df.columns:
        cols.append("cohort_persona")

    return (
        df[(df[cluster_col] == cohort_id) & (df["name"].str.lower() != seed["name"].lower())]
        .sort_values("popularity", ascending=False)
        .drop_duplicates(subset=["name"])
        .head(top_n)[cols]
    )