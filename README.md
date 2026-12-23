# AIE_ML_CEP3_Spotify_Song_Cohorts

End-to-end ML capstone (CEP3) on **1,610 Rolling Stones Spotify tracks** across 18 raw features for song cohorting and recommendation design. Built under **CRISP-DM** and **Microsoft TDSP** standards, covering data auditing, popularity-threshold album recommendations, temporal correlation shifts, PCA variance diagnostics, K-Means vs. hierarchical clustering, cohort profiling, and track-level recommendation lookups.

- **Repository:** `https://github.com/MPradM/AIE_ML_CEP3_Spotify_Song_Cohorts.git`
- **Author:** Pradipta M. (`MPradM`)
- **Domain:** Music Streaming Analytics & Recommendation Systems

---

## Executive Summary

- **Dataset Integrity:** `1,610` rows × `18` raw columns (`0` nulls, `0` exact duplicate rows, `1,610` unique `id`/`uri` values, `954` unique track names reflecting reissues, deluxe editions, and live recordings; `497` tracks / `30.87%` with `liveness > 0.80`).
- **Popularity & Top-2 Album Sensitivity:** Popularity averages `20.79` (median `20.0`, range `0–80`, `17` zero-popularity tracks). Under `popularity >= 40` (`n = 119`), ***Exile On Main Street (2010 Re-Mastered)*** (`14` tracks, mean `46.21`) and ***Sticky Fingers (Remastered)*** (`10` tracks, mean `53.30`) form the headline top-2 recommendation pair (with *Let It Bleed* tied on count at `>= 50`).
- **Temporal Correlations:** Overall Pearson correlations with `popularity` span from `liveness` (`-0.2058`) and `speechiness` (`-0.1367`) to `danceability` (`0.1412`) and `loudness` (`0.1563`), with decade heatmaps showing shifting relationships across eras.
- **PCA & Clustering:** Standardizing the `10` intrinsic audio features (excluding `popularity` to prevent fame leakage) yields `6` PCA components for `84.13%` variance and `7` for `90.21%`. Across `K = 2..10`, **`K = 2`** maximizes silhouette (`0.2024`, inertia `12,657.61`, DB `1.7990`, CH `437.3155`), with **K-Means** outperforming **Agglomerative (Ward)** (`0.1555` silhouette).

---

## Cohort Profiles (`K = 2` K-Means)

| Cohort | Persona Label | Tracks | Share | Mean Pop. | Median Pop. | Live Share (`>0.80`) | Mean Duration | Acoustic Signature |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `0` | High-Energy / Live & Loud Catalog | 713 | 44.29% | 18.34 | 18.0 | 65.08% | 294.48 s | Higher `liveness` (+0.86z), `energy` (+0.67z), `speechiness` (+0.55z), `loudness` (+0.51z) |
| `1` | Danceable / Studio & Groove Catalog | 897 | 55.71% | 22.73 | 22.0 | 3.68% | 228.53 s | Higher `danceability` (+0.54z), `valence` (+0.36z); lower `liveness` (-0.69z), `energy` (-0.53z) |

> **Recommendation Caveat:** `K = 2` is the strict silhouette optimum on the 10-feature audio space and largely separates live/archival tracks from studio grooves. In production, pair cohort filtering with cosine audio similarity or finer sub-clusters (`K = 3`/`K = 4`) to avoid overly broad playlists.

---

## Repository Structure (TDSP)

```text
CEP3_Spotify_Song_Cohorts/
├── data/
│   ├── raw/                 # rolling_stones_spotify.csv, Data Dictionary.xlsx (gitignored)
│   ├── interim/             # JSON anchors & sensitivity logs (gitignored)
│   └── processed/           # Cleaned & clustered tables (gitignored; .gitkeep anchor)
├── models/                  # Fitted StandardScaler, PCA, and KMeans joblib artifacts (gitignored)
├── notebooks/
│   ├── 01_eda_cleaning_popularity.ipynb
│   ├── 02_pca_clustering_cohorts.ipynb
│   └── 03_cohorts_profiling_recommendations.ipynb
├── outputs/
│   ├── figures/             # Correlation, PCA, optimal-K, centroid, and cohort charts
│   ├── reports/             # Project briefs & summary docs
│   └── tables/              # CSV exports for correlations, PCA, K-sweep, benchmarks & cohorts
├── src/
│   ├── __init__.py
│   ├── data_prep.py
│   ├── features.py
│   └── clustering.py
├── .gitignore
├── requirements.txt
└── README.md

Pipeline Execution Order

    Run notebooks sequentially from notebooks/ (each exports decoupled anchors so downstream runs remain reproducible):

        01_eda_cleaning_popularity.ipynb — Audits schema/duplicates, drops Unnamed: 0, engineers release_year/decade/duration_sec/live & repeated-name flags, evaluates top-2 album sensitivity, plots decade popularity correlations, and exports rolling_stones_cleaned.parquet + 01_eda_anchor.json.

        02_pca_clustering_cohorts.ipynb — Standardizes the 10 audio features (StandardScaler), runs PCA variance/loading diagnostics, sweeps K = 2..10, benchmarks K-Means vs. Ward Agglomerative clustering, and exports rolling_stones_clustered.parquet + 02_clustering_anchor.json + joblib estimators.

        03_cohorts_profiling_recommendations.ipynb — Builds cohort centroids and persona labels, extracts representative tracks, plots popularity/decade splits, runs recommend_similar_tracks, and logs K = 3/K = 4 granularity checks.

Setup & Git Workflow

    python -m venv .venv
    .venv\Scripts\Activate.ps1
    pip install -r requirements.txt

    git init
    git add .
    git commit -m "feat: complete CEP3 Spotify song cohorts EDA, PCA, clustering, and profiling"
    git branch -M main
    git remote add origin [https://github.com/MPradM/AIE_ML_CEP3_Spotify_Song_Cohorts.git](https://github.com/MPradM/AIE_ML_CEP3_Spotify_Song_Cohorts.git)
    git push -u origin main


Author: MPradM (Pradipta M.)
