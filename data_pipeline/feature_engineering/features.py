"""
Feature Engineering Pipeline
==============================
Transforms preprocessed societal indicators into model-ready features.
Generates lag features, rolling statistics, interaction terms, and
event embeddings for use by all ML models.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from typing import List, Tuple
import logging

logger = logging.getLogger(__name__)

DIMENSIONS = ["economy", "technology", "education", "population", "politics", "environment"]


class LagFeatureGenerator:
    """Creates lag features at 1, 5, 10, 20 year intervals."""

    def __init__(self, lags: List[int] = [1, 5, 10, 20]):
        self.lags = lags

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy().sort_values(["country", "dimension", "year"])
        for lag in self.lags:
            col = f"composite_index_lag{lag}"
            df[col] = df.groupby(["country", "dimension"])["composite_index"].shift(lag)
        return df


class RollingStatisticsGenerator:
    """Rolling mean, std, and trend over 5, 10, 20-year windows."""

    def __init__(self, windows: List[int] = [5, 10, 20]):
        self.windows = windows

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy().sort_values(["country", "dimension", "year"])
        grouped = df.groupby(["country", "dimension"])["composite_index"]
        for w in self.windows:
            df[f"rolling_mean_{w}"] = grouped.transform(
                lambda x: x.rolling(w, min_periods=max(1, w // 2)).mean()
            )
            df[f"rolling_std_{w}"] = grouped.transform(
                lambda x: x.rolling(w, min_periods=max(1, w // 2)).std().fillna(0)
            )
            # Growth rate over window
            df[f"growth_rate_{w}"] = grouped.transform(
                lambda x: x.pct_change(periods=w).fillna(0)
            )
        return df


class InteractionFeatureGenerator:
    """Cross-dimension interaction terms (economy × technology, etc.)."""

    PAIRS = [
        ("economy", "technology"),
        ("technology", "education"),
        ("economy", "education"),
        ("population", "environment"),
        ("politics", "economy"),
    ]

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df_wide = df.pivot_table(
            index=["country", "year"],
            columns="dimension",
            values="composite_index",
            aggfunc="first",
        ).reset_index()
        for d1, d2 in self.PAIRS:
            if d1 in df_wide.columns and d2 in df_wide.columns:
                df_wide[f"interact_{d1}_{d2}"] = df_wide[d1] * df_wide[d2] / 100.0
        # Melt back
        df_melted = df_wide.melt(
            id_vars=["country", "year"],
            var_name="feature_name",
            value_name="feature_value",
        )
        return df_melted


class SequenceBuilder:
    """Builds fixed-length sequences for Transformer input."""

    def __init__(self, seq_len: int = 50, stride: int = 1):
        self.seq_len = seq_len
        self.stride = stride

    def build_sequences(
        self,
        df: pd.DataFrame,
        feature_cols: List[str],
        target_col: str = "composite_index",
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Returns:
            X: (N, seq_len, n_features)
            y: (N, n_dims) — target at t+1
            years: (N, seq_len) — year values
        """
        X_list, y_list, yr_list = [], [], []

        for (country, dimension), group in df.groupby(["country", "dimension"]):
            group = group.sort_values("year")
            values = group[feature_cols].fillna(0).values
            targets = group[target_col].fillna(0).values
            years = group["year"].values

            for start in range(0, len(group) - self.seq_len, self.stride):
                end = start + self.seq_len
                if end >= len(group):
                    break
                X_list.append(values[start:end])
                y_list.append(targets[end])
                yr_list.append(years[start:end])

        if not X_list:
            return np.zeros((0, self.seq_len, len(feature_cols))), np.zeros((0,)), np.zeros((0, self.seq_len))

        return (
            np.array(X_list, dtype=np.float32),
            np.array(y_list, dtype=np.float32),
            np.array(yr_list, dtype=np.int32),
        )


def run_feature_engineering(
    preprocessed_path: str = "./data/processed/indicators_clean.csv",
    output_path: str = "./data/features/model_features.parquet",
) -> pd.DataFrame:
    """Full feature engineering pipeline."""
    logger.info(f"Loading preprocessed data from {preprocessed_path}")
    df = pd.read_csv(preprocessed_path)

    logger.info("Generating lag features...")
    lag_gen = LagFeatureGenerator(lags=[1, 5, 10, 20])
    df = lag_gen.transform(df)

    logger.info("Generating rolling statistics...")
    roll_gen = RollingStatisticsGenerator(windows=[5, 10, 20])
    df = roll_gen.transform(df)

    # Fill NaN from lag/rolling at start of series
    feature_cols = [c for c in df.columns if c not in ["country", "dimension", "year"]]
    df[feature_cols] = df[feature_cols].fillna(0)

    import pathlib
    pathlib.Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, index=False)
    logger.info(f"Features saved to {output_path}. Shape: {df.shape}")
    return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    run_feature_engineering()
