"""
Data Preprocessing Pipeline
=============================
Cleans, normalizes, and structures raw data for model training.
Handles missing values, outliers, and multi-source alignment.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional
import logging

logger = logging.getLogger(__name__)

DIMENSIONS = ["economy", "technology", "education", "population", "politics", "environment"]


class IndicatorNormalizer:
    """Min-max normalization with outlier clipping per indicator."""

    def __init__(self, clip_percentile: float = 99.0):
        self.clip_percentile = clip_percentile
        self.stats: dict = {}

    def fit(self, df: pd.DataFrame):
        for indicator in df["indicator"].unique():
            vals = df.loc[df["indicator"] == indicator, "value"].dropna()
            if len(vals) < 5:
                continue
            lo = vals.quantile(0.01)
            hi = vals.quantile(self.clip_percentile / 100)
            self.stats[indicator] = {"min": lo, "max": hi}

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        for indicator, stats in self.stats.items():
            mask = df["indicator"] == indicator
            if not mask.any():
                continue
            lo, hi = stats["min"], stats["max"]
            rng = hi - lo
            if rng < 1e-9:
                df.loc[mask, "value_norm"] = 50.0
            else:
                clipped = df.loc[mask, "value"].clip(lo, hi)
                df.loc[mask, "value_norm"] = ((clipped - lo) / rng * 100).round(3)
        if "value_norm" not in df.columns:
            df["value_norm"] = df["value"]
        return df


class MissingValueImputer:
    """
    Imputes missing values using:
      1. Linear interpolation within a country-indicator series
      2. Median fill from same dimension-year across countries
      3. Forward/backward fill for remaining gaps
    """

    def impute(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        groups = df.groupby(["country", "indicator"])
        filled_parts = []

        for (country, indicator), group in groups:
            g = group.sort_values("year").copy()
            g["value"] = g["value"].interpolate(method="linear", limit_direction="both")
            filled_parts.append(g)

        df = pd.concat(filled_parts).reset_index(drop=True)

        # Median fill by dimension-year for remaining NaNs
        for dim in DIMENSIONS:
            dim_mask = df["dimension"] == dim
            year_medians = (
                df.loc[dim_mask].groupby("year")["value"].transform("median")
            )
            df.loc[dim_mask & df["value"].isna(), "value"] = year_medians[
                dim_mask & df["value"].isna()
            ]

        df["value"] = df["value"].ffill().bfill()
        return df


class DimensionAggregator:
    """
    Aggregates multiple indicators per dimension into a single
    composite index using PCA-inspired weighted combination.
    """

    INDICATOR_WEIGHTS = {
        "economy": {
            "NY.GDP.PCAP.KD": 0.6,
            "NE.TRD.GNFS.ZS": 0.25,
            "FP.CPI.TOTL.ZG": -0.15,
        },
        "technology": {
            "IT.NET.USER.ZS": 0.5,
            "IT.CEL.SETS.P2": 0.3,
            "GB.XPD.RSDV.GD.ZS": 0.2,
        },
        "education": {
            "SE.ADT.LITR.ZS": 0.5,
            "SE.TER.ENRR": 0.3,
            "SE.XPD.TOTL.GD.ZS": 0.2,
        },
        "population": {
            "SP.POP.TOTL": 0.3,
            "SP.DYN.LE00.IN": 0.5,
            "SP.URB.TOTL.IN.ZS": 0.2,
        },
        "environment": {
            "EN.ATM.CO2E.PC": -0.5,
            "EG.ELC.ACCS.ZS": 0.3,
            "AG.LND.FRST.ZS": 0.2,
        },
    }

    def aggregate(self, df: pd.DataFrame) -> pd.DataFrame:
        """Produce a composite index per dimension per country per year."""
        records = []
        for country in df["country"].unique():
            for year in df["year"].unique():
                mask = (df["country"] == country) & (df["year"] == year)
                row_data = df.loc[mask].set_index("indicator")["value_norm"]

                for dim, weights in self.INDICATOR_WEIGHTS.items():
                    total_weight = 0.0
                    weighted_sum = 0.0
                    for indicator, w in weights.items():
                        if indicator in row_data and not pd.isna(row_data[indicator]):
                            weighted_sum += row_data[indicator] * w
                            total_weight += abs(w)
                    if total_weight > 0:
                        composite = weighted_sum / total_weight
                        records.append({
                            "country": country,
                            "year": year,
                            "dimension": dim,
                            "composite_index": round(float(composite), 3),
                        })

        return pd.DataFrame(records).sort_values(["country", "dimension", "year"])


def run_pipeline(raw_data_path: str, output_path: str):
    """Full preprocessing pipeline."""
    logger.info("Loading raw data...")
    df = pd.read_json(raw_data_path)

    logger.info("Imputing missing values...")
    imputer = MissingValueImputer()
    df = imputer.impute(df)

    logger.info("Normalizing indicators...")
    normalizer = IndicatorNormalizer()
    normalizer.fit(df)
    df = normalizer.transform(df)

    logger.info("Aggregating dimensions...")
    aggregator = DimensionAggregator()
    df_agg = aggregator.aggregate(df)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    df_agg.to_csv(output_path, index=False)
    logger.info(f"Saved preprocessed data: {output_path} ({len(df_agg)} rows)")

    return df_agg
