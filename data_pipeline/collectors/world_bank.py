"""
World Bank Data Collector
==========================
Fetches economic and population indicators from the World Bank API.
Indicators: GDP, population, education, technology adoption, etc.
"""
from __future__ import annotations
import asyncio
import json
import logging
from pathlib import Path
from typing import Optional
import httpx

logger = logging.getLogger(__name__)

WORLD_BANK_API = "https://api.worldbank.org/v2"

# Key indicators mapped to our 6 societal dimensions
INDICATOR_MAP = {
    # Economy
    "NY.GDP.PCAP.KD": {"dimension": "economy", "name": "GDP per capita (constant 2015 USD)"},
    "NE.TRD.GNFS.ZS": {"dimension": "economy", "name": "Trade (% of GDP)"},
    "FP.CPI.TOTL.ZG": {"dimension": "economy", "name": "Inflation, consumer prices (%)"},

    # Technology
    "IT.NET.USER.ZS": {"dimension": "technology", "name": "Individuals using the Internet (%)"},
    "IT.CEL.SETS.P2": {"dimension": "technology", "name": "Mobile cellular subscriptions (per 100 people)"},
    "GB.XPD.RSDV.GD.ZS": {"dimension": "technology", "name": "R&D expenditure (% of GDP)"},

    # Education
    "SE.ADT.LITR.ZS": {"dimension": "education", "name": "Literacy rate, adult total (%)"},
    "SE.TER.ENRR": {"dimension": "education", "name": "School enrollment, tertiary (% gross)"},
    "SE.XPD.TOTL.GD.ZS": {"dimension": "education", "name": "Government expenditure on education (% of GDP)"},

    # Population
    "SP.POP.TOTL": {"dimension": "population", "name": "Population, total"},
    "SP.DYN.LE00.IN": {"dimension": "population", "name": "Life expectancy at birth, total"},
    "SP.URB.TOTL.IN.ZS": {"dimension": "population", "name": "Urban population (% of total)"},

    # Environment
    "EN.ATM.CO2E.PC": {"dimension": "environment", "name": "CO2 emissions (metric tons per capita)"},
    "EG.ELC.ACCS.ZS": {"dimension": "environment", "name": "Access to electricity (% of population)"},
    "AG.LND.FRST.ZS": {"dimension": "environment", "name": "Forest area (% of land area)"},
}

# Countries and country groups to collect
COUNTRIES = [
    "WLD",  # World aggregate
    "USA", "GBR", "DEU", "FRA", "JPN", "CHN", "IND", "BRA", "RUS", "ZAF",
    "KOR", "AUS", "CAN", "MEX", "IDN", "SAU", "TUR", "ARG", "EGY", "NGA",
]


class WorldBankCollector:
    """Async collector for World Bank indicators."""

    def __init__(
        self,
        output_dir: str = "./data/raw/world_bank",
        year_start: int = 1960,
        year_end: int = 2023,
        timeout: int = 30,
    ):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.year_start = year_start
        self.year_end = year_end
        self.timeout = timeout

    async def fetch_indicator(
        self,
        client: httpx.AsyncClient,
        country: str,
        indicator: str,
    ) -> list:
        """Fetch a single indicator for a country across all years."""
        url = (
            f"{WORLD_BANK_API}/country/{country}/indicator/{indicator}"
            f"?format=json&per_page=100&mrv=64&date={self.year_start}:{self.year_end}"
        )
        try:
            resp = await client.get(url, timeout=self.timeout)
            resp.raise_for_status()
            data = resp.json()
            if len(data) < 2 or not data[1]:
                return []
            return [
                {
                    "country": country,
                    "indicator": indicator,
                    "year": int(item["date"]),
                    "value": item["value"],
                }
                for item in data[1]
                if item.get("value") is not None
            ]
        except (httpx.HTTPError, Exception) as e:
            logger.warning(f"Failed to fetch {indicator} for {country}: {e}")
            return []

    async def collect_all(self) -> dict:
        """Collect all indicators for all countries."""
        results = {}
        total = len(COUNTRIES) * len(INDICATOR_MAP)
        completed = 0

        async with httpx.AsyncClient() as client:
            for country in COUNTRIES:
                country_data = []
                tasks = [
                    self.fetch_indicator(client, country, indicator)
                    for indicator in INDICATOR_MAP
                ]
                # Rate-limit: process in batches of 5
                for i in range(0, len(tasks), 5):
                    batch = tasks[i : i + 5]
                    batch_results = await asyncio.gather(*batch)
                    for rows in batch_results:
                        country_data.extend(rows)
                    completed += len(batch)
                    await asyncio.sleep(0.5)  # Be polite to the API

                results[country] = country_data
                logger.info(f"Collected {len(country_data)} records for {country} ({completed}/{total})")

        # Save
        output_file = self.output_dir / "world_bank_indicators.json"
        with open(output_file, "w") as f:
            json.dump(results, f, indent=2)
        logger.info(f"Saved to {output_file}")
        return results

    def load_cached(self) -> Optional[dict]:
        """Load previously collected data."""
        cache = self.output_dir / "world_bank_indicators.json"
        if cache.exists():
            with open(cache) as f:
                return json.load(f)
        return None

    def to_dataframe(self, data: dict):
        """Convert collected data to a pandas DataFrame."""
        import pandas as pd
        rows = []
        for country, records in data.items():
            rows.extend(records)
        if not rows:
            return pd.DataFrame()
        df = pd.DataFrame(rows)
        df["dimension"] = df["indicator"].map(
            lambda x: INDICATOR_MAP.get(x, {}).get("dimension", "unknown")
        )
        df["indicator_name"] = df["indicator"].map(
            lambda x: INDICATOR_MAP.get(x, {}).get("name", x)
        )
        return df.sort_values(["country", "indicator", "year"])


async def main():
    logging.basicConfig(level=logging.INFO)
    collector = WorldBankCollector()

    cached = collector.load_cached()
    if cached:
        logger.info("Using cached data")
        data = cached
    else:
        logger.info("Fetching from World Bank API...")
        data = await collector.collect_all()

    df = collector.to_dataframe(data)
    logger.info(f"Total records: {len(df)}")
    logger.info(f"Dimensions: {df['dimension'].value_counts().to_dict()}")


if __name__ == "__main__":
    asyncio.run(main())
