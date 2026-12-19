"""Synthetic financial transaction dataset generator with realistic noise, seasonality, and anomalies."""

from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# Merchant templates: category -> list of (merchant_name, mean_amount, std_amount)
MERCHANT_CATALOG: Dict[str, List[Tuple[str, float, float]]] = {
    "Food & Dining": [
        ("STARBUCKS", 7.5, 3.0),
        ("CHIPOTLE MEXICAN GRILL", 16.0, 5.0),
        ("SWEETGREEN", 18.5, 4.5),
        ("UBER EATS", 29.0, 11.0),
        ("DOORDASH", 32.0, 12.0),
        ("PANERA BREAD", 15.0, 4.5),
        ("LOCAL BISTRO", 48.0, 18.0),
        ("DOMINOS PIZZA", 24.0, 7.0),
    ],
    "Groceries": [
        ("WHOLE FOODS MARKET", 88.0, 32.0),
        ("TRADER JOES", 64.0, 22.0),
        ("COSTCO WHOLESALE", 145.0, 45.0),
        ("KROGER GROCERY", 72.0, 26.0),
        ("ALDI SUPERMARKET", 52.0, 18.0),
        ("TARGET GROCERY", 58.0, 20.0),
    ],
    "Transportation": [
        ("UBER TRIP", 22.0, 9.0),
        ("LYFT RIDE", 20.0, 8.5),
        ("SHELL SERVICE STATION", 46.0, 12.0),
        ("CHEVRON GAS", 44.0, 11.0),
        ("METRO TRANSIT PASS", 35.0, 10.0),
        ("CITY PARKING GARAGE", 18.0, 7.0),
    ],
    "Shopping": [
        ("AMZN MKTP US", 54.0, 28.0),
        ("TARGET STORE", 62.0, 25.0),
        ("BEST BUY", 125.0, 60.0),
        ("NIKE RETAIL", 95.0, 35.0),
        ("ZARA USA", 78.0, 30.0),
        ("IKEA HOME", 110.0, 45.0),
    ],
    "Utilities & Bills": [
        ("CON EDISON ELECTRIC", 115.0, 28.0),
        ("AT&T WIRELESS", 78.0, 10.0),
        ("VERIZON FIOS INTERNET", 68.0, 8.0),
        ("CITY WATER UTILITY", 48.0, 12.0),
        ("STATE FARM INSURANCE", 132.0, 15.0),
    ],
    "Entertainment": [
        ("NETFLIX.COM", 17.99, 2.0),
        ("SPOTIFY USA", 11.99, 1.5),
        ("AMC THEATRES", 28.0, 9.0),
        ("STEAM GAMES", 34.0, 18.0),
        ("TICKETMASTER", 85.0, 35.0),
        ("AMZN DIGITAL VIDEO", 14.0, 5.0),
    ],
    "Healthcare": [
        ("CVS PHARMACY", 28.0, 14.0),
        ("WALGREENS", 26.0, 12.0),
        ("CITY DENTAL CARE", 140.0, 45.0),
        ("QUEST DIAGNOSTICS", 75.0, 25.0),
        ("OPTUM CLINIC", 95.0, 30.0),
    ],
    "Travel": [
        ("DELTA AIR LINES", 320.0, 95.0),
        ("UNITED AIRLINES", 340.0, 105.0),
        ("MARRIOTT HOTELS", 215.0, 65.0),
        ("AIRBNB", 185.0, 60.0),
        ("HERTZ CAR RENTAL", 140.0, 40.0),
    ],
}

CATEGORY_WEIGHTS: Dict[str, float] = {
    "Food & Dining": 0.24,
    "Groceries": 0.20,
    "Transportation": 0.16,
    "Shopping": 0.14,
    "Utilities & Bills": 0.08,
    "Entertainment": 0.09,
    "Healthcare": 0.05,
    "Travel": 0.04,
}

PREFIXES = ["", "", "", "POS DEBIT ", "SQ *", "TST* ", "ONLINE ", "VISA "]
PAYMENT_METHODS = ["Credit Card", "Debit Card", "UPI / Wallet", "Auto-Debit"]


def _format_noisy_merchant(merchant: str, rng: np.random.Generator) -> str:
    """Apply realistic bank-statement formatting, store IDs, and minor OCR/typo noise."""
    prefix = rng.choice(PREFIXES)
    suffix = ""
    roll = rng.random()
    if roll < 0.35:
        suffix = f" #{int(rng.integers(100, 9999))}"
    elif roll < 0.55:
        code = "".join(rng.choice(list("ABCDEFGHJKLMNPQRSTUVWXYZ0123456789"), size=5))
        suffix = f"*{code}"
    elif roll < 0.70:
        city = rng.choice(["NYC", "SF", "AUSTIN", "CHICAGO", "SEATTLE"])
        suffix = f" - {city}"

    text = f"{prefix}{merchant}{suffix}".strip()

    # Inject occasional realistic character typo (6% chance)
    if rng.random() < 0.06 and len(text) > 8:
        idx = int(rng.integers(2, len(text) - 2))
        if text[idx].isalpha():
            text = text[:idx] + text[idx + 1 :]

    if rng.random() < 0.2:
        text = text.lower()
    return text


def _seasonal_multiplier(category: str, month: int, month_index: int) -> float:
    """Return seasonal + mild trend multiplier for realistic forecasting signal."""
    trend = 1.0 + 0.006 * month_index
    if category in ("Shopping", "Entertainment") and month in (11, 12):
        return trend * 1.32
    if category == "Travel" and month in (6, 7, 8, 12):
        return trend * 1.28
    if category == "Utilities & Bills" and month in (1, 2, 7, 8):
        return trend * 1.18
    if category == "Food & Dining" and month in (5, 6, 7):
        return trend * 1.10
    return trend


def generate_transactions(
    n_months: int = 18,
    avg_monthly_transactions: int = 140,
    anomaly_rate: float = 0.035,
    seed: int = 42,
    end_date: Optional[datetime] = None,
) -> pd.DataFrame:
    """Generate a reproducible synthetic expense dataset."""
    rng = np.random.default_rng(seed)
    end_dt = end_date or datetime(2026, 11, 30)
    start_dt = (end_dt.replace(day=1) - pd.DateOffset(months=n_months - 1)).to_pydatetime()

    categories = list(CATEGORY_WEIGHTS.keys())
    probs = np.array([CATEGORY_WEIGHTS[c] for c in categories])
    probs = probs / probs.sum()

    rows: List[Dict[str, object]] = []
    tx_id = 1

    for m_idx in range(n_months):
        month_start = (start_dt + pd.DateOffset(months=m_idx)).to_pydatetime()
        next_month = (month_start + pd.DateOffset(months=1)).to_pydatetime()
        days_in_month = (next_month - month_start).days

        # Seasonal volume boost in Nov/Dec
        vol_boost = 1.15 if month_start.month in (11, 12) else 1.0
        n_tx = int(rng.poisson(avg_monthly_transactions * vol_boost))

        for _ in range(n_tx):
            category = str(rng.choice(categories, p=probs))
            merchant, mean_amt, std_amt = MERCHANT_CATALOG[category][
                int(rng.integers(0, len(MERCHANT_CATALOG[category])))
            ]
            day_offset = int(rng.integers(0, days_in_month))
            hour = int(rng.integers(7, 23))
            minute = int(rng.integers(0, 60))
            tx_dt = month_start + timedelta(days=day_offset, hours=hour, minutes=minute)

            mult = _seasonal_multiplier(category, tx_dt.month, m_idx)
            # Weekend bump for dining/entertainment
            if tx_dt.weekday() >= 5 and category in ("Food & Dining", "Entertainment"):
                mult *= 1.15

            amount = float(max(2.5, rng.normal(mean_amt * mult, std_amt)))
            is_anomaly = False

            if rng.random() < anomaly_rate:
                is_anomaly = True
                spike = float(rng.uniform(3.8, 8.5))
                amount = float(round(mean_amt * spike, 2))

            payment_method = (
                "Auto-Debit"
                if category == "Utilities & Bills" and rng.random() < 0.7
                else str(rng.choice(PAYMENT_METHODS[:3]))
            )

            rows.append(
                {
                    "transaction_id": f"TX-{tx_id:05d}",
                    "timestamp": tx_dt.strftime("%Y-%m-%d %H:%M:%S"),
                    "description": _format_noisy_merchant(merchant, rng),
                    "amount": round(amount, 2),
                    "payment_method": payment_method,
                    "category": category,
                    "is_anomaly_ground_truth": is_anomaly,
                }
            )
            tx_id += 1

    df = pd.DataFrame(rows).sort_values("timestamp").reset_index(drop=True)
    return df


def save_transactions(df: pd.DataFrame, output_path: Path) -> Path:
    """Persist generated transactions to CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return output_path
