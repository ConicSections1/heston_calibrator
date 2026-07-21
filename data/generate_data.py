"""
generate_data.py
================
Generates a realistic synthetic SPX options chain and saves it to
``data/sample_options_chain.csv``.

The implied volatility surface is parametrised as a quadratic function of
log-forward-moneyness ``k = ln(K/F)``:

    IV(k, T) = σ_ATM(T)  +  β(T)·k  +  γ(T)·k²

where:
  σ_ATM(T) : ATM term structure (higher for short maturities — "vol cone")
  β(T)     : skew slope — negative for SPX (left-tail fear)
  γ(T)     : smile curvature (convexity) — higher for short maturities

This functional form is a first-order approximation to what the Heston model
produces, so the calibrator should fit it closely.

Run from the project root:
    python data/generate_data.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

# ── Output path ───────────────────────────────────────────────────────────────
OUTPUT = Path(__file__).resolve().parent / "sample_options_chain.csv"

# ── Market constants ──────────────────────────────────────────────────────────
S = 4_500.0   # SPX spot level
R = 0.052     # risk-free rate (52 bps, approximate SOFR-based)
Q = 0.014     # SPX dividend yield

# ── Maturities  ───────────────────────────────────────────────────────────────
# (expiry label, T in years)
MATURITIES = [
    ("2026-08-21", 21  / 252),   # 1 month
    ("2026-10-16", 63  / 252),   # 3 months
    ("2027-01-15", 126 / 252),   # 6 months
    ("2027-04-16", 189 / 252),   # 9 months
    ("2027-07-16", 252 / 252),   # 1 year
]

# ── Strike moneyness grid (K/S) ───────────────────────────────────────────────
MONEYNESS = np.array([
    0.75, 0.80, 0.85, 0.88, 0.90, 0.92, 0.94, 0.96,
    0.98, 1.00, 1.02, 1.04, 1.06, 1.08, 1.10, 1.15, 1.20,
])

# ── IV surface parametrisation (maturity-dependent) ───────────────────────────
# σ_ATM: ATM implied vol for each maturity
ATM_VOL = {
    21  / 252: 0.215,
    63  / 252: 0.200,
    126 / 252: 0.190,
    189 / 252: 0.183,
    252 / 252: 0.178,
}

np.random.seed(42)


def parametric_iv(k: float, T: float) -> float:
    """
    Quadratic parametric IV surface in log-forward-moneyness k = ln(K/F).

    Parameters
    ----------
    k : float
        Log-forward-moneyness (negative → OTM put, positive → OTM call).
    T : float
        Time to expiry in years.

    Returns
    -------
    float
        Implied volatility (e.g. 0.20 for 20%).
    """
    atm   = ATM_VOL[T]
    beta  = -0.07 / np.sqrt(T)   # skew slope  — negative (left skew)
    gamma = +0.05 / T             # smile curvature — positive (convex wings)
    iv    = atm + beta * k + gamma * k ** 2
    return float(np.clip(iv, 0.03, 1.20))   # clamp: 3% floor, 120% cap


def main() -> None:
    rows = []
    for expiry, T in MATURITIES:
        F = S * np.exp((R - Q) * T)

        for m in MONEYNESS:
            K = round(m * S)         # round to nearest dollar
            k = np.log(K / F)        # log-forward-moneyness

            # Base parametric IV + tiny market microstructure noise
            iv_base = parametric_iv(k, T)
            noise   = np.random.normal(0.0, 0.0015)   # ±15 bps 1-sigma noise
            iv      = float(np.clip(iv_base + noise, 0.03, 1.20))

            # Convention: OTM options — puts below spot, calls above spot
            option_type = "put" if K < S else "call"

            rows.append({
                "expiry_date":    expiry,
                "maturity_years": round(T, 6),
                "strike":         float(K),
                "spot":           S,
                "forward":        round(F, 4),
                "log_moneyness":  round(k, 5),
                "risk_free_rate": R,
                "dividend_yield": Q,
                "market_iv":      round(iv, 6),
                "option_type":    option_type,
            })

    df = pd.DataFrame(rows)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT, index=False)

    print(f"[OK] Generated {len(df)} options across {len(MATURITIES)} maturities.")
    print(f"     Saved -> {OUTPUT}")
    print()
    print(df.groupby("maturity_years")[["strike", "market_iv"]].agg(
        {"strike": ["min", "max", "count"], "market_iv": ["min", "max", "mean"]}
    ).round(4))


if __name__ == "__main__":
    main()
