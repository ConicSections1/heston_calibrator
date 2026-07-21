"""
utils.py
========
Utility functions for data loading, Black-Scholes analytics,
implied-volatility inversion (bisection), and volatility surface
visualisation with a professional dark quantitative finance aesthetic.

All functions are pure (stateless) and depend only on the standard
scientific Python stack (numpy, scipy, pandas, matplotlib).
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 — registers 3-D projection
from scipy.stats import norm


# ─────────────────────────────────────────────────────────────────────────────
# Colour palette — dark quant-finance aesthetic
# ─────────────────────────────────────────────────────────────────────────────

_P = {
    "market":  "#00B4D8",   # cyan-blue   — market data
    "model":   "#F77F00",   # amber       — model surface
    "pos":     "#06D6A0",   # emerald     — positive / good
    "neg":     "#EF233C",   # crimson     — negative / bad / error
    "bg":      "#0D1117",   # near-black  — figure background
    "panel":   "#161B22",   # dark grey   — axes background
    "grid":    "#21262D",   # mid grey    — grid lines
    "text":    "#E6EDF3",   # off-white   — all labels / titles
    "muted":   "#8B949E",   # muted grey  — secondary text
}


# ─────────────────────────────────────────────────────────────────────────────
# Black-Scholes Pricing & Greeks
# ─────────────────────────────────────────────────────────────────────────────

def black_scholes_price(
    S: float,
    K: float,
    T: float,
    r: float,
    q: float,
    sigma: float,
    option_type: str = "call",
) -> float:
    """
    Compute the Black-Scholes price for a European vanilla option.

    Parameters
    ----------
    S : float
        Current spot price of the underlying asset.
    K : float
        Option strike price.
    T : float
        Time to expiry in years.  Use ``T = 0`` for expired options.
    r : float
        Continuously compounded risk-free interest rate (e.g. 0.05 for 5%).
    q : float
        Continuously compounded dividend / convenience yield.
    sigma : float
        Annualised Black-Scholes implied volatility (e.g. 0.20 for 20%).
    option_type : str, optional
        ``'call'`` or ``'put'``.  Default ``'call'``.

    Returns
    -------
    float
        Black-Scholes option price.  Returns the intrinsic value when
        ``T <= 0`` or ``sigma <= 0``.
    """
    if T <= 0.0 or sigma <= 0.0:
        if option_type == "call":
            return max(0.0, S * np.exp(-q * max(T, 0)) - K * np.exp(-r * max(T, 0)))
        return max(0.0, K * np.exp(-r * max(T, 0)) - S * np.exp(-q * max(T, 0)))

    sqrt_T = np.sqrt(T)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma ** 2) * T) / (sigma * sqrt_T)
    d2 = d1 - sigma * sqrt_T

    disc_S = S * np.exp(-q * T)
    disc_K = K * np.exp(-r * T)

    if option_type == "call":
        return disc_S * norm.cdf(d1) - disc_K * norm.cdf(d2)
    return disc_K * norm.cdf(-d2) - disc_S * norm.cdf(-d1)


def bs_vega(
    S: float,
    K: float,
    T: float,
    r: float,
    q: float,
    sigma: float,
) -> float:
    """
    Compute Black-Scholes vega: ∂V/∂σ.

    Vega is identical for calls and puts (by put-call parity) and measures the
    option's dollar sensitivity to a 1-unit (100 vol-point) move in σ.
    On the desk, vega is typically quoted in PnL per 1% move in vol.

    Parameters
    ----------
    S, K, T, r, q, sigma : float
        Same as :func:`black_scholes_price`.

    Returns
    -------
    float
        Vega (∂V/∂σ).  Zero when ``T <= 0`` or ``sigma <= 0``.
    """
    if T <= 0.0 or sigma <= 0.0:
        return 0.0
    sqrt_T = np.sqrt(T)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma ** 2) * T) / (sigma * sqrt_T)
    return S * np.exp(-q * T) * norm.pdf(d1) * sqrt_T


def bs_implied_vol(
    price: float,
    S: float,
    K: float,
    T: float,
    r: float,
    q: float,
    option_type: str = "call",
    tol: float = 1e-7,
    max_iter: int = 300,
) -> float:
    """
    Invert the Black-Scholes formula to recover implied volatility.

    Uses a bracketed bisection search (guaranteed to converge) with no
    dependence on a good initial guess.  Safe for deep OTM/ITM options
    where Newton-Raphson frequently diverges due to near-zero vega.

    Parameters
    ----------
    price : float
        Observed market or model option price to invert.
    S, K, T, r, q : float
        Same as :func:`black_scholes_price`.
    option_type : str, optional
        ``'call'`` or ``'put'``.
    tol : float, optional
        Price-space convergence tolerance.  Default ``1e-7``.
    max_iter : int, optional
        Maximum bisection iterations.  Default ``300``.

    Returns
    -------
    float
        Implied volatility in the same units as ``sigma`` (i.e. 0.20 = 20%).
        Returns ``np.nan`` when the price violates no-arbitrage bounds or
        the root cannot be bracketed.
    """
    if T <= 0.0:
        return np.nan

    # ── No-arbitrage lower bound check ───────────────────────────────────────
    fwd  = S * np.exp((r - q) * T)
    disc = np.exp(-r * T)
    if option_type == "call":
        lb = max(0.0, disc * (fwd - K))
    else:
        lb = max(0.0, disc * (K - fwd))

    if price <= lb + 1e-10:
        return np.nan

    # ── Bisection on σ ∈ [1e-6, 10.0] ────────────────────────────────────────
    low, high = 1e-6, 10.0

    # Verify root is bracketed at the high end
    if black_scholes_price(S, K, T, r, q, high, option_type) < price:
        return np.nan  # price too large to be explained by any finite σ

    for _ in range(max_iter):
        mid = 0.5 * (low + high)
        mid_price = black_scholes_price(S, K, T, r, q, mid, option_type)
        err = mid_price - price
        if abs(err) < tol or (high - low) < 1e-12:
            return mid
        if err < 0.0:
            low = mid
        else:
            high = mid

    return 0.5 * (low + high)


# ─────────────────────────────────────────────────────────────────────────────
# Data I/O
# ─────────────────────────────────────────────────────────────────────────────

def load_options_data(path: str | Path) -> pd.DataFrame:
    """
    Load and validate an options-chain CSV file.

    Expected columns (all required):
        ``expiry_date``, ``maturity_years``, ``strike``, ``spot``,
        ``risk_free_rate``, ``dividend_yield``, ``market_iv``, ``option_type``.

    Parameters
    ----------
    path : str or Path
        Path to the CSV file (absolute or relative to the working directory).

    Returns
    -------
    pd.DataFrame
        Validated DataFrame with correct dtypes and no NaN rows.

    Raises
    ------
    FileNotFoundError
        If *path* does not point to an existing file.
    ValueError
        If any required column is absent from the CSV.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Options data file not found: {path.resolve()}")

    df = pd.read_csv(path, parse_dates=["expiry_date"])

    required = {
        "expiry_date", "maturity_years", "strike", "spot",
        "risk_free_rate", "dividend_yield", "market_iv", "option_type",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {sorted(missing)}")

    numeric_cols = ["maturity_years", "strike", "spot",
                    "risk_free_rate", "dividend_yield", "market_iv"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=list(required)).reset_index(drop=True)
    df["option_type"] = df["option_type"].str.lower().str.strip()
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────────────────────────────────────

def _style_3d_ax(ax: plt.Axes) -> None:
    """Apply the dark quant-finance look to a 3-D axes object."""
    ax.set_facecolor(_P["panel"])
    for pane in [ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane]:
        pane.fill = False
        pane.set_edgecolor(_P["grid"])
    ax.tick_params(colors=_P["text"], labelsize=8)
    ax.xaxis.label.set_color(_P["text"])
    ax.yaxis.label.set_color(_P["text"])
    ax.zaxis.label.set_color(_P["text"])
    ax.title.set_color(_P["text"])


def _style_2d_ax(ax: plt.Axes) -> None:
    """Apply the dark quant-finance look to a 2-D axes object."""
    ax.set_facecolor(_P["panel"])
    ax.tick_params(colors=_P["text"], labelsize=8)
    ax.xaxis.label.set_color(_P["text"])
    ax.yaxis.label.set_color(_P["text"])
    ax.title.set_color(_P["text"])
    for spine in ax.spines.values():
        spine.set_edgecolor(_P["grid"])
    ax.grid(True, color=_P["grid"], linestyle=":", alpha=0.6)


# ─────────────────────────────────────────────────────────────────────────────
# Plotting
# ─────────────────────────────────────────────────────────────────────────────

def plot_vol_surface(
    df: pd.DataFrame,
    iv_col: str = "market_iv",
    title: str = "Implied Volatility Surface",
    color: str | None = None,
) -> plt.Figure:
    """
    Render a 3-D implied volatility surface (strike × maturity × IV).

    Parameters
    ----------
    df : pd.DataFrame
        Options chain with columns ``maturity_years``, ``strike``, and *iv_col*.
    iv_col : str, optional
        Name of the implied-volatility column to plot.  Default ``'market_iv'``.
    title : str, optional
        Figure title.
    color : str, optional
        Override the surface colour.  Uses the ``'plasma'`` colour map by
        default (IV-scaled).

    Returns
    -------
    plt.Figure
        Matplotlib figure object (caller can call ``plt.show()`` or save).
    """
    fig = plt.figure(figsize=(13, 7), facecolor=_P["bg"])
    ax  = fig.add_subplot(111, projection="3d")
    _style_3d_ax(ax)

    T  = df["maturity_years"].values
    K  = df["strike"].values
    IV = df[iv_col].values * 100.0  # express as percentage

    # Triangulated surface (handles non-uniform grids)
    try:
        surf = ax.plot_trisurf(
            T, K, IV,
            cmap="plasma" if color is None else None,
            color=color,
            alpha=0.80,
            linewidth=0.2,
            edgecolor="none",
        )
        if color is None:
            cbar = fig.colorbar(surf, ax=ax, shrink=0.45, pad=0.08)
            cbar.set_label("Implied Volatility (%)", color=_P["text"])
            cbar.ax.yaxis.set_tick_params(color=_P["text"])
            plt.setp(cbar.ax.yaxis.get_ticklabels(), color=_P["text"])
    except Exception:
        # Fallback: scatter when triangulation fails (too few unique points)
        sc = ax.scatter(T, K, IV, c=IV, cmap="plasma", s=50, alpha=0.9)
        fig.colorbar(sc, ax=ax, shrink=0.45, pad=0.08)

    ax.set_xlabel("Maturity (years)", labelpad=10)
    ax.set_ylabel("Strike", labelpad=10)
    ax.set_zlabel("IV (%)", labelpad=8)
    ax.set_title(title, fontsize=14, pad=20)
    fig.tight_layout()
    return fig


def plot_calibration_comparison(
    market_df: pd.DataFrame,
    model_df: pd.DataFrame,
    market_iv_col: str = "market_iv",
    model_iv_col: str = "model_iv",
) -> plt.Figure:
    """
    Three-panel diagnostic figure: market surface | model surface | fit-error heatmap.

    Parameters
    ----------
    market_df : pd.DataFrame
        Market options chain with ``maturity_years``, ``strike``, *market_iv_col*.
    model_df : pd.DataFrame
        Model surface with the same structure, plus *model_iv_col*.
    market_iv_col, model_iv_col : str
        Column names for market and model IVs respectively.

    Returns
    -------
    plt.Figure
        The three-panel comparison figure.
    """
    fig = plt.figure(figsize=(20, 6), facecolor=_P["bg"])

    # ── Panel 1: Market surface ───────────────────────────────────────────────
    ax1 = fig.add_subplot(131, projection="3d")
    _style_3d_ax(ax1)
    T_m, K_m = market_df["maturity_years"].values, market_df["strike"].values
    IV_m = market_df[market_iv_col].values * 100
    try:
        ax1.plot_trisurf(T_m, K_m, IV_m, color=_P["market"], alpha=0.80,
                         linewidth=0.1, edgecolor="none")
    except Exception:
        ax1.scatter(T_m, K_m, IV_m, c=_P["market"], s=30, alpha=0.9)
    ax1.set_xlabel("T (yrs)", fontsize=8); ax1.set_ylabel("Strike", fontsize=8)
    ax1.set_zlabel("IV (%)", fontsize=8); ax1.set_title("Market IV Surface", fontsize=11)

    # ── Panel 2: Model surface ────────────────────────────────────────────────
    ax2 = fig.add_subplot(132, projection="3d")
    _style_3d_ax(ax2)
    T_mod = model_df["maturity_years"].values
    K_mod = model_df["strike"].values
    IV_mod = model_df[model_iv_col].fillna(method="ffill").values * 100
    try:
        ax2.plot_trisurf(T_mod, K_mod, IV_mod, color=_P["model"], alpha=0.80,
                         linewidth=0.1, edgecolor="none")
    except Exception:
        ax2.scatter(T_mod, K_mod, IV_mod, c=_P["model"], s=30, alpha=0.9)
    ax2.set_xlabel("T (yrs)", fontsize=8); ax2.set_ylabel("Strike", fontsize=8)
    ax2.set_zlabel("IV (%)", fontsize=8)
    ax2.set_title("Heston Model IV Surface", fontsize=11)

    # ── Panel 3: Fit-error heatmap ────────────────────────────────────────────
    ax3 = fig.add_subplot(133)
    _style_2d_ax(ax3)

    # Merge and compute residuals in basis points
    merged = market_df[["maturity_years", "strike", market_iv_col]].copy()
    merged["model_iv"] = model_df[model_iv_col].values
    merged["err_bps"] = (merged["model_iv"] - merged[market_iv_col]) * 10_000

    try:
        pivot = merged.pivot_table(
            index="strike", columns="maturity_years",
            values="err_bps", aggfunc="mean"
        )
        # Sort so low strikes are at bottom
        pivot = pivot.sort_index(ascending=False)
        im = ax3.imshow(
            pivot.values, aspect="auto", cmap="RdYlGn_r",
            vmin=-50, vmax=50, origin="upper",
        )
        ax3.set_xticks(range(len(pivot.columns)))
        ax3.set_xticklabels([f"{t:.2f}y" for t in pivot.columns],
                             color=_P["text"], fontsize=7, rotation=45)
        ax3.set_yticks(range(len(pivot.index)))
        ax3.set_yticklabels([f"{int(k)}" for k in pivot.index],
                             color=_P["text"], fontsize=7)
        cbar = fig.colorbar(im, ax=ax3, shrink=0.70)
        cbar.set_label("Error (bps)", color=_P["text"])
        plt.setp(cbar.ax.yaxis.get_ticklabels(), color=_P["text"])
    except Exception as exc:
        ax3.text(0.5, 0.5, f"Heatmap error:\n{exc}",
                 ha="center", va="center", color=_P["text"])

    ax3.set_title("Model vs. Market Fit Error", fontsize=11)
    fig.suptitle("Heston Calibration — Surface Comparison",
                 color=_P["text"], fontsize=14, y=1.01)
    fig.tight_layout()
    return fig


def plot_skew_by_maturity(
    df: pd.DataFrame,
    iv_col: str = "market_iv",
    model_col: Optional[str] = None,
) -> plt.Figure:
    """
    Plot the implied-volatility smile/skew curve for each available maturity.

    This is the most frequently used diagnostic chart on the desk: it shows
    how well the model captures the shape of each individual smile before
    looking at the aggregate surface error.

    Parameters
    ----------
    df : pd.DataFrame
        Options chain with ``maturity_years``, ``strike``, and *iv_col*.
        If *model_col* is supplied, must also contain that column.
    iv_col : str, optional
        Market IV column name.
    model_col : str, optional
        Model IV column name.  If given, overlaid on the same panel.

    Returns
    -------
    plt.Figure
        Matplotlib figure.
    """
    maturities = sorted(df["maturity_years"].unique())
    n = len(maturities)
    ncols = min(n, 3)
    nrows = (n + ncols - 1) // ncols

    fig, axes = plt.subplots(
        nrows, ncols, figsize=(7 * ncols, 4.5 * nrows),
        facecolor=_P["bg"],
    )
    axes = np.atleast_1d(axes).ravel()

    for ax, T in zip(axes, maturities):
        sub = df[df["maturity_years"].round(4) == round(T, 4)].sort_values("strike")
        ax.plot(
            sub["strike"], sub[iv_col] * 100,
            color=_P["market"], lw=2.2, label="Market",
            marker="o", markersize=5, markeredgewidth=0.5,
            markeredgecolor=_P["bg"],
        )
        if model_col and model_col in sub.columns:
            ax.plot(
                sub["strike"], sub[model_col] * 100,
                color=_P["model"], lw=2.2, linestyle="--",
                label="Heston", marker="s", markersize=5,
                markeredgewidth=0.5, markeredgecolor=_P["bg"],
            )
        _style_2d_ax(ax)
        ax.set_title(f"T = {T:.2f} yr  ({int(round(T*252))}d)", fontsize=11)
        ax.set_xlabel("Strike (K)")
        ax.set_ylabel("Implied Volatility (%)")
        legend = ax.legend(
            facecolor=_P["panel"], edgecolor=_P["grid"],
            labelcolor=_P["text"], framealpha=0.8,
        )

    for ax in axes[n:]:
        ax.set_visible(False)

    fig.suptitle("Implied Volatility Skew — Market vs. Heston Model",
                 color=_P["text"], fontsize=15, y=1.01)
    fig.tight_layout()
    return fig
