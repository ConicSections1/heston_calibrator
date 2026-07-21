"""
calibrator.py
=============
Heston model calibration engine — fits parameters to a market implied
volatility surface via constrained weighted least-squares optimisation.

Calibration Strategy
--------------------
The five Heston parameters ``(v₀, κ, θ, σ, ρ)`` are estimated by minimising
a *weighted IV residual* loss function:

    min_{v₀,κ,θ,σ,ρ}  Σᵢ wᵢ² (σᵢ_model − σᵢ_market)²  +  λ·max(0, σ²−2κθ)²

**Why IV space?**  Working in implied-volatility space rather than price space
normalises residuals across strikes: a 1 vol-point mismatch at an OTM put and
at an ATM call are treated comparably, which is the correct convention on a
derivatives structuring desk.

**Vega weighting.**  Each residual is multiplied by the approximate Black-Scholes
vega of that option (normalised to [0, 1]).  This down-weights the noisy deep
OTM wings and concentrates the fit where the model is actually used for hedging
(near-ATM options carry most of the portfolio risk).

**Feller soft penalty.**  A hard constraint on ``2κθ > σ²`` can create flat
regions in the loss function that trap gradient-based optimisers.  Instead,
we append a soft quadratic penalty residual whose weight *FELLER_PENALTY_WEIGHT*
is large enough to discourage violation without creating a hard barrier.

**Optimiser.**  Primary: ``scipy.optimize.least_squares`` with the Trust Region
Reflective (TRF) method — well-suited for box-constrained least-squares problems.
Optional: ``scipy.optimize.differential_evolution`` for a global pre-search when
the surface is highly non-convex (e.g., short-dated crisis surfaces).
"""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution, least_squares

from .heston_pricer import HestonPricer
from .utils import bs_vega


# ─────────────────────────────────────────────────────────────────────────────
# Module-level constants
# ─────────────────────────────────────────────────────────────────────────────

#: Ordered parameter names — must match the layout of all parameter vectors.
PARAM_NAMES: Tuple[str, ...] = ("v0", "kappa", "theta", "sigma", "rho")

#: Economically motivated box constraints on the Heston parameters.
PARAM_BOUNDS: dict[str, Tuple[float, float]] = {
    "v0":    (1.0e-4, 0.90),   # variance ∈ (0.01%, 90%) → vol ∈ (1%, 95%)
    "kappa": (0.01,  15.0),    # mean-reversion speed
    "theta": (1.0e-4, 0.90),   # long-run variance
    "sigma": (0.01,   2.50),   # vol-of-vol
    "rho":   (-0.99,  0.99),   # spot-vol correlation (exclude ±1 for regularity)
}

#: Default initial guess: roughly matches a 20% vol, moderate mean-reversion,
#: negative correlation equity environment (think: SPX in a normal regime).
DEFAULT_INITIAL_PARAMS: np.ndarray = np.array([0.04, 2.0, 0.04, 0.30, -0.70])

#: Weight of the Feller-violation soft penalty term (in IV units).
#: Setting this to ~10 means a Feller violation of 0.01 adds a residual
#: equivalent to a 0.10 vol-point mismatch on every option.
FELLER_PENALTY_WEIGHT: float = 10.0


# ─────────────────────────────────────────────────────────────────────────────
# Result Container
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class CalibrationResult:
    """
    Immutable container for Heston calibration output and diagnostics.

    Attributes
    ----------
    params : dict[str, float]
        Calibrated Heston parameters: ``{v0, kappa, theta, sigma, rho}``.
    rmse_iv : float
        Root-mean-square IV error in vol points (0.01 = 1 vol point = 100 bps).
    rmse_iv_bps : float
        RMSE expressed in basis points (1 bps = 0.01%).
    feller_satisfied : bool
        ``True`` if the calibrated parameters satisfy ``2κθ > σ²``.
    feller_slack : float
        Signed slack ``2κθ − σ²``.  Positive ⟹ Feller condition holds.
    n_func_evals : int
        Number of loss-function evaluations during optimisation.
    elapsed_seconds : float
        Wall-clock time for the calibration.
    success : bool
        Whether the optimiser declared convergence.
    message : str
        Optimiser termination message.
    residuals : np.ndarray
        Per-option raw IV residuals (model − market), in vol points.
        Shape ``(n_options,)``.
    """

    params: dict[str, float]
    rmse_iv: float
    rmse_iv_bps: float
    feller_satisfied: bool
    feller_slack: float
    n_func_evals: int
    elapsed_seconds: float
    success: bool
    message: str
    residuals: np.ndarray = field(repr=False)

    def __str__(self) -> str:
        p = self.params
        fstr = "[OK] satisfied" if self.feller_satisfied else "[!!] VIOLATED"
        separator = "-" * 58
        lines = [
            separator,
            "  Heston Model -- Calibration Results",
            separator,
            f"  v0    (spot variance)       = {p['v0']:.6f}"
            f"   ~  {np.sqrt(p['v0']) * 100:.2f}% ATM vol",
            f"  kappa (mean-rev. speed)     = {p['kappa']:.6f}",
            f"  theta (long-run variance)   = {p['theta']:.6f}"
            f"   ~  {np.sqrt(p['theta']) * 100:.2f}% long-run vol",
            f"  sigma (vol-of-vol)          = {p['sigma']:.6f}",
            f"  rho   (spot-vol corr)       = {p['rho']:.6f}",
            separator,
            f"  RMSE (IV)       = {self.rmse_iv_bps:.1f} bps",
            f"  Feller cond.    = {fstr}  (slack = {self.feller_slack:+.4f})",
            f"  Function evals  = {self.n_func_evals}",
            f"  Elapsed         = {self.elapsed_seconds:.2f}s",
            f"  Optimizer msg   = {self.message}",
            separator,
        ]
        return "\n".join(lines)

    def to_series(self) -> pd.Series:
        """Return calibrated parameters as a tidy ``pd.Series``."""
        return pd.Series(self.params, name="heston_params")


# -----------------------------------------------------------------------------
# HestonCalibrator
# -----------------------------------------------------------------------------

class HestonCalibrator:
    """
    Calibrate the Heston model to a cross-section of European option IVs.

    The calibrator minimises weighted squared IV errors over the supplied
    options chain.  Vega-weighting concentrates the fit near the money where
    the model is used for hedging; Feller-condition soft penalties prevent
    numerically degenerate parameters.

    Parameters
    ----------
    pricer : HestonPricer
        Instantiated pricer carrying the correct ``r`` and ``q``.
    market_data : pd.DataFrame
        Options chain as returned by :func:`~src.utils.load_options_data`.
        Required columns: ``spot``, ``strike``, ``maturity_years``,
        ``market_iv``, ``option_type``.

    Examples
    --------
    >>> from src import HestonPricer, HestonCalibrator
    >>> from src.utils import load_options_data
    >>> df     = load_options_data("data/sample_options_chain.csv")
    >>> pricer = HestonPricer(r=df["risk_free_rate"].iloc[0],
    ...                        q=df["dividend_yield"].iloc[0])
    >>> calib  = HestonCalibrator(pricer, df)
    >>> result = calib.calibrate(verbose=True)
    >>> print(result)
    """

    def __init__(self, pricer: HestonPricer, market_data: pd.DataFrame) -> None:
        self.pricer      = pricer
        self.market_data = market_data.reset_index(drop=True)
        self._n          = len(market_data)

        # Pre-extract arrays for fast access inside the hot loop
        self._S    = market_data["spot"].values.astype(float)
        self._K    = market_data["strike"].values.astype(float)
        self._T    = market_data["maturity_years"].values.astype(float)
        self._mkt  = market_data["market_iv"].values.astype(float)
        self._ot   = market_data["option_type"].tolist()

        # Vega weights: higher weight for near-ATM options.
        # We compute vega at the market IV as a proxy.
        raw_vega = np.array([
            bs_vega(self._S[i], self._K[i], self._T[i],
                    pricer.r, pricer.q, max(self._mkt[i], 0.05))
            for i in range(self._n)
        ])
        self._w = raw_vega / (raw_vega.max() + 1e-12)  # normalise to [0, 1]

    # -------------------------------------------------------------------------
    # Private helpers
    # -------------------------------------------------------------------------

    @staticmethod
    def _unpack(vec: np.ndarray) -> Tuple[float, float, float, float, float]:
        """Unpack parameter vector into named scalars."""
        return float(vec[0]), float(vec[1]), float(vec[2]), float(vec[3]), float(vec[4])

    def _residuals(self, param_vec: np.ndarray) -> np.ndarray:
        """
        Compute weighted IV residuals for ``scipy.optimize.least_squares``.

        Returns a vector of length N+1:
        - Elements 0…N-1: ``w_i × (model_IV_i − market_IV_i)``
        - Element N: Feller soft-penalty term

        The sum of squares of this vector is the objective that the TRF
        algorithm minimises.

        Parameters
        ----------
        param_vec : np.ndarray
            Flattened parameter vector ``[v0, kappa, theta, sigma, rho]``.

        Returns
        -------
        np.ndarray
            Residual vector of shape ``(N+1,)``.
        """
        v0, kappa, theta, sigma, rho = self._unpack(param_vec)
        res = np.empty(self._n)

        for idx in range(self._n):
            try:
                mp = self.pricer.price(
                    S=self._S[idx], K=self._K[idx], T=self._T[idx],
                    v0=v0, kappa=kappa, theta=theta, sigma=sigma, rho=rho,
                    option_type=self._ot[idx],
                )
                miv = self.pricer.implied_vol(
                    price=mp,
                    S=self._S[idx], K=self._K[idx], T=self._T[idx],
                    option_type=self._ot[idx],
                )
                if not np.isfinite(miv):
                    res[idx] = self._w[idx] * 0.50   # large penalty for NaN IV
                else:
                    res[idx] = self._w[idx] * (miv - self._mkt[idx])
            except Exception:
                res[idx] = self._w[idx] * 0.50       # numerical failure penalty

        # ---------------------------------------------------------------------
        # Feller soft penalty
        # ---------------------------------------------------------------------
        # Appended as an extra "virtual" residual so that least_squares sees it
        # as part of the sum-of-squares objective.
        violation = max(0.0, sigma ** 2 - 2.0 * kappa * theta)
        feller_res = FELLER_PENALTY_WEIGHT * violation

        return np.append(res, feller_res)

    # -------------------------------------------------------------------------
    # Public: Calibration
    # -------------------------------------------------------------------------

    def calibrate(
        self,
        initial_params: Optional[np.ndarray] = None,
        use_global_search: bool = False,
        verbose: bool = True,
    ) -> CalibrationResult:
        """
        Calibrate Heston parameters to the loaded market IV surface.

        Runs ``scipy.optimize.least_squares`` (Trust Region Reflective) within
        the parameter box defined by ``PARAM_BOUNDS``.  Optionally, a global
        ``differential_evolution`` pre-search can be used to find a better
        starting basin for non-convex surfaces.

        Parameters
        ----------
        initial_params : np.ndarray, optional
            Starting parameter vector ``[v0, κ, θ, σ, ρ]``.
            Defaults to ``DEFAULT_INITIAL_PARAMS = [0.04, 2.0, 0.04, 0.30, -0.70]``.
        use_global_search : bool, optional
            When ``True``, run ``differential_evolution`` first to find a global
            minimum basin, then refine with TRF.  Recommended for short-dated
            or crisis surfaces with multiple local minima.  Default ``False``.
        verbose : bool, optional
            Print convergence summary.  Default ``True``.

        Returns
        -------
        CalibrationResult
            Calibrated parameters and full diagnostic statistics.
        """
        x0 = DEFAULT_INITIAL_PARAMS.copy() if initial_params is None \
             else np.asarray(initial_params, dtype=float)

        lb = np.array([PARAM_BOUNDS[p][0] for p in PARAM_NAMES])
        ub = np.array([PARAM_BOUNDS[p][1] for p in PARAM_NAMES])

        if verbose:
            print(f"\n" + "-"*58)
            print(f"  Starting Heston calibration on {self._n} options ...")
            print(f"  Initial params: v0={x0[0]:.4f}, kappa={x0[1]:.4f}, "
                  f"theta={x0[2]:.4f}, sigma={x0[3]:.4f}, rho={x0[4]:.4f}")
            print("-" * 58)

        t0 = time.perf_counter()

        # ---------------------------------------------------------------------
        # 1. Optional global pre-search
        # ---------------------------------------------------------------------
        if use_global_search:
            if verbose:
                print("  -> Running global differential evolution ...")

            de_bounds = [PARAM_BOUNDS[p] for p in PARAM_NAMES]

            def _scalar_obj(p: np.ndarray) -> float:
                r = self._residuals(p)
                return float(np.dot(r, r))

            de = differential_evolution(
                _scalar_obj,
                bounds=de_bounds,
                maxiter=500,
                tol=1e-5,
                seed=42,
                workers=1,
                updating="deferred",
                polish=False,
            )
            x0 = de.x
            if verbose:
                print(f"  -> Global search complete. Best cost = {de.fun:.6f}")

        # 2. Local TRF refinement
        lsq = least_squares(
            self._residuals,
            x0=x0,
            bounds=(lb, ub),
            method="trf",
            ftol=1e-10,
            xtol=1e-10,
            gtol=1e-10,
            max_nfev=10_000,
            verbose=0,
        )

        elapsed = time.perf_counter() - t0
        v0, kappa, theta, sigma, rho = self._unpack(lsq.x)
        opt_params = dict(zip(PARAM_NAMES, lsq.x.tolist()))

        # ── 3. Compute raw (unweighted) IV residuals for reporting ─────────────
        raw_res = []
        for idx in range(self._n):
            try:
                mp  = self.pricer.price(self._S[idx], self._K[idx], self._T[idx],
                                        v0, kappa, theta, sigma, rho, self._ot[idx])
                miv = self.pricer.implied_vol(mp, self._S[idx], self._K[idx],
                                              self._T[idx], self._ot[idx])
                raw_res.append(miv - self._mkt[idx])
            except Exception:
                raw_res.append(np.nan)

        raw_res = np.array(raw_res)
        finite  = raw_res[np.isfinite(raw_res)]
        rmse    = float(np.sqrt(np.mean(finite ** 2))) if len(finite) > 0 else np.nan

        result = CalibrationResult(
            params=opt_params,
            rmse_iv=rmse,
            rmse_iv_bps=rmse * 10_000 if np.isfinite(rmse) else np.nan,
            feller_satisfied=HestonPricer.feller_condition(kappa, theta, sigma),
            feller_slack=HestonPricer.feller_slack(kappa, theta, sigma),
            n_func_evals=lsq.nfev,
            elapsed_seconds=elapsed,
            success=bool(lsq.success),
            message=lsq.message,
            residuals=raw_res,
        )

        if verbose:
            print(result)

        return result

    # ─────────────────────────────────────────────────────────────────────────
    # Public: Model Surface
    # ─────────────────────────────────────────────────────────────────────────

    def model_surface(
        self,
        params: dict[str, float] | CalibrationResult,
    ) -> pd.DataFrame:
        """
        Compute the Heston model IV surface for a given set of parameters.

        Parameters
        ----------
        params : dict[str, float] or CalibrationResult
            Heston parameters.  If a ``CalibrationResult`` is passed, its
            ``.params`` attribute is used automatically.

        Returns
        -------
        pd.DataFrame
            A copy of the market data DataFrame with a new ``model_iv`` column
            containing the Heston model implied volatilities.  Rows where the
            model IV could not be computed contain ``np.nan``.
        """
        if isinstance(params, CalibrationResult):
            params = params.params

        v0    = params["v0"]
        kappa = params["kappa"]
        theta = params["theta"]
        sigma = params["sigma"]
        rho   = params["rho"]

        model_ivs: list[float] = []
        for idx in range(self._n):
            try:
                mp  = self.pricer.price(self._S[idx], self._K[idx], self._T[idx],
                                        v0, kappa, theta, sigma, rho, self._ot[idx])
                miv = self.pricer.implied_vol(mp, self._S[idx], self._K[idx],
                                              self._T[idx], self._ot[idx])
                model_ivs.append(float(miv))
            except Exception:
                model_ivs.append(float("nan"))

        df = self.market_data.copy()
        df["model_iv"] = model_ivs
        return df
