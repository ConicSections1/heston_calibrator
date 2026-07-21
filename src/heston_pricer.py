"""
heston_pricer.py
================
Semi-analytical European option pricer under the Heston (1993) stochastic
volatility model.

Model Dynamics (risk-neutral measure)
--------------------------------------
::

    dS = (r − q) S dt + √v · S dW₁
    dv = κ(θ − v) dt + σ √v dW₂
    Corr(dW₁, dW₂) = ρ dt

Parameter Intuition
-------------------
v₀  — *Spot variance*.  √v₀ ≈ current ATM implied vol.
κ   — *Speed of mean reversion*.  High κ means vol snaps back to θ quickly;
      useful for fitting short-dated options without distorting the long end.
θ   — *Long-run (risk-neutral) variance*.  √θ is the implied-vol level the
      surface converges to as T → ∞.
σ   — *Volatility of variance* (vol-of-vol).  Drives the *curvature* of the
      smile; higher σ ⟹ fatter tails ⟹ more convex wings.
ρ   — *Spot-vol correlation*.  Negative ρ (typical for equities, ρ ∈ [−0.9, −0.3])
      tilts the smile into a *skew*: puts trade at higher IV than calls because
      a market sell-off is accompanied by a vol spike.

Pricing Method
--------------
Uses the Gil-Pelaez characteristic-function inversion formula:

    C = S·e^{−qT}·P₁ − K·e^{−rT}·P₂

where P₁ (delta) and P₂ (risk-neutral exercise probability) are recovered from
the Heston characteristic function via Gauss-Legendre quadrature on [0, Φ_max].

The Albrecher et al. (2007) rotation trick is applied to eliminate branch-cut
discontinuities in the complex logarithm that appear in the original Heston
(1993) formula for large T or extreme parameters.

References
----------
* Heston, S. (1993). *A closed-form solution for options with stochastic
  volatility with applications to bond and currency options.*
  Review of Financial Studies, 6(2), 327-343.
* Albrecher, H., Mayer, P., Schachermayer, W., & Teichmann, J. (2007).
  *The lucky strike of the Laplace transform.* Applied Mathematical Finance.
* Lord, R., & Kahl, C. (2010). *Complex logarithms in Heston-like models.*
  Mathematical Finance, 20(4), 671-694.
"""

from __future__ import annotations

import warnings
from typing import Literal

import numpy as np
from numpy.polynomial.legendre import leggauss

from .utils import bs_implied_vol


# ─────────────────────────────────────────────────────────────────────────────
# Pre-computed Gauss-Legendre nodes and weights
# ─────────────────────────────────────────────────────────────────────────────

#: Number of quadrature nodes.  128 balances accuracy and speed well;
#: increase to 256 for very long-dated options (T > 5 years).
_N_GL: int = 128

#: Upper truncation limit for the characteristic-function integral.
#: The integrand decays rapidly; 500 is sufficient for all practical maturities.
_PHI_MAX: float = 500.0

_GL_NODES, _GL_WEIGHTS = leggauss(_N_GL)


# ─────────────────────────────────────────────────────────────────────────────
# HestonPricer
# ─────────────────────────────────────────────────────────────────────────────

class HestonPricer:
    """
    Semi-analytical European option pricer under the Heston (1993) model.

    Pricing is performed via the Gil-Pelaez characteristic-function inversion
    with Gauss-Legendre quadrature on a pre-allocated node array for speed,
    and the Albrecher rotation for numerical stability.

    Parameters
    ----------
    r : float
        Continuously compounded risk-free interest rate (annualised).
        Example: ``r = 0.052`` for a 5.2% rate.
    q : float
        Continuously compounded dividend / convenience yield (annualised).
        Example: ``q = 0.014`` for a 1.4% SPX dividend yield.

    Examples
    --------
    >>> pricer = HestonPricer(r=0.052, q=0.014)
    >>> call_price = pricer.price(
    ...     S=4500, K=4500, T=0.25,
    ...     v0=0.04, kappa=2.0, theta=0.04, sigma=0.30, rho=-0.70
    ... )
    >>> atm_iv = pricer.implied_vol(call_price, S=4500, K=4500, T=0.25)
    """

    def __init__(self, r: float, q: float) -> None:
        self.r = r
        self.q = q

    # ─────────────────────────────────────────────────────────────────────────
    # Private: Characteristic Function (vectorised over φ)
    # ─────────────────────────────────────────────────────────────────────────

    @staticmethod
    def _cf_j(
        phi: np.ndarray,
        T: float,
        v0: float,
        kappa: float,
        theta: float,
        sigma: float,
        rho: float,
        j: int,
    ) -> np.ndarray:
        """
        Evaluate the Heston characteristic function for probability P_j.

        The Albrecher rotation is applied:  ``g = (ξ − d) / (ξ + d)``  where
        ``d`` is the principal complex square root (Re(d) ≥ 0).  This choice
        guarantees ``|g| ≤ 1`` for all parameters and eliminates the branch-cut
        discontinuities that appear in the original Heston (1993) formula.

        The probabilities are recovered via Gil-Pelaez inversion:

            P_j = ½ + (1/π) ∫₀^∞ Im[f_j(φ) e^{iφx}] / φ  dφ

        Parameters
        ----------
        phi : np.ndarray
            1-D array of integration variable values φ > 0.
        T : float
            Time to expiry in years.
        v0 : float
            Spot variance.
        kappa : float
            Mean-reversion speed.
        theta : float
            Long-run variance.
        sigma : float
            Vol-of-vol.
        rho : float
            Spot-vol correlation.
        j : int
            ``1`` → stock-measure probability P₁ (used for Δ).
            ``2`` → risk-neutral probability P₂.

        Returns
        -------
        np.ndarray
            Complex array of CF values, shape matching *phi*.
        """
        i_unit = 1j
        phi = np.asarray(phi, dtype=complex)

        # j=1 : stock measure (b₁ = κ − ρσ, u₁ = ½)
        # j=2 : risk-neutral (b₂ = κ,       u₂ = −½)
        if j == 1:
            u_j = 0.5
            b_j = kappa - rho * sigma
        else:
            u_j = -0.5
            b_j = kappa

        # ξ = bⱼ − ρσiφ
        xi = b_j - rho * sigma * i_unit * phi

        # Discriminant  d  — principal square root guarantees Re(d) ≥ 0
        # Derived from the Riccati ODE for D_j; the correct form is:
        #   d_j = sqrt( ξ²  +  σ²(φ² − 2·u_j·iφ) )
        # The sign of the inner σ² term is CRITICAL: −σ²(2u_j·iφ − φ²) not +.
        # With Re(d) ≥ 0 and g = (ξ−d)/(ξ+d), we get |g|≤1 and e^{−dT}→0.
        d = np.sqrt(xi ** 2 + sigma ** 2 * (phi ** 2 - 2.0 * u_j * i_unit * phi))


        # Albrecher-rotated auxiliary ratio  g = (ξ−d)/(ξ+d)
        # |g| ≤ 1 ⟹ (1 − g·e^{−dT}) never passes through zero ⟹ no branch cuts
        g = (xi - d) / (xi + d)

        exp_neg_dT = np.exp(-d * T)

        # ── Characteristic function exponent components ───────────────────────
        # A encodes the drift and mean-reversion contribution to the log-price CF.
        # B encodes the spot-variance loading.
        A = (kappa * theta / sigma ** 2) * (
            (xi - d) * T - 2.0 * np.log((1.0 - g * exp_neg_dT) / (1.0 - g))
        )
        B = ((xi - d) / sigma ** 2) * (1.0 - exp_neg_dT) / (1.0 - g * exp_neg_dT)

        return np.exp(A + B * v0)

    # ─────────────────────────────────────────────────────────────────────────
    # Private: Integration
    # ─────────────────────────────────────────────────────────────────────────

    def _compute_prob(
        self,
        x: float,
        T: float,
        v0: float,
        kappa: float,
        theta: float,
        sigma: float,
        rho: float,
        j: int,
    ) -> float:
        """
        Compute the j-th Heston probability via Gauss-Legendre quadrature.

        Evaluates:

            P_j = ½ + (1/π) ∫₀^{Φ_max} Im[f_j(φ) · e^{iφx}] / φ  dφ

        using a pre-allocated Gauss-Legendre rule mapped to [0, Φ_max].

        Parameters
        ----------
        x : float
            Log-forward-moneyness: ``ln(F₀ / K)`` where F₀ = S·e^{(r−q)T}.
        T, v0, kappa, theta, sigma, rho : float
            Heston model parameters.
        j : int
            1 or 2.

        Returns
        -------
        float
            Risk-adjusted probability in (0, 1).
        """
        # Transform Gauss-Legendre nodes from [−1, 1] → [0, Φ_max]
        phi = 0.5 * _PHI_MAX * (_GL_NODES + 1.0)
        w   = 0.5 * _PHI_MAX * _GL_WEIGHTS

        cf        = self._cf_j(phi, T, v0, kappa, theta, sigma, rho, j)
        integrand = np.imag(cf * np.exp(1j * phi * x)) / phi

        integral = float(np.dot(w, integrand))
        return 0.5 + integral / np.pi

    # ─────────────────────────────────────────────────────────────────────────
    # Public: Option Pricing
    # ─────────────────────────────────────────────────────────────────────────

    def price(
        self,
        S: float,
        K: float,
        T: float,
        v0: float,
        kappa: float,
        theta: float,
        sigma: float,
        rho: float,
        option_type: str = "call",
    ) -> float:
        """
        Price a European option using the Heston semi-analytical formula.

        The call price is obtained from the risk-adjusted probability representation:

            C = S·e^{−qT}·P₁ − K·e^{−rT}·P₂

        P₁ is the option's *delta* (probability of exercise under the stock
        numeraire) and P₂ is the *risk-neutral* probability of exercise.
        Puts are priced via put-call parity.

        Parameters
        ----------
        S : float
            Current spot price of the underlying.
        K : float
            Strike price.
        T : float
            Time to expiry in years.
        v0 : float
            Spot variance.  Note: ``√v₀ ≈ ATM implied vol``, so for a 20%
            vol environment set ``v0 ≈ 0.04``.
        kappa : float
            Mean-reversion speed of the variance process.  Higher values
            cause variance to revert to ``θ`` faster.  Typical range: 0.5–5.
        theta : float
            Long-run (risk-neutral) variance.  The vol surface flattens to
            ``√θ`` for long maturities.
        sigma : float
            Volatility of variance (vol-of-vol).  Controls the curvature
            (convexity / "smile") of the skew across strikes.  Typical: 0.2–0.8.
        rho : float
            Correlation between spot and variance Brownian motions.
            Negative rho creates the left-skew characteristic of equity options.
            Typical range for SPX: −0.85 to −0.40.
        option_type : str, optional
            ``'call'`` or ``'put'``.  Default ``'call'``.

        Returns
        -------
        float
            Heston model option price (non-negative).

        Raises
        ------
        ValueError
            If ``option_type`` is not ``'call'`` or ``'put'``.
        """
        if option_type not in ("call", "put"):
            raise ValueError(
                f"option_type must be 'call' or 'put', got {option_type!r}"
            )
        if T <= 0.0:
            if option_type == "call":
                return max(0.0, S - K)
            return max(0.0, K - S)

        # Forward price and log-forward-moneyness
        F = S * np.exp((self.r - self.q) * T)
        x = np.log(F / K)  # positive → in-the-money call / OTM put

        P1 = self._compute_prob(x, T, v0, kappa, theta, sigma, rho, j=1)
        P2 = self._compute_prob(x, T, v0, kappa, theta, sigma, rho, j=2)

        call = S * np.exp(-self.q * T) * P1 - K * np.exp(-self.r * T) * P2
        call = max(call, 0.0)  # enforce non-negativity against quadrature noise

        if option_type == "call":
            return call
        # Put-call parity:  P = C − S·e^{−qT} + K·e^{−rT}
        put = call - S * np.exp(-self.q * T) + K * np.exp(-self.r * T)
        return max(put, 0.0)

    # ─────────────────────────────────────────────────────────────────────────
    # Public: Implied Volatility Extraction
    # ─────────────────────────────────────────────────────────────────────────

    def implied_vol(
        self,
        price: float,
        S: float,
        K: float,
        T: float,
        option_type: str = "call",
    ) -> float:
        """
        Convert a Heston model price to Black-Scholes implied volatility.

        This is the *market-convention* IV: the constant σ_BS such that the
        Black-Scholes formula reproduces the Heston price exactly.  Computed
        via bracketed bisection (guaranteed convergence).

        Parameters
        ----------
        price : float
            Heston option price (output of ``self.price()``).
        S : float
            Spot price.
        K : float
            Strike price.
        T : float
            Time to expiry in years.
        option_type : str, optional
            ``'call'`` or ``'put'``.

        Returns
        -------
        float
            Black-Scholes implied volatility, or ``np.nan`` on failure.
        """
        return bs_implied_vol(price, S, K, T, self.r, self.q, option_type)

    # ─────────────────────────────────────────────────────────────────────────
    # Public: Feller Condition
    # ─────────────────────────────────────────────────────────────────────────

    @staticmethod
    def feller_condition(kappa: float, theta: float, sigma: float) -> bool:
        """
        Check whether the Feller condition is satisfied: 2κθ > σ².

        The Feller condition guarantees that the variance process ``v(t)``
        is strictly positive for all ``t``.  When violated, ``v(t)`` can
        touch zero, making the model degenerate and the numerical integration
        less reliable.  In practice, the condition is soft-enforced via a
        penalty in the calibration loss function.

        Parameters
        ----------
        kappa : float
            Mean-reversion speed.
        theta : float
            Long-run variance.
        sigma : float
            Vol-of-vol.

        Returns
        -------
        bool
            ``True`` if ``2κθ > σ²``.
        """
        return 2.0 * kappa * theta > sigma ** 2

    @staticmethod
    def feller_slack(kappa: float, theta: float, sigma: float) -> float:
        """
        Compute the signed Feller slack: ``2κθ − σ²``.

        A positive value confirms the Feller condition is satisfied and
        quantifies the margin of safety.  A negative value indicates
        violation and its magnitude is used as the soft penalty.

        Parameters
        ----------
        kappa : float
        theta : float
        sigma : float

        Returns
        -------
        float
            ``2κθ − σ²``.  Positive ⟹ Feller satisfied.
        """
        return 2.0 * kappa * theta - sigma ** 2
