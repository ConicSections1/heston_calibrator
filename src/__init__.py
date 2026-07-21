"""
heston-vol-calibrator
=====================
A semi-analytical Heston stochastic volatility model pricing and
calibration engine designed for front-office use.

Modules
-------
heston_pricer : ``HestonPricer`` — semi-analytical option pricer via
                characteristic function inversion (Gauss-Legendre quadrature,
                Albrecher rotation for numerical stability).
calibrator    : ``HestonCalibrator`` — fits Heston parameters to a market
                implied volatility surface via weighted least squares
                (Trust Region Reflective algorithm).
utils         : Data loading, Black-Scholes utilities, and visualisation
                helpers.

Quick Start
-----------
>>> from src import HestonPricer, HestonCalibrator
>>> from src import utils
>>>
>>> pricer = HestonPricer(r=0.052, q=0.014)
>>> price  = pricer.price(S=4500, K=4500, T=0.25,
...                       v0=0.04, kappa=2.0, theta=0.04,
...                       sigma=0.30, rho=-0.70)
"""

__version__ = "1.0.0"
__author__ = "Quantitative Finance"

from .heston_pricer import HestonPricer
from .calibrator import HestonCalibrator
from . import utils

__all__ = ["HestonPricer", "HestonCalibrator", "utils"]
