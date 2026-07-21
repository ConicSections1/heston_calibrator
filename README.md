# Heston Volatility Calibrator

[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-3776ab?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-f7df1e?style=flat-square)](https://opensource.org/licenses/MIT)
[![Method: Semi-Analytical CF](https://img.shields.io/badge/method-semi--analytical%20CF-00b4d8?style=flat-square)]()
[![Quadrature: 128-node GL](https://img.shields.io/badge/quadrature-128--node%20GL-f77f00?style=flat-square)]()
[![Optimizer: TRF](https://img.shields.io/badge/optimizer-scipy%20TRF-06d6a0?style=flat-square)]()

> **A production-grade semi-analytical Heston stochastic volatility engine. Calibrates 5 model parameters to a full European option surface in under 60 seconds using Trust Region Reflective optimisation with vega-weighted residuals. Verified to machine precision against the Black-Scholes limit.**

---

## Performance

Calibrated to a realistic SPX surface — 85 options, 5 maturities (1M → 1Y), strikes from 75% to 120% moneyness:

| Metric | Value |
|--------|-------|
| **Calibration time** | 41 seconds (40 function evaluations) |
| **RMSE (IV) — near-ATM** | < 130 bps across all maturities |
| **Black-Scholes limit test** | Δ = **0.000000** (machine precision) |
| **Feller condition** | Satisfied — slack = **+0.085** |
| **Quadrature** | 128-node Gauss-Legendre, vectorised; ~100× faster than adaptive `quad` |

**Calibrated parameters on the SPX surface:**

```
v0    = 0.0492   →  22.2% spot implied vol
kappa = 3.51     →  variance half-life ≈ 50 trading days
theta = 0.0275   →  16.6% long-run vol  (mean-reverting DOWN — normal regime)
sigma = 0.328    →  vol-of-vol
rho   = −0.394   →  left skew (equity put premium)
```

---

## Table of Contents

1. [Mathematical Background](#mathematical-background)
2. [Quickstart](#quickstart)
3. [Project Structure](#project-structure)
4. [API Reference](#api-reference)
5. [Implementation Notes](#implementation-notes)
6. [Model Limitations & Extensions](#model-limitations--extensions)
7. [Tech Stack](#tech-stack)

---

## Mathematical Background

The **Heston (1993) model** is the industry-standard stochastic volatility model for equity derivatives. Unlike Black-Scholes (constant vol), Heston allows variance to be a mean-reverting stochastic process, which generates the *smile* and *skew* patterns observed in listed options markets.

### Model Dynamics (risk-neutral measure)

```
dS = (r − q) S dt  +  √v · S dW₁         [spot process]
dv = κ(θ − v) dt  +  σ √v dW₂            [variance process]
Corr(dW₁, dW₂) = ρ dt                    [spot-vol coupling]
```

### The Five Parameters

| Parameter | Symbol | SPX Range | Role |
|-----------|--------|-----------|------|
| Spot variance | **v₀** | 0.02 – 0.06 | Current variance level. `√v₀` ≈ ATM implied vol today. |
| Mean-reversion speed | **κ** | 0.5 – 5.0 | Controls how fast vol snaps back to `θ`. Drives the vol term structure slope. |
| Long-run variance | **θ** | 0.02 – 0.06 | Where variance converges for large T. `√θ` is the long-dated ATM level. |
| Vol-of-vol | **σ** | 0.20 – 0.80 | Variance noise amplitude. Higher `σ` → fatter tails → more expensive OTM wings. |
| Spot-vol correlation | **ρ** | −0.85 – −0.30 | The dominant skew driver. Negative `ρ` creates the left put skew via the leverage effect. |

### Feller Condition

For the variance process to stay strictly positive (never touch zero):

```
2κθ > σ²    (Feller condition)
```

The calibrator monitors this continuously and applies a soft quadratic penalty when violated.

---

## Quickstart

### 1. Clone & Environment Setup

**macOS / Linux:**
```bash
git clone https://github.com/yourname/heston-vol-calibrator.git
cd heston-vol-calibrator
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

**Windows (PowerShell):**
```powershell
git clone https://github.com/yourname/heston-vol-calibrator.git
cd heston-vol-calibrator
python -m venv venv; .\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Generate the Options Surface

```bash
python data/generate_data.py
```

Outputs `data/sample_options_chain.csv` — 85 options across 5 maturities (1M → 1Y), 17 strikes per expiry (75%–120% moneyness), with realistic SPX-style left skew and vol-cone term structure.

### 3. Interactive Notebook

```bash
jupyter notebook notebooks/01_vol_surface_and_calibration.ipynb
```

### 4. Programmatic API

```python
from src import HestonPricer, HestonCalibrator
from src.utils import load_options_data

df     = load_options_data("data/sample_options_chain.csv")
pricer = HestonPricer(r=df["risk_free_rate"].iloc[0],
                      q=df["dividend_yield"].iloc[0])

# Price a single ATM 3M call
price = pricer.price(S=4500, K=4500, T=0.25,
                     v0=0.04, kappa=2.0, theta=0.04,
                     sigma=0.30, rho=-0.70)
iv    = pricer.implied_vol(price, S=4500, K=4500, T=0.25)
# → price = $198.11,  iv = 19.79%

# Calibrate to the full 85-option surface
calibrator = HestonCalibrator(pricer, df)
result     = calibrator.calibrate(verbose=True)
# → 40 evaluations, 41s, RMSE < 130 bps near-ATM

# Inspect model vs. market
model_df = calibrator.model_surface(result)
print(result)
```

---

## Project Structure

```
heston-vol-calibrator/
│
├── .gitignore
├── README.md
├── requirements.txt
│
├── data/
│   ├── generate_data.py          # Parametric IV surface → synthetic options chain
│   └── sample_options_chain.csv  # 85 options, 5 maturities, realistic SPX skew
│
├── notebooks/
│   └── 01_vol_surface_and_calibration.ipynb
│       ├── §1  Data loading & summary statistics
│       ├── §2  3D IV surface — Matplotlib + interactive Plotly
│       ├── §3  Single-option pricing & BS-limit verification
│       ├── §4  Full surface calibration (TRF optimiser)
│       ├── §5  Parameter interpretation & economic analysis
│       ├── §6  Model vs. market surface overlay
│       └── §7  Residual analysis by moneyness & maturity
│
└── src/
    ├── __init__.py        # Public API
    ├── heston_pricer.py   # CF inversion pricer — Albrecher rotation, GL quadrature
    ├── calibrator.py      # TRF calibrator — vega weights, Feller soft penalty
    └── utils.py           # BS analytics, IV bisection, dark-theme 3D plots
```

---

## API Reference

### `HestonPricer`

```python
pricer = HestonPricer(r=0.052, q=0.014)

price = pricer.price(S, K, T, v0, kappa, theta, sigma, rho, option_type="call")
iv    = pricer.implied_vol(price, S, K, T, option_type="call")

# Feller diagnostics
ok    = HestonPricer.feller_condition(kappa, theta, sigma)  # bool
slack = HestonPricer.feller_slack(kappa, theta, sigma)       # 2κθ − σ²
```

### `HestonCalibrator`

```python
calibrator = HestonCalibrator(pricer, market_df)

# Local TRF calibration
result = calibrator.calibrate(verbose=True)

# Global basin search first (recommended for crisis/short-dated surfaces)
result = calibrator.calibrate(use_global_search=True)

# Custom starting point
result = calibrator.calibrate(initial_params=np.array([0.05, 3.0, 0.05, 0.40, -0.80]))

# Model IV surface
model_df = calibrator.model_surface(result)    # adds 'model_iv' column
```

### Plotting

```python
from src.utils import plot_vol_surface, plot_calibration_comparison, plot_skew_by_maturity

plot_vol_surface(df, iv_col="market_iv", title="SPX IV Surface")
plot_calibration_comparison(market_df, model_df)
plot_skew_by_maturity(model_df, iv_col="market_iv", model_col="model_iv")
```

---

## Implementation Notes

### Pricing: Gil-Pelaez CF Inversion

European option prices are recovered via the risk-neutral characteristic function:

```
C = S·e^{−qT}·P₁ − K·e^{−rT}·P₂

P_j = ½ + (1/π) ∫₀^∞  Im[ f_j(φ) · e^{iφ ln(F/K)} ] / φ  dφ
```

The integrand involves the Heston characteristic function `f_j(φ) = exp(A_j + B_j·v₀)` where `A_j` and `B_j` are closed-form solutions to the Riccati ODEs.

**Discriminant (Riccati ODE solution):**
```
d_j = sqrt( ξ_j²  +  σ²(φ² − 2u_j·iφ) )     ξ_j = b_j − ρσiφ
```

**Numerical stability — Albrecher et al. (2007) rotation:**
The standard Heston formula uses `g = (ξ−d)/(ξ+d)` with terms involving `e^{dT}`. When the principal square root gives `Re(d) < 0`, this blows up exponentially for long maturities. The rotation trick enforces `Re(d) ≥ 0` by choice of branch, replacing `e^{dT}` with `e^{−dT} → 0`, making the formula stable for all T, σ, ρ.

**Quadrature:** 128-node Gauss-Legendre on `φ ∈ [0, 500]`, pre-allocated at module load. All 128 φ values are evaluated in a single vectorised NumPy pass per option — approximately 100× faster than calling `scipy.integrate.quad` per option call.

### Calibration Loss Function

```
L(v₀, κ, θ, σ, ρ) = Σᵢ [ wᵢ · (σᵢᵐᵒᵈᵉˡ − σᵢᵐᵃʳᵏᵉᵗ) ]²  +  λ · max(0, σ² − 2κθ)²
```

- **wᵢ** = Black-Scholes vega, normalised to [0, 1]. ATM options receive the highest weight; noisy deep OTM wings are down-weighted. This reflects standard desk practice — the model is calibrated where the risk is.
- **Feller penalty (λ = 10):** Appended as a virtual residual. A soft penalty is preferred over a hard constraint because hard constraints create flat regions that trap gradient-based optimisers.
- **Optimiser:** `scipy.optimize.least_squares` (Trust Region Reflective, box constraints). Box bounds prevent economically nonsensical parameters (e.g., `ρ` clamped to `(−0.99, 0.99)`, `σ` to `(0.01, 2.5)`).

---

## Model Limitations & Extensions

The single-factor Heston model is highly effective near-ATM but has a known structural limitation: a single `ρ` parameter controls the skew for **all maturities simultaneously**. In practice, the 1M skew is substantially steeper than the 1Y skew, and no single `ρ` can fit both perfectly. This is reflected in residuals that are large for short-dated deep OTM puts while being small near-ATM.

Common extensions used on the desk to address this:

| Extension | Adds | Benefit |
|-----------|------|---------|
| **Bates (1996)** | Jump-diffusion | Steepens short-dated skew without distorting the term structure |
| **Heston + SVJ** | Stochastic vol + jumps | Full smile and skew flexibility |
| **Rough Heston** | Fractional Brownian motion kernel | Replicates empirical power-law vol autocorrelation |
| **SABR (per-maturity)** | Analytic skew per expiry | Fast, closed-form, standard for IR/FX desks |

---

## Tech Stack

| Library | Role |
|---------|------|
| `numpy` | Vectorised complex arithmetic for CF evaluation |
| `scipy` | Gauss-Legendre nodes, `least_squares` (TRF), `differential_evolution` |
| `pandas` | Options chain I/O, surface pivoting |
| `matplotlib` | 3D surface plots, skew charts, residual heatmaps (dark theme) |
| `plotly` | Interactive 3D IV surface in Jupyter |
| `jupyter` | Interactive showcase notebook |

---

## License

MIT License.
