"""
Janus Bigravity Trading Model — arXiv:0712.0067 (Petit & D'Agostini, 2007)

Two bimetric universes (positive mass / negative mass) are modeled as a pair of financial
assets. When the negative-mass density rho_minus overtakes rho_plus, the Friedmann term
H+^2 = rho_plus - rho_minus goes negative — the gravitational structure collapses.
This is the crash entry signal. All computations are strictly causal (no look-ahead).
"""

import sys
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd
import yfinance as yf
from pathlib import Path
from datetime import date, datetime
from dataclasses import dataclass, asdict
from scipy.stats import linregress, norm
from scipy.integrate import cumulative_trapezoid as cumtrapz
from typing import Tuple, Dict, Optional, Union, Any, List
import warnings

from janus_export_extensions import (
    apply_cost_model,
    build_asset_diagnostics_exports,
    build_benchmark_exports,
    build_data_coverage_exports,
    build_pair_diagnostics_exports,
    build_pair_robustness_exports,
    classify_pair_role,
    run_parameter_grid,
)
warnings.filterwarnings("ignore")

# ───────────────────────────────────────────────────────────────────────────────
# GLOBAL CONSTANTS
# ───────────────────────────────────────────────────────────────────────────────
RF       = 0.02   # risk-free rate used in excess-return and Black-Scholes pricing
SMOOTH_W = 21     # Savitzky-Golay window for smoothing scale-factor derivatives
SMOOTH_P = 3      # polynomial order of the SG filter
NORM_W   = 252    # rolling annualisation window (252 trading days)
PRICE_HISTORY_START = "2015-01-02"
PRICE_HISTORY_END   = "2026-04-18"  # yfinance end is exclusive; archive ends 2026-04-17

BASE_DIR     = Path(__file__).resolve().parent
CACHE        = BASE_DIR / "_yf_cache"
LEGACY_CACHE = Path.home() / "_yf_cache"
OUTPUT_DIR   = BASE_DIR / "exports"

CACHE.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class RunConfig:
    rf: float = RF
    smooth_window: int = SMOOTH_W
    smooth_polyorder: int = SMOOTH_P
    norm_window: int = NORM_W
    stress_window: int = 63
    stress_baseline_window: int = 252
    min_confirm_window: int = 3
    max_confirm_window: int = 30
    rolling_fragility_window: int = 252
    hac_lags: int = 21
    lead_lag_horizons: Tuple[int, ...] = (-10, -5, -2, -1, 0, 1, 2, 5, 10)
    forward_horizons: Tuple[int, ...] = (5, 20, 63)
    cost_base_bps: float = 10.0
    cost_stress_bps: float = 25.0
    slippage_bps: float = 2.0
    stress_slippage_bps: float = 8.0
    borrow_annual_bps: float = 15.0
    stress_borrow_annual_bps: float = 50.0
    financing_annual_bps: float = 10.0
    stress_financing_annual_bps: float = 25.0
    benchmark_momentum_window: int = 126
    benchmark_vol_window: int = 63
    target_vol: float = 0.10
    bootstrap_iterations: int = 32
    bootstrap_block_size: int = 21
    stationary_bootstrap_p: float = 1.0 / 21.0
    random_seed: int = 42
    entry_h2_threshold: float = 0.0
    exit_acc_threshold: float = 0.0
    exit_h2_threshold: float = 0.0
    exit_mode: str = "acceleration"


DEFAULT_RUN_CONFIG = RunConfig()


def ensure_config(config: Optional[RunConfig] = None) -> RunConfig:
    return config or DEFAULT_RUN_CONFIG

# Asset pairs: (positive-universe R+, negative-universe R-)
# R+ = risky growth asset  |  R- = safe-haven refuge asset (negative-mass analogue)
PAIRS = [
    ("SPY",  "GLD"),
    ("QQQ",  "GLD"),
    ("AAPL", "GLD"),
]

# ───────────────────────────────────────────────────────────────────────────────
# CAUSAL SAVITZKY-GOLAY FILTER
# Smooths scale factors a+(t) and a-(t) and their time derivatives without
# leaking future data. For each point i only the window [i-w+1, i] is used;
# the polynomial is evaluated at x=0 (the current point).
# ───────────────────────────────────────────────────────────────────────────────
def causal_savgol_filter(y: np.ndarray, window_length: int, polyorder: int, deriv: int = 0) -> np.ndarray:
    if window_length % 2 == 0:
        window_length += 1
    half = window_length // 2
    y_padded = np.pad(y, (half, 0), mode='edge')   # left-only padding — strictly causal
    out = np.zeros_like(y)
    x = np.arange(-half, 1)                        # relative abscissas, current point at 0
    for i in range(len(y)):
        y_win = y_padded[i:i+half+1]
        coeffs = np.polyfit(x, y_win, polyorder)
        if deriv == 0:
            out[i] = np.polyval(coeffs, 0)
        elif deriv == 1:
            out[i] = np.polyval(np.polyder(coeffs, 1), 0)
        elif deriv == 2:
            out[i] = np.polyval(np.polyder(coeffs, 2), 0)
        else:
            raise ValueError("deriv must be 0,1,2")
    return out

# ───────────────────────────────────────────────────────────────────────────────
# §1  FUNDAMENTAL MASS RELATION  F = m · a
# Applied to financial markets: price acceleration driven by mass (inertia) and force (flow).
# ───────────────────────────────────────────────────────────────────────────────
def force_from_mass_acceleration(mass: float, acceleration: float) -> float:
    return mass * acceleration

def acceleration_from_force_mass(force: float, mass: float) -> float:
    return np.inf if mass == 0 else force / mass

# ───────────────────────────────────────────────────────────────────────────────
# §2  STOCK NUCLEOSYNTHESIS
# Analogy: a stock is a composite particle (quarks + gluons).
# Synthetic replication: Stock = Bond + Call - Put
# ───────────────────────────────────────────────────────────────────────────────
class ActionNucleosynthesis:
    @staticmethod
    def quark_mass(num_quarks: int = 3, mass_per_quark: float = 0.003) -> float:
        return num_quarks * mass_per_quark

    @staticmethod
    def gluon_binding_energy(num_gluons: int = 8, energy_per_gluon: float = 0.1) -> float:
        return num_gluons * energy_per_gluon

    @staticmethod
    def nucleon_mass() -> float:
        return ActionNucleosynthesis.quark_mass() + ActionNucleosynthesis.gluon_binding_energy()

    @staticmethod
    def atomic_mass(num_protons: int, num_neutrons: int) -> float:
        return (num_protons + num_neutrons) * ActionNucleosynthesis.nucleon_mass()

    @staticmethod
    def synthetic_stock_price(S: float, K: float, r: float, T: float,
                              C: Optional[float] = None, P: Optional[float] = None) -> float:
        """S = B + C - P  (exact synthetic replication via put-call parity)"""
        if C is not None and P is not None:
            return K * np.exp(-r * T) + C - P
        return np.nan

# ───────────────────────────────────────────────────────────────────────────────
# §3  PUT-CALL PARITY — THE "FINANCIAL GLUON"
# C - P = S - K·e^{-rT}   residual = arbitrage pressure (binding force analogue)
# ───────────────────────────────────────────────────────────────────────────────
def put_call_parity(C: float, P: float, S: float, K: float, r: float, T: float) -> float:
    return (C - P) - (S - K * np.exp(-r * T))

# ───────────────────────────────────────────────────────────────────────────────
# §4  SYNTHETIC REPLICATION  (exact reconstruction at maturity)
# ───────────────────────────────────────────────────────────────────────────────
def replicate_stock(bond_price: float, call_price: float, put_price: float) -> float:
    return bond_price + call_price - put_price

def payoff_replication_at_maturity(S_T: float, K: float) -> Dict[str, float]:
    call_payoff = max(S_T - K, 0)
    put_payoff  = max(K - S_T, 0)
    replicated  = K + call_payoff - put_payoff
    return {
        "S_T": S_T, "K": K,
        "Call_payoff": call_payoff, "Put_payoff": put_payoff,
        "Replicated": replicated, "Match": np.isclose(S_T, replicated)
    }

# ───────────────────────────────────────────────────────────────────────────────
# §5  MARKET KINETIC ENERGY  E_k ∝ σ²
# Volatility plays the role of velocity; kinetic energy scales as ½·m·σ².
# ───────────────────────────────────────────────────────────────────────────────
def financial_energy(volatility: float) -> float:
    return volatility ** 2

def kinetic_energy_analogy(mass: float, volatility: float) -> float:
    return 0.5 * mass * (volatility ** 2)

# ───────────────────────────────────────────────────────────────────────────────
# §6-8  FRAGILITY LAW  R_excess = α - β·σ²
# β > 0: FRAGILE (excess return penalized when volatility rises)
# β < 0: ANTI-FRAGILE (gains when volatility rises)
# ───────────────────────────────────────────────────────────────────────────────
def compute_excess_return(price_series: pd.Series, rf: Optional[float] = None,
                          config: Optional[RunConfig] = None) -> pd.Series:
    config = ensure_config(config)
    rf_value = config.rf if rf is None else rf
    log_price = np.log(price_series)
    return (log_price - log_price.shift(config.norm_window)) - rf_value


def fit_fragility_model(price_series: pd.Series,
                        config: Optional[RunConfig] = None) -> Tuple[float, float, float, pd.DataFrame]:
    config = ensure_config(config)
    excess = compute_excess_return(price_series, config=config)
    log_ret = np.log(price_series).diff()
    variance = log_ret.rolling(config.norm_window).var() * config.norm_window
    df = pd.DataFrame({"excess": excess, "variance": variance}).dropna()
    if len(df) < 100:
        return np.nan, np.nan, 0.0, df
    slope, intercept, r_value, _, _ = linregress(df["variance"], df["excess"])
    beta = -slope
    alpha = intercept
    r2 = r_value ** 2
    return beta, alpha, r2, df

def classify_asset(beta: float) -> str:
    if beta > 0: return "FRAGILE"
    if beta < 0: return "ANTI-FRAGILE"
    return "NEUTRE"

# ───────────────────────────────────────────────────────────────────────────────
# §9  FINANCIAL INERTIA  I = σ² / β
# Resistance of the asset to a change in its return regime — analogue of inertia m.
# ───────────────────────────────────────────────────────────────────────────────
def financial_inertia(volatility: float, beta: float) -> float:
    if beta == 0: return np.inf
    return (volatility ** 2) / beta

# ───────────────────────────────────────────────────────────────────────────────
# §10  GBM WITH MASS CORRECTION
# Standard GBM:       dS/S = μ dt + σ dW
# Mass-corrected GBM: dS/S = (μ - β·σ²) dt + σ dW
# The term -β·σ² dt captures the fragility drag on drift.
# ───────────────────────────────────────────────────────────────────────────────
def gbm_simulate(S0: float, mu: float, sigma: float, T: float, N: int, beta: float = 0.0) -> pd.Series:
    dt = T / N
    t  = np.linspace(0, T, N+1)
    dW = np.random.normal(0, np.sqrt(dt), N)
    drift      = (mu - beta * sigma**2 - 0.5 * sigma**2) * dt
    log_returns = drift + sigma * dW
    log_price   = np.log(S0) + np.cumsum(log_returns)
    log_price   = np.insert(log_price, 0, np.log(S0))
    return pd.Series(np.exp(log_price), index=t)

# §10  BLACK-SCHOLES — STANDARD (Merton 1973)
def black_scholes_price(S: float, K: float, T: float, r: float, sigma: float,
                        option_type: str = "call") -> float:
    if T <= 0:
        return max(S - K, 0) if option_type == "call" else max(K - S, 0)
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    if option_type == "call":
        return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    else:
        return K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)

# §10  BLACK-SCHOLES — MASS-CORRECTED
# Adjusted risk-neutral drift: r_adj = r - β·σ²
# The mass term shifts the pricing kernel downward for fragile assets.
def black_scholes_mass_price(S: float, K: float, T: float, r: float, sigma: float, beta: float,
                              option_type: str = "call") -> float:
    if T <= 0:
        return max(S - K, 0) if option_type == "call" else max(K - S, 0)
    r_adj = r - beta * sigma**2
    d1 = (np.log(S / K) + (r_adj + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    if option_type == "call":
        return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    else:
        return K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)

# Newton-Raphson implied volatility — standard BS
def implied_volatility_standard(price: float, S: float, K: float, T: float, r: float,
                                option_type: str = "call", tol: float = 1e-6, max_iter: int = 100) -> float:
    if T <= 0: return np.nan
    sigma = 0.2
    for _ in range(max_iter):
        bs_price = black_scholes_price(S, K, T, r, sigma, option_type)
        d1   = (np.log(S/K) + (r + 0.5*sigma**2)*T) / (sigma*np.sqrt(T))
        vega = S * norm.pdf(d1) * np.sqrt(T)
        if vega == 0: break
        diff = bs_price - price
        if abs(diff) < tol: return sigma
        sigma -= diff / vega
        sigma  = max(sigma, 0.01)
    return sigma

# Newton-Raphson implied volatility — mass-corrected BS
def implied_volatility_mass(price: float, S: float, K: float, T: float, r: float, beta: float,
                            option_type: str = "call", tol: float = 1e-6, max_iter: int = 100,
                            initial_sigma: float = 0.2, sigma_min: float = 0.01,
                            sigma_max: float = 3.0, vega_floor: float = 1e-8,
                            max_step: float = 0.5) -> float:
    if T <= 0 or price <= 0 or S <= 0 or K <= 0:
        return np.nan

    sigma = initial_sigma if np.isfinite(initial_sigma) else 0.2
    sigma = float(np.clip(sigma, sigma_min, sigma_max))

    for _ in range(max_iter):
        bs_price = black_scholes_mass_price(S, K, T, r, sigma, beta, option_type)
        if not np.isfinite(bs_price):
            return np.nan

        r_adj = r - beta * sigma**2
        d1    = (np.log(S/K) + (r_adj + 0.5*sigma**2)*T) / (sigma*np.sqrt(T))
        if not np.isfinite(d1):
            return np.nan

        vega  = S * norm.pdf(d1) * np.sqrt(T)
        if not np.isfinite(vega) or vega < vega_floor:
            return np.nan

        diff = bs_price - price
        if not np.isfinite(diff):
            return np.nan
        if abs(diff) < tol:
            return sigma

        step = np.clip(diff / vega, -max_step, max_step)
        sigma = float(np.clip(sigma - step, sigma_min, sigma_max))

    return np.nan

# ───────────────────────────────────────────────────────────────────────────────
# §11  COMPLETE FINANCIAL MASS MODEL — full synthesis
# ───────────────────────────────────────────────────────────────────────────────
class CompleteFinancialMassModel:
    def __init__(self, price_series: pd.Series, options_data: Optional[Dict] = None,
                 config: Optional[RunConfig] = None):
        self.price = price_series
        self.options = options_data
        self.config = ensure_config(config)
        self.beta, self.alpha, self.r2, self.reg_df = fit_fragility_model(price_series, self.config)
        self.classification = classify_asset(self.beta)

    def structure_equation(self, S: float, K: float, r: float, T: float,
                           C: float, P: float) -> Dict[str, float]:
        B = K * np.exp(-r * T)
        synthetic = B + C - P
        return {"S": S, "B": B, "C": C, "P": P, "Synthetic": synthetic, "Error": S - synthetic}

    def conservation_equation(self, C: float, P: float, S: float, K: float, r: float, T: float) -> float:
        return put_call_parity(C, P, S, K, r, T)

    def dynamic_equation(self, sigma2: float) -> float:
        return self.alpha - self.beta * sigma2


def asset_calculation_history(price_series: pd.Series, model: CompleteFinancialMassModel,
                              config: Optional[RunConfig] = None) -> pd.DataFrame:
    """Full historical calculation table for one asset."""
    config = ensure_config(config or model.config)
    hist = pd.DataFrame(index=price_series.index)
    hist["close"] = price_series
    hist["log_price"] = np.log(price_series)
    hist["simple_return"] = price_series.pct_change()
    hist["log_return"] = hist["log_price"].diff()
    hist["excess_return"] = compute_excess_return(price_series, config=config)
    hist["variance_252"] = hist["log_return"].rolling(config.norm_window).var() * config.norm_window
    hist["financial_energy"] = hist["variance_252"]

    if not np.isnan(model.alpha) and not np.isnan(model.beta):
        hist["predicted_excess"] = model.dynamic_equation(hist["variance_252"])
        hist["regression_residual"] = hist["excess_return"] - hist["predicted_excess"]
        hist["fragility_drag"] = model.beta * hist["variance_252"]
        hist["inertia_proxy"] = hist["variance_252"] / model.beta if model.beta != 0 else np.nan
    else:
        hist["predicted_excess"] = np.nan
        hist["regression_residual"] = np.nan
        hist["fragility_drag"] = np.nan
        hist["inertia_proxy"] = np.nan

    return hist

# ???????????????????????????????????????????????????????????????????????????????
# JANUS BIGRAVITY ? arXiv:0712.0067  (Petit & D'Agostini, 2007)
# Equations 43, 46, 47, 48, 49
#
# Each asset price is treated as a cosmological scale factor a(t).
# Normalized to R(t0)=1 so the two universes start at the same origin.
# ???????????????????????????????????????????????????????????????????????????????

def scale_factor(price: pd.Series, config: Optional[RunConfig] = None) -> Tuple[pd.Series, pd.Series, pd.Series]:
    """
    R(t) = price(t) / price(t0)  - dimensionless scale factor, R(t0)=1.
    Returns R, first derivative, second derivative via causal SG filter.
    """
    config = ensure_config(config)
    window = max(config.smooth_window, config.smooth_polyorder + 2)
    if window % 2 == 0:
        window += 1
    R = (price / price.iloc[0]).values
    R0 = pd.Series(causal_savgol_filter(R, window, config.smooth_polyorder, 0), index=price.index)
    R1 = pd.Series(causal_savgol_filter(R, window, config.smooth_polyorder, 1), index=price.index)
    R2 = pd.Series(causal_savgol_filter(R, window, config.smooth_polyorder, 2), index=price.index)
    return R0, R1, R2

def density(R: pd.Series) -> pd.Series:
    """
    Cosmological dust reference: rho(t) = 1 / R(t)^3.

    In the financial Janus switch this raw scale-factor density is not used
    directly, because a rising risky price would mechanically become low
    density and force H2 negative for the wrong reason. The trading density
    is built below from MASS doctrine: dynamic beta and backward-looking
    excess variance.
    """
    return 1.0 / R.clip(lower=1e-6) ** 3


def rolling_mass_beta(price: pd.Series, config: Optional[RunConfig] = None) -> pd.Series:
    """Causal rolling beta in R_excess = alpha - beta * sigma^2."""
    config = ensure_config(config)
    price = price.dropna().astype(float)
    if len(price) == 0:
        return pd.Series(dtype=float)

    log_ret = np.log(price).diff()
    excess = compute_excess_return(price, config=config)
    variance = log_ret.rolling(config.norm_window).var() * config.norm_window
    frame = pd.DataFrame({"excess": excess, "variance": variance}, index=price.index)

    cov = frame["variance"].rolling(
        config.rolling_fragility_window,
        min_periods=config.rolling_fragility_window,
    ).cov(frame["excess"])
    var = frame["variance"].rolling(
        config.rolling_fragility_window,
        min_periods=config.rolling_fragility_window,
    ).var()
    beta = -(cov / var.replace(0.0, np.nan))
    return beta.replace([np.inf, -np.inf], np.nan).reindex(price.index).ffill()


def variance_excess_stress(price: pd.Series, config: Optional[RunConfig] = None) -> Tuple[pd.Series, pd.Series, pd.Series]:
    """Backward-looking excess variance above its prior baseline."""
    config = ensure_config(config)
    price = price.dropna().astype(float)
    if len(price) == 0:
        empty = pd.Series(dtype=float)
        return empty, empty, empty

    log_ret = np.log(price).diff()
    variance = log_ret.rolling(
        config.stress_window,
        min_periods=config.stress_window,
    ).var() * config.norm_window
    baseline = variance.rolling(
        config.stress_baseline_window,
        min_periods=config.stress_baseline_window,
    ).median().shift(1)
    stress = (variance / baseline.replace(0.0, np.nan) - 1.0)
    stress = stress.replace([np.inf, -np.inf], np.nan).clip(lower=0.0).fillna(0.0)
    return stress, variance, baseline


def financial_mass_densities(price_plus: pd.Series, price_minus: pd.Series,
                             config: Optional[RunConfig] = None) -> pd.DataFrame:
    """
    Financial Janus densities from the MASS doctrine.

    R+ density is fragile-mass stability. It decreases when R+ variance is
    excessive. R- density is negative-mass pressure. It appears only when
    the risky leg is stressed and the refuge has negative dynamic beta.
    Every input is rolling/backward-looking; early missing beta means no
    crash signal is manufactured from future data.
    """
    config = ensure_config(config)
    idx = price_plus.index.intersection(price_minus.index)
    pp = price_plus.loc[idx].astype(float)
    pn = price_minus.loc[idx].astype(float)

    beta_plus = rolling_mass_beta(pp, config=config).reindex(idx).ffill()
    beta_minus = rolling_mass_beta(pn, config=config).reindex(idx).ffill()
    stress_plus, variance_plus, baseline_plus = variance_excess_stress(pp, config=config)
    stress_minus, variance_minus, baseline_minus = variance_excess_stress(pn, config=config)
    stress_plus = stress_plus.reindex(idx).fillna(0.0)
    stress_minus = stress_minus.reindex(idx).fillna(0.0)

    fragile_mass_plus = beta_plus.clip(lower=0.0).fillna(0.0)
    negative_mass_minus = (-beta_minus).clip(lower=0.0).fillna(0.0)

    rho_plus = fragile_mass_plus / (1.0 + stress_plus)
    rho_minus = negative_mass_minus * stress_plus / (1.0 + stress_minus)
    rho_plus = rho_plus.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    rho_minus = rho_minus.replace([np.inf, -np.inf], np.nan).fillna(0.0)

    return pd.DataFrame({
        "density_model": "mass_variance_pressure",
        "beta_plus_dynamic": beta_plus,
        "beta_minus_dynamic": beta_minus,
        "fragile_mass_plus": fragile_mass_plus,
        "negative_mass_minus": negative_mass_minus,
        "variance_plus": variance_plus.reindex(idx),
        "variance_minus": variance_minus.reindex(idx),
        "variance_baseline_plus": baseline_plus.reindex(idx),
        "variance_baseline_minus": baseline_minus.reindex(idx),
        "variance_stress_plus": stress_plus,
        "variance_stress_minus": stress_minus,
        "rho_plus": rho_plus,
        "rho_minus": rho_minus,
    }, index=idx)


def pressure(rho: pd.Series, w: float = 0.0) -> pd.Series:
    """p = w·rho — equation of state. w=0 for dust (cold matter), w=1/3 for radiation."""
    return w * rho

def hubble_squared(rho_plus: pd.Series, rho_minus: pd.Series) -> pd.Series:
    """
    H+^2 = rho_plus - rho_minus   (eq. 43, Petit & D'Agostini 2007)
    This is the key Janus Friedmann equation for the positive-metric universe.
    When H+^2 > 0: positive universe dominates — stable expansion, bull market.
    When H+^2 < 0: negative-mass density overtakes — gravitational collapse signal.
    """
    return rho_plus - rho_minus

def acceleration_scale(R: pd.Series, R2: pd.Series, rho_plus: pd.Series, rho_minus: pd.Series) -> pd.Series:
    """
    Raychaudhuri equation analogue: R̈/R + 0.5·(rho_plus - rho_minus)
    acc_plus > 0: the positive universe is re-accelerating — repulsive phase ending.
    Used as the crash-exit signal: when acc_plus turns positive, flee back to R+.
    """
    return R2 / R.clip(lower=1e-6) + 0.5 * (rho_plus - rho_minus)

def poisson_potential(rho_plus: pd.Series, rho_minus: pd.Series, G: float = 1.5) -> pd.Series:
    """
    Gravitational potential psi from the Poisson equation:
    ∇²ψ = G · (rho_plus - rho_minus)
    Solved by double cumulative integration of the demeaned source term.
    psi_minus = -psi_plus (anti-symmetric bimetric coupling, eq. 48-49).
    """
    src = G * (rho_plus - rho_minus).fillna(0).values
    src -= np.mean(src)
    fst  = cumtrapz(src, dx=1.0, initial=0)
    fst -= np.mean(fst)
    psi  = cumtrapz(fst, dx=1.0, initial=0)
    psi -= np.mean(psi)
    return pd.Series(psi, index=rho_plus.index)

def solve_janus_coupled(price_plus: pd.Series, price_minus: pd.Series,
                        w_plus: float = 0.0, w_minus: float = 0.0, G: float = 1.5,
                        config: Optional[RunConfig] = None) -> pd.DataFrame:
    """
    Full resolution of the coupled bimetric Friedmann system for an asset pair.
    """
    config = ensure_config(config)
    idx = price_plus.index.intersection(price_minus.index)
    R_plus, R1_plus, R2_plus = scale_factor(price_plus.loc[idx], config=config)
    R_minus, R1_minus, R2_minus = scale_factor(price_minus.loc[idx], config=config)

    mass_density = financial_mass_densities(price_plus.loc[idx], price_minus.loc[idx], config=config)
    rho_plus = mass_density["rho_plus"]
    rho_minus = mass_density["rho_minus"]
    p_plus = pressure(rho_plus, w_plus)
    p_minus = pressure(rho_minus, w_minus)

    H2_plus = hubble_squared(rho_plus, rho_minus)
    H2_minus = -H2_plus
    acc_plus = acceleration_scale(R_plus, R2_plus, rho_plus, rho_minus)
    acc_minus = acceleration_scale(R_minus, R2_minus, rho_minus, rho_plus)
    psi_plus = poisson_potential(rho_plus, rho_minus, G)
    psi_minus = -psi_plus

    result = pd.DataFrame({
        "R_plus": R_plus, "R_minus": R_minus,
        "R1_plus": R1_plus, "R1_minus": R1_minus,
        "R2_plus": R2_plus, "R2_minus": R2_minus,
        "rho_plus": rho_plus, "rho_minus": rho_minus,
        "p_plus": p_plus, "p_minus": p_minus,
        "H2_plus": H2_plus, "H2_minus": H2_minus,
        "acc_plus": acc_plus, "acc_minus": acc_minus,
        "psi_plus": psi_plus, "psi_minus": psi_minus
    }, index=idx)
    for col in mass_density.columns:
        result[col] = mass_density[col]
    return result

def calibration_window(delta_rho: pd.Series, min_win: Optional[int] = None,
                       max_win: Optional[int] = None,
                       config: Optional[RunConfig] = None) -> pd.Series:
    """
    Dynamic confirmation delay: tau is proportional to 1 / sqrt(|delta_rho|).
    Large density imbalance gives fast confirmation (small tau).
    Small imbalance gives slow confirmation (large tau, requires more evidence).
    """
    config = ensure_config(config)
    min_value = config.min_confirm_window if min_win is None else min_win
    max_value = config.max_confirm_window if max_win is None else max_win
    delta_eff = delta_rho.abs().clip(lower=1e-6)
    tau = 1.0 / np.sqrt(delta_eff)
    win = tau.clip(lower=min_value, upper=max_value).round().astype(int)
    return win


def crash_regime_jpp_accel(price_plus: pd.Series, price_minus: pd.Series,
                           config: Optional[RunConfig] = None) -> Tuple[pd.Series, pd.DataFrame]:
    """
    Janus crash regime detector.
    Entry: H2 < threshold sustained for tau consecutive days.
    Exit: acceleration turns positive, or H2 re-crosses depending on config.exit_mode.
    """
    config = ensure_config(config)
    diag = solve_janus_coupled(price_plus, price_minus, config=config)
    H2 = diag["H2_plus"]
    acc = diag["acc_plus"]
    raw_entry = H2 < config.entry_h2_threshold
    if config.exit_mode == "acceleration":
        exit_signal = acc > config.exit_acc_threshold
    elif config.exit_mode == "h2_recross":
        exit_signal = H2 > config.exit_h2_threshold
    else:
        raise ValueError(f"Unsupported exit_mode: {config.exit_mode}")

    delta_rho = (diag["rho_plus"] - diag["rho_minus"]).abs()
    win = calibration_window(delta_rho, config=config)

    regime = pd.Series(False, index=diag.index)
    in_crash = False
    cnt = 0
    for i in range(len(regime)):
        w = int(win.iloc[i])
        if not in_crash:
            if raw_entry.iloc[i]:
                cnt += 1
            else:
                cnt = 0
            if cnt >= w:
                in_crash = True
                cnt = 0
        else:
            if exit_signal.iloc[i]:
                in_crash = False
        regime.iloc[i] = in_crash

    diag["entry_raw"] = raw_entry.astype(int)
    diag["exit_raw"] = exit_signal.astype(int)
    diag["regime"] = regime.astype(int)
    diag["confirm_window"] = win
    return regime, diag

def fetch_price(sym: str) -> pd.Series:
    start_ts = pd.Timestamp(PRICE_HISTORY_START)
    end_ts = pd.Timestamp(PRICE_HISTORY_END)
    candidates = [CACHE / f"{sym}_price.parquet", LEGACY_CACHE / f"{sym}_price.parquet"]
    for f in candidates:
        if f.exists():
            s = pd.read_parquet(f)["close"]
            if s.index.tz is not None:
                s.index = s.index.tz_localize(None)
            s = s.loc[(s.index >= start_ts) & (s.index < end_ts)]
            if len(s) and s.index.min() <= start_ts:
                return s

    f = CACHE / f"{sym}_price.parquet"
    s = yf.Ticker(sym).history(start=PRICE_HISTORY_START, end=PRICE_HISTORY_END,
                               auto_adjust=True)["Close"].rename("close")
    s.index = s.index.tz_localize(None)
    s = s.loc[(s.index >= start_ts) & (s.index < end_ts)]
    s.to_frame().to_parquet(f)
    return s

def fetch_options(sym: str) -> Dict:
    tk  = yf.Ticker(sym)
    out = {}
    snapshot_ts = pd.Timestamp.now().tz_localize(None)
    for exp in (tk.options or [])[:4]:
        oc = tk.option_chain(exp)
        calls = oc.calls.copy()
        puts = oc.puts.copy()
        for frame, option_type in ((calls, "call"), (puts, "put")):
            frame["symbol"] = sym
            frame["snapshot_date"] = snapshot_ts
            frame["expiry"] = exp
            frame["option_type"] = option_type
        out[exp] = (calls, puts)
    return out


def fetch_option_spot(sym: str, fallback_spot: float, fallback_date: Any) -> Tuple[float, pd.Timestamp, str]:
    fallback_date = pd.Timestamp(fallback_date)
    if fallback_date.tz is not None:
        fallback_date = fallback_date.tz_localize(None)
    fallback_date = fallback_date.normalize()

    tk = yf.Ticker(sym)
    try:
        fast_info = getattr(tk, "fast_info", {}) or {}
        for key in ("last_price", "lastPrice", "regular_market_price", "regularMarketPrice"):
            try:
                spot = fast_info.get(key, np.nan) if hasattr(fast_info, "get") else fast_info[key]
            except Exception:
                spot = getattr(fast_info, key, np.nan)
            try:
                spot = float(spot) if spot is not None and not pd.isna(spot) else np.nan
            except (TypeError, ValueError):
                spot = np.nan
            if np.isfinite(spot) and spot > 0:
                return spot, pd.Timestamp.now().normalize(), f"fast_info.{key}"
    except Exception:
        pass

    try:
        hist = tk.history(period="5d", auto_adjust=True)
        if len(hist) and "Close" in hist:
            idx = hist.index
            if getattr(idx, "tz", None) is not None:
                hist.index = idx.tz_localize(None)
            close = hist["Close"].dropna()
            if len(close):
                return float(close.iloc[-1]), pd.Timestamp(close.index[-1]).normalize(), "history_5d_close"
    except Exception:
        pass

    return float(fallback_spot), fallback_date, "fallback_price_archive"

def analyze_options_full(chain: Dict, S: float, beta: float, rf: float = RF,
                         valuation_date: Optional[Any] = None) -> Dict:
    iv_near = np.nan
    iv_mass_near = np.nan
    gluon_rows = []
    smile_rows = []
    inertia_rows = []
    mass_rows = []
    if valuation_date is None or pd.isna(valuation_date):
        run_date = pd.Timestamp.now().normalize()
    else:
        run_date = pd.Timestamp(valuation_date)
        if run_date.tz is not None:
            run_date = run_date.tz_localize(None)
        run_date = run_date.normalize()

    def option_quote(row: pd.Series) -> Optional[Dict[str, float]]:
        bid = float(row.get("bid", np.nan))
        ask = float(row.get("ask", np.nan))
        last = float(row.get("lastPrice", np.nan))
        iv = float(row.get("impliedVolatility", np.nan))
        volume = row.get("volume", np.nan)
        open_interest = row.get("openInterest", np.nan)
        volume = np.nan if pd.isna(volume) else float(volume)
        open_interest = np.nan if pd.isna(open_interest) else float(open_interest)
        bidask_valid = np.isfinite(bid) and np.isfinite(ask) and bid >= 0 and ask > 0 and ask >= bid
        if bidask_valid:
            mid = 0.5 * (bid + ask)
            quote_source = "mid"
            rel_spread = (ask - bid) / mid if mid > 0 else np.nan
        elif np.isfinite(last) and last > 0:
            mid = last
            quote_source = "lastPrice"
            rel_spread = np.nan
        else:
            return None
        if not np.isfinite(mid) or mid <= 0:
            return None
        return {
            "bid": bid,
            "ask": ask,
            "last": last,
            "mid": mid,
            "iv": iv,
            "volume": volume,
            "openInterest": open_interest,
            "quote_source": quote_source,
            "bidask_valid": bool(bidask_valid),
            "rel_spread": rel_spread,
        }

    def row_at_strike(frame: pd.DataFrame, strike: float) -> Optional[pd.Series]:
        rows = frame.loc[frame["strike"] == strike]
        if rows.empty:
            return None
        return rows.iloc[0]

    for exp, (calls, puts) in chain.items():
        T = max((pd.Timestamp(exp) - run_date).days / 365.0, 1e-3)
        common = np.intersect1d(calls["strike"].values, puts["strike"].values)
        if len(common) == 0:
            continue
        atm = float(common[np.argmin(np.abs(common - S))])

        call_atm_row = row_at_strike(calls, atm)
        put_atm_row = row_at_strike(puts, atm)
        call_atm_q = option_quote(call_atm_row) if call_atm_row is not None else None
        put_atm_q = option_quote(put_atm_row) if put_atm_row is not None else None

        iv_c = call_atm_q["iv"] if call_atm_q is not None else np.nan
        iv_p = put_atm_q["iv"] if put_atm_q is not None else np.nan
        iv_mean = float(np.nanmean([iv_c, iv_p]))
        if np.isnan(iv_near) and np.isfinite(iv_mean):
            iv_near = iv_mean

        if call_atm_q is not None and not np.isnan(beta) and T > 0:
            initial_sigma = call_atm_q["iv"] if np.isfinite(call_atm_q["iv"]) and call_atm_q["iv"] > 0 else 0.2
            iv_mass = implied_volatility_mass(
                call_atm_q["mid"], S, atm, T, rf, beta, "call",
                initial_sigma=initial_sigma
            )
            if np.isfinite(iv_mass):
                mass_rows.append((T, iv_mass))

        for k in common:
            k = float(k)
            c_row = row_at_strike(calls, k)
            p_row = row_at_strike(puts, k)
            c_q = option_quote(c_row) if c_row is not None else None
            p_q = option_quote(p_row) if p_row is not None else None
            if c_q is None or p_q is None:
                continue
            synth = S - k * np.exp(-rf * T)
            residual = (c_q["mid"] - p_q["mid"]) - synth
            spread_tol = 0.5 * ((c_q["ask"] - c_q["bid"]) + (p_q["ask"] - p_q["bid"])) if c_q["bidask_valid"] and p_q["bidask_valid"] else np.nan
            parity_tolerance = max(0.05, 0.001 * S, spread_tol)
            is_conserved = bool(np.isfinite(residual) and np.isfinite(parity_tolerance) and abs(residual) <= parity_tolerance)
            gluon_rows.append({
                "exp": exp,
                "valuation_date": run_date,
                "spot": S,
                "K": k,
                "T": T,
                "C_mid": c_q["mid"],
                "P_mid": p_q["mid"],
                "C_minus_P": c_q["mid"] - p_q["mid"],
                "synth": synth,
                "residual": residual,
                "parity_tolerance": parity_tolerance,
                "is_conserved": is_conserved,
                "call_quote_source": c_q["quote_source"],
                "put_quote_source": p_q["quote_source"],
                "call_bidask_valid": c_q["bidask_valid"],
                "put_bidask_valid": p_q["bidask_valid"],
                "call_rel_spread": c_q["rel_spread"],
                "put_rel_spread": p_q["rel_spread"],
                "call_volume": c_q["volume"],
                "put_volume": p_q["volume"],
                "call_openInterest": c_q["openInterest"],
                "put_openInterest": p_q["openInterest"],
                "call_lastTradeDate": c_row.get("lastTradeDate", pd.NaT),
                "put_lastTradeDate": p_row.get("lastTradeDate", pd.NaT),
            })
        if not np.isnan(beta):
            smile_points = []
            for _, row in calls.iterrows():
                strike = float(row.get("strike", np.nan))
                if not np.isfinite(strike) or strike <= 0:
                    continue
                q = option_quote(row)
                if q is None:
                    continue
                log_moneyness = float(np.log(strike / S))
                initial_sigma = q["iv"] if np.isfinite(q["iv"]) and q["iv"] > 0 else 0.2
                iv_adj = implied_volatility_mass(
                    q["mid"], S, strike, T, rf, beta, "call",
                    initial_sigma=initial_sigma
                )
                if np.isfinite(iv_adj):
                    smile_points.append((log_moneyness, iv_adj))
            if len(smile_points) >= 2 and len(set(x for x, _ in smile_points)) >= 2:
                x, y = zip(*smile_points)
                slope, intercept, r_value, p_value, std_err = linregress(x, y)
                smile_rows.append({
                    "exp": exp,
                    "valuation_date": run_date,
                    "spot": S,
                    "T": T,
                    "n_points": len(smile_points),
                    "slope": slope,
                    "intercept": intercept,
                    "r_value": r_value,
                    "r2": r_value ** 2,
                    "p_value": p_value,
                    "std_err": std_err,
                })

        if not np.isnan(beta) and beta != 0 and np.isfinite(iv_mean):
            inertia_rows.append({
                "exp": exp,
                "valuation_date": run_date,
                "spot": S,
                "T": T,
                "IV": iv_mean,
                "inertia": financial_inertia(iv_mean, beta)
            })

    iv_mass_near = min(mass_rows, key=lambda x: x[0])[1] if mass_rows else np.nan
    mass_corr = -beta * (iv_near ** 2) if not np.isnan(beta) and not np.isnan(iv_near) else np.nan
    inertia_atm = financial_inertia(iv_near, beta) if not np.isnan(beta) and not np.isnan(iv_near) else np.nan

    return {
        "iv_near": iv_near,
        "iv_mass_near": iv_mass_near,
        "mass_corr": mass_corr,
        "inertia_atm": inertia_atm,
        "gluon": pd.DataFrame(gluon_rows),
        "smile": pd.DataFrame(smile_rows),
        "inertia_by_exp": pd.DataFrame(inertia_rows)
    }

def build_pair_history(price_plus: pd.Series, price_minus: pd.Series,
                       regime: pd.Series, strat_ret: pd.Series, bh_ret: pd.Series) -> pd.DataFrame:
    idx = price_plus.index.intersection(price_minus.index)
    pp, pn = price_plus.loc[idx], price_minus.loc[idx]
    reg = regime.reindex(idx).fillna(False).astype(bool)

    ret_plus = pp.pct_change().fillna(0)
    ret_minus = pn.pct_change().fillna(0)
    pos_plus = (~reg).shift(1).fillna(True).astype(float)
    pos_minus = reg.shift(1).fillna(False).astype(float)

    hist = pd.DataFrame({
        "price_plus": pp,
        "price_minus": pn,
        "ret_plus": ret_plus,
        "ret_minus": ret_minus,
        "regime": reg.astype(int),
        "position_plus": pos_plus,
        "position_minus": pos_minus,
        "strategy_return": strat_ret.reindex(idx).fillna(0),
        "buy_hold_return": bh_ret.reindex(idx).fillna(0),
    }, index=idx)
    hist["gross_return"] = hist["strategy_return"]
    hist["strategy_equity"] = (1 + hist["strategy_return"]).cumprod()
    hist["buy_hold_equity"] = (1 + hist["buy_hold_return"]).cumprod()
    hist["entry_signal"] = (hist["regime"].diff() == 1).fillna(False).astype(int)
    hist["exit_signal"] = (hist["regime"].diff() == -1).fillna(False).astype(int)
    weights = hist[["position_plus", "position_minus"]]
    hist["turnover"] = weights.diff().abs().sum(axis=1).fillna(0.0)
    hist["switch_flag"] = (hist["turnover"] > 0).astype(int)
    hist["active_leg"] = np.where(hist["position_minus"] > hist["position_plus"], "minus", "plus")
    return hist

# ───────────────────────────────────────────────────────────────────────────────
# JANUS TRADING STRATEGY
# Regime = 1 (crash): hold R- (safe haven, negative-mass universe dominates)
# Regime = 0 (normal): hold R+ (risky asset, positive-mass universe dominates)
# Position is shifted by 1 day to avoid look-ahead on the signal itself.
# ───────────────────────────────────────────────────────────────────────────────
def run_pair_strategy(price_plus: pd.Series, price_minus: pd.Series,
                      config: Optional[RunConfig] = None) -> Dict:
    config = ensure_config(config)
    idx = price_plus.index.intersection(price_minus.index)
    pp, pn = price_plus.loc[idx], price_minus.loc[idx]

    regime, diag = crash_regime_jpp_accel(pp, pn, config=config)
    ret_plus = pp.pct_change().fillna(0)
    ret_minus = pn.pct_change().fillna(0)
    pos_plus = (~regime).shift(1).fillna(True).astype(float)
    pos_minus = regime.shift(1).fillna(False).astype(float)

    strat_ret = pos_plus * ret_plus + pos_minus * ret_minus
    bh_ret = ret_plus
    history = build_pair_history(pp, pn, regime, strat_ret, bh_ret)

    return {"strat_ret": strat_ret, "bh_ret": bh_ret, "regime": regime, "diag": diag, "history": history}

def compute_stats(ret: pd.Series, name: str) -> Dict:
    r = ret.dropna()
    if len(r) < 30:
        return {"strat": name}
    eq     = (1 + r).cumprod()
    cagr   = eq.iloc[-1] ** (252 / len(r)) - 1 if eq.iloc[-1] > 0 else -1
    vol    = r.std() * np.sqrt(252)
    sharpe = r.mean() * 252 / vol if vol > 0 else 0
    dd     = eq / eq.cummax() - 1
    maxdd  = dd.min()
    calmar = cagr / abs(maxdd) if maxdd < 0 else 0
    return {"strat": name, "CAGR": cagr, "Sharpe": sharpe, "MaxDD": maxdd, "Calmar": calmar}

# ───────────────────────────────────────────────────────────────────────────────
# MAIN
# ───────────────────────────────────────────────────────────────────────────────

def safe_sheet_name(name: str) -> str:
    cleaned = "".join("_" if ch in "[]:*?/\\" else ch for ch in name)
    return cleaned[:31]


def prepare_export_frame(data: Union[pd.Series, pd.DataFrame], index_label: str = "date") -> pd.DataFrame:
    if isinstance(data, pd.Series):
        df = data.to_frame(name=data.name or "value")
    else:
        df = data.copy()

    if not isinstance(df.index, pd.RangeIndex):
        index_name = df.index.name or index_label
        df = df.reset_index()
        if len(df.columns) > 0 and df.columns[0] == "index":
            df = df.rename(columns={"index": index_name})

    if df.empty and len(df.columns) == 0:
        return pd.DataFrame({"info": ["Aucune donnee disponible"]})

    for col in df.columns:
        series = df[col]
        if pd.api.types.is_datetime64tz_dtype(series):
            df[col] = series.dt.tz_localize(None)
        elif pd.api.types.is_object_dtype(series):
            has_tz = series.map(lambda v: isinstance(v, (pd.Timestamp, datetime)) and getattr(v, "tzinfo", None) is not None).any()
            if has_tz:
                df[col] = series.map(
                    lambda v: v.tz_localize(None) if isinstance(v, pd.Timestamp) and v.tzinfo is not None
                    else v.replace(tzinfo=None) if isinstance(v, datetime) and v.tzinfo is not None
                    else v
                )

    return df.replace([np.inf, -np.inf], np.nan)


def format_excel_sheet(ws) -> None:
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    header_fill = PatternFill("solid", fgColor="1F4E78")
    header_font = Font(color="FFFFFF", bold=True)
    header_align = Alignment(horizontal="center", vertical="center")
    left_align = Alignment(horizontal="left", vertical="center")
    right_align = Alignment(horizontal="right", vertical="center")
    center_align = Alignment(horizontal="center", vertical="center")

    ws.freeze_panes = "A2"
    ws.row_dimensions[1].height = 22

    if ws.max_row >= 1 and ws.max_column >= 1:
        ws.auto_filter.ref = ws.dimensions

    for cell in ws[1]:
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = header_align

    for row in ws.iter_rows(min_row=2):
        for cell in row:
            value = cell.value
            if isinstance(value, bool):
                cell.alignment = center_align
            elif isinstance(value, (int, float, np.integer, np.floating)):
                cell.alignment = right_align
            else:
                cell.alignment = left_align

            if isinstance(value, (pd.Timestamp, datetime, date)):
                cell.number_format = "yyyy-mm-dd"

    for col_idx, column_cells in enumerate(ws.columns, start=1):
        max_len = 0
        for cell in column_cells:
            value = cell.value
            if value is None:
                continue
            if isinstance(value, (pd.Timestamp, datetime, date)):
                display = value.strftime("%Y-%m-%d")
            else:
                display = str(value)
            max_len = max(max_len, len(display))
        ws.column_dimensions[get_column_letter(col_idx)].width = min(max(max_len + 2, 12), 36)


def export_full_results_to_xlsx(prices: Dict[str, pd.Series],
                                models: Dict[str, CompleteFinancialMassModel],
                                chains: Dict[str, Dict],
                                profiles: Dict[str, Dict[str, Any]],
                                asset_exports: Dict[str, Dict[str, pd.DataFrame]],
                                pair_results: Dict[str, Dict[str, Any]],
                                global_exports: Dict[str, pd.DataFrame],
                                all_stats: List[Dict[str, Any]],
                                demo_results: Dict[str, Any],
                                config: Optional[RunConfig] = None) -> Path:
    config = ensure_config(config)
    output_path = OUTPUT_DIR / "bigravity_complete_export.xlsx"
    used_names = set()
    detail_sheets = []

    def unique_sheet_name(name: str) -> str:
        base = safe_sheet_name(name)
        candidate = base
        counter = 1
        while candidate in used_names:
            suffix = f"_{counter}"
            candidate = f"{base[:31 - len(suffix)]}{suffix}"
            counter += 1
        used_names.add(candidate)
        return candidate

    def queue_sheet(name: str, data: Union[pd.Series, pd.DataFrame],
                    description: str, index_label: str = "date") -> None:
        detail_sheets.append({
            "name": unique_sheet_name(name),
            "frame": prepare_export_frame(data, index_label=index_label),
            "description": description,
        })

    asset_summary_rows = []
    for sym in sorted(prices):
        price = prices[sym]
        model = models[sym]
        profile = profiles[sym]
        chain = chains.get(sym, {})
        asset_bundle = asset_exports.get(sym, {})

        asset_summary_rows.append({
            "symbol": sym,
            "obs": len(price),
            "start_date": price.index.min(),
            "end_date": price.index.max(),
            "start_price": float(price.iloc[0]),
            "end_price": float(price.iloc[-1]),
            "price_archive_spot": profile.get("price_archive_spot", float(price.iloc[-1])),
            "price_archive_date": profile.get("price_archive_date", price.index.max()),
            "option_spot": profile.get("option_spot", profile.get("S")),
            "option_spot_date": profile.get("option_spot_date"),
            "option_spot_source": profile.get("option_spot_source"),
            "beta": profile["beta"],
            "alpha": profile["alpha"],
            "r2": profile["r2"],
            "classification": profile["classification"],
            "iv_near": profile["iv_near"],
            "iv_mass_near": profile["iv_mass_near"],
            "mass_corr": profile["mass_corr"],
            "inertia_atm": profile["inertia_atm"],
            "option_expiries": len(chain),
        })

        queue_sheet(f"asset_{sym}_calc_history",
                    asset_bundle.get("calc_history", asset_calculation_history(price, model, config=config)),
                    f"Historique complet des calculs fragilite pour {sym}")
        queue_sheet(f"asset_{sym}_fragility_reg",
                    asset_bundle.get("fragility_reg", model.reg_df),
                    f"Echantillon exact utilise pour la regression fragilite de {sym}")
        queue_sheet(f"asset_{sym}_rolling_fragility",
                    asset_bundle.get("rolling_fragility", pd.DataFrame({"info": ["Aucune donnee disponible"]})),
                    f"Fragilite rolling pour {sym}")
        queue_sheet(f"asset_{sym}_fragility_hac",
                    asset_bundle.get("fragility_hac", pd.DataFrame({"info": ["Aucune donnee disponible"]})),
                    f"Test HAC de la loi de fragilite pour {sym}")
        queue_sheet(f"asset_{sym}_fragility_tests",
                    asset_bundle.get("fragility_tests", pd.DataFrame({"info": ["Aucune donnee disponible"]})),
                    f"Resume des tests de fragilite pour {sym}")
        queue_sheet(f"asset_{sym}_options_summary",
                    pd.DataFrame([{
                        "symbol": sym,
                        "spot": profile["S"],
                        "price_archive_spot": profile.get("price_archive_spot"),
                        "price_archive_date": profile.get("price_archive_date"),
                        "option_spot": profile.get("option_spot", profile.get("S")),
                        "option_spot_date": profile.get("option_spot_date"),
                        "option_spot_source": profile.get("option_spot_source"),
                        "beta": profile["beta"],
                        "alpha": profile["alpha"],
                        "r2": profile["r2"],
                        "classification": profile["classification"],
                        "iv_near": profile["iv_near"],
                        "iv_mass_near": profile["iv_mass_near"],
                        "mass_corr": profile["mass_corr"],
                        "inertia_atm": profile["inertia_atm"],
                        "option_expiries": len(chain),
                    }]),
                    f"Resume options et masse financiere pour {sym}")
        queue_sheet(f"asset_{sym}_gluon",
                    profile["gluon"],
                    f"Table put-call parity et residus gluon pour {sym}")
        queue_sheet(f"asset_{sym}_smile",
                    profile["smile"],
                    f"Smile corrige par la masse pour {sym}")
        queue_sheet(f"asset_{sym}_inertia_exp",
                    profile["inertia_by_exp"],
                    f"Inertie financiere par echeance pour {sym}")

        if chain:
            for exp, (calls, puts) in chain.items():
                exp_tag = str(exp).replace("-", "")
                queue_sheet(f"opt_{sym}_{exp_tag}_calls",
                            calls,
                            f"Chaine calls brute pour {sym} expiration {exp}")
                queue_sheet(f"opt_{sym}_{exp_tag}_puts",
                            puts,
                            f"Chaine puts brute pour {sym} expiration {exp}")
        else:
            queue_sheet(f"opt_{sym}_raw_options",
                        pd.DataFrame({"info": ["Aucune chaine options disponible"]}),
                        f"Etat de l export options brut pour {sym}")

    stats_df = pd.DataFrame(all_stats)
    stats_map = {row.get("strat"): row for row in all_stats if "strat" in row}

    pair_summary_rows = []
    for pair_key, result in pair_results.items():
        pair_name = f"{result['sym_plus']}/{result['sym_minus']}"
        strat_key = f"JPP {pair_name}"
        bh_key = f"B&H {result['sym_plus']}"
        strat_stats = stats_map.get(strat_key, {})
        bh_stats = stats_map.get(bh_key, {})
        history = result["history"]
        regime = result["regime"]

        base_row = result.get("cost_summary", pd.DataFrame()).query("scenario == 'base_net'")
        stress_row = result.get("cost_summary", pd.DataFrame()).query("scenario == 'stress_net'")

        pair_summary_rows.append({
            "pair": pair_name,
            "asset_plus": result["sym_plus"],
            "asset_minus": result["sym_minus"],
            "pair_role": result.get("pair_role"),
            "pair_hypothesis": result.get("pair_hypothesis"),
            "obs": len(history),
            "crash_exposure": float(regime.mean()) if len(regime) else np.nan,
            "entries": int(history["entry_signal"].sum()) if len(history) else 0,
            "exits": int(history["exit_signal"].sum()) if len(history) else 0,
            "last_regime": int(regime.iloc[-1]) if len(regime) else np.nan,
            "final_strategy_equity": float(history["strategy_equity"].iloc[-1]) if len(history) else np.nan,
            "final_buy_hold_equity": float(history["buy_hold_equity"].iloc[-1]) if len(history) else np.nan,
            "strategy_CAGR": strat_stats.get("CAGR"),
            "strategy_Sharpe": strat_stats.get("Sharpe"),
            "strategy_MaxDD": strat_stats.get("MaxDD"),
            "strategy_Calmar": strat_stats.get("Calmar"),
            "base_net_Sharpe": base_row.iloc[0]["Sharpe"] if len(base_row) else np.nan,
            "stress_net_Sharpe": stress_row.iloc[0]["Sharpe"] if len(stress_row) else np.nan,
            "bh_CAGR": bh_stats.get("CAGR"),
            "bh_Sharpe": bh_stats.get("Sharpe"),
            "bh_MaxDD": bh_stats.get("MaxDD"),
            "bh_Calmar": bh_stats.get("Calmar"),
        })

        queue_sheet(f"pair_{pair_key}_history",
                    history,
                    f"Historique complet de la strategie pour {pair_name}")
        queue_sheet(f"pair_{pair_key}_janus",
                    result["diag"],
                    f"Diagnostic Janus complet pour {pair_name}")
        queue_sheet(f"pair_{pair_key}_net_history",
                    result.get("net_history", pd.DataFrame({"info": ["Aucune donnee disponible"]})),
                    f"Historique net sous scenarios de couts pour {pair_name}")
        queue_sheet(f"pair_{pair_key}_costs",
                    result.get("costs_detail", pd.DataFrame({"info": ["Aucune donnee disponible"]})),
                    f"Detail quotidien des couts pour {pair_name}")
        queue_sheet(f"pair_{pair_key}_benchmarks",
                    result.get("benchmark_history", pd.DataFrame({"info": ["Aucune donnee disponible"]})),
                    f"Historique des benchmarks pour {pair_name}")

        diagnostics = result.get("diagnostics", {})
        queue_sheet(f"pair_{pair_key}_stationarity", diagnostics.get("stationarity", pd.DataFrame({"info": ["Aucune donnee disponible"]})), f"Tests de stationnarite pour {pair_name}")
        queue_sheet(f"pair_{pair_key}_cointegration", diagnostics.get("cointegration", pd.DataFrame({"info": ["Aucune donnee disponible"]})), f"Tests de cointegration pour {pair_name}")
        queue_sheet(f"pair_{pair_key}_leadlag", diagnostics.get("leadlag", pd.DataFrame({"info": ["Aucune donnee disponible"]})), f"Lead-lag pour {pair_name}")
        queue_sheet(f"pair_{pair_key}_regime_buckets", diagnostics.get("regime_buckets", pd.DataFrame({"info": ["Aucune donnee disponible"]})), f"Buckets de regime pour {pair_name}")
        queue_sheet(f"pair_{pair_key}_forward_returns", diagnostics.get("forward_returns", pd.DataFrame({"info": ["Aucune donnee disponible"]})), f"Forward returns pour {pair_name}")
        queue_sheet(f"pair_{pair_key}_forward_drawdown", diagnostics.get("forward_drawdown", pd.DataFrame({"info": ["Aucune donnee disponible"]})), f"Forward drawdown pour {pair_name}")
        queue_sheet(f"pair_{pair_key}_persistence", diagnostics.get("persistence", pd.DataFrame({"info": ["Aucune donnee disponible"]})), f"Persistance de regime pour {pair_name}")
        queue_sheet(f"pair_{pair_key}_entropy", diagnostics.get("entropy", pd.DataFrame({"info": ["Aucune donnee disponible"]})), f"Entropie du signal pour {pair_name}")
        queue_sheet(f"pair_{pair_key}_attribution", diagnostics.get("attribution", pd.DataFrame({"info": ["Aucune donnee disponible"]})), f"Attribution de performance pour {pair_name}")
        queue_sheet(f"pair_{pair_key}_events", diagnostics.get("events", pd.DataFrame({"info": ["Aucune donnee disponible"]})), f"Event studies pour {pair_name}")

        robustness = result.get("robustness", {})
        queue_sheet(f"pair_{pair_key}_bootstrap_mb", robustness.get("bootstrap_mb", pd.DataFrame({"info": ["Aucune donnee disponible"]})), f"Moving-block bootstrap pour {pair_name}")
        queue_sheet(f"pair_{pair_key}_bootstrap_sb", robustness.get("bootstrap_sb", pd.DataFrame({"info": ["Aucune donnee disponible"]})), f"Stationary bootstrap pour {pair_name}")
        queue_sheet(f"pair_{pair_key}_placebo_signflip", robustness.get("placebo_signflip", pd.DataFrame({"info": ["Aucune donnee disponible"]})), f"Placebo sign-flip pour {pair_name}")
        queue_sheet(f"pair_{pair_key}_placebo_perm_regime", robustness.get("placebo_perm_regime", pd.DataFrame({"info": ["Aucune donnee disponible"]})), f"Placebo permutation de regime pour {pair_name}")
        queue_sheet(f"pair_{pair_key}_placebo_random_expo", robustness.get("placebo_random_expo", pd.DataFrame({"info": ["Aucune donnee disponible"]})), f"Placebo exposition aleatoire pour {pair_name}")
        queue_sheet(f"pair_{pair_key}_placebo_random_entries", robustness.get("placebo_random_entries", pd.DataFrame({"info": ["Aucune donnee disponible"]})), f"Placebo entrees aleatoires pour {pair_name}")

    gbm_paths = pd.DataFrame({
        "time": demo_results["gbm_standard"].index,
        "gbm_standard": demo_results["gbm_standard"].values,
        "gbm_mass_corrected": demo_results["gbm_mass_corrected"].values,
    })
    gbm_summary = pd.DataFrame([{
        "S0": demo_results["S0"],
        "K": demo_results["K"],
        "T": demo_results["T"],
        "sigma": demo_results["sigma"],
        "mu": demo_results["mu"],
        "beta": demo_results["beta"],
        "bs_standard_call": demo_results["bs_standard_call"],
        "bs_mass_corrected_call": demo_results["bs_mass_corrected_call"],
        "gbm_standard_last": float(demo_results["gbm_standard"].iloc[-1]),
        "gbm_mass_corrected_last": float(demo_results["gbm_mass_corrected"].iloc[-1]),
    }])

    summary_sheets = []

    def add_summary_sheet(name: str, frame: pd.DataFrame, description: str) -> None:
        summary_sheets.append({
            "name": unique_sheet_name(name),
            "frame": prepare_export_frame(frame),
            "description": description,
        })

    export_info_rows = [
        {"key": "generated_at", "value": pd.Timestamp.now()},
        {"key": "source_file", "value": str(Path(__file__).resolve())},
        {"key": "output_file", "value": str(output_path.resolve())},
        {"key": "assets", "value": ", ".join(sorted(prices))},
        {"key": "pairs", "value": ", ".join(f"{a}/{b}" for a, b in PAIRS)},
    ]
    export_info_rows.extend({"key": key, "value": value} for key, value in asdict(config).items())
    add_summary_sheet("export_info", pd.DataFrame(export_info_rows), "Metadonnees de generation du classeur")
    add_summary_sheet("asset_summary", pd.DataFrame(asset_summary_rows), "Resume global par actif")
    add_summary_sheet("pair_summary", pd.DataFrame(pair_summary_rows), "Resume global par paire Janus")
    add_summary_sheet("performance_summary", stats_df, "Statistiques de performance consolidees")
    add_summary_sheet("gbm_bs_summary", gbm_summary, "Resume de la demonstration GBM / Black-Scholes")
    add_summary_sheet("gbm_bs_paths", gbm_paths, "Trajectoires standard et corrigee par la masse")

    summary_descriptions = {
        "cost_summary": "Resume des performances nettes sous couts",
        "benchmark_summary": "Resume des benchmarks",
        "data_coverage": "Couverture des donnees prix",
        "options_history_status": "Statut des options historiques et snapshots",
        "grid_runs": "Runs de la grille parametrique",
        "grid_summary": "Resume agrege de la grille parametrique",
        "grid_best": "Meilleure configuration par paire",
        "grid_sensitivity": "Sensibilite par parametre",
    }
    for sheet_name, frame in global_exports.items():
        add_summary_sheet(sheet_name, frame, summary_descriptions.get(sheet_name, f"Resume {sheet_name}"))

    all_sheets = summary_sheets + detail_sheets
    sheet_index = pd.DataFrame([{
        "sheet": item["name"],
        "description": item["description"],
        "rows": len(item["frame"]),
        "columns": len(item["frame"].columns),
    } for item in all_sheets])
    all_sheets.insert(1, {
        "name": unique_sheet_name("sheet_index"),
        "frame": sheet_index,
        "description": "Index des feuilles et de leur contenu",
    })

    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        for item in all_sheets:
            item["frame"].to_excel(writer, sheet_name=item["name"], index=False)
            format_excel_sheet(writer.sheets[item["name"]])

    return output_path


def main():
    config = DEFAULT_RUN_CONFIG

    print("=" * 100)
    print("  JANUS BIGRAVITY MODEL - arXiv:0712.0067 | GBM + Black-Scholes (standard & mass-corrected)")
    print("=" * 100)

    assets = sorted({sym for pair in PAIRS for sym in pair})

    print("\n[1] Loading prices...")
    prices = {sym: fetch_price(sym) for sym in assets}

    print("[2] Fetching options chains...")
    chains = {}
    for sym in assets:
        try:
            chains[sym] = fetch_options(sym)
        except Exception:
            chains[sym] = {}


    print("\n[3] Full analysis (beta, IV standard, IV mass-corrected, adjusted smile)...")
    profiles = {}
    models = {}
    asset_exports = {}
    for sym in assets:
        print(f"  Processing {sym}...")
        price = prices[sym]
        model = CompleteFinancialMassModel(price, config=config)
        models[sym] = model
        beta, alpha, r2 = model.beta, model.alpha, model.r2
        archive_spot = float(price.iloc[-1])
        archive_spot_date = pd.Timestamp(price.index[-1]).normalize()
        option_spot, option_spot_date, option_spot_source = fetch_option_spot(sym, archive_spot, archive_spot_date)
        opts = analyze_options_full(chains[sym], option_spot, beta, config.rf, valuation_date=option_spot_date)
        profiles[sym] = {
            "beta": beta, "alpha": alpha, "r2": r2,
            "classification": model.classification, "S": option_spot,
            "price_archive_spot": archive_spot,
            "price_archive_date": archive_spot_date,
            "option_spot": option_spot,
            "option_spot_date": option_spot_date,
            "option_spot_source": option_spot_source,
            **opts,
        }
        asset_exports[sym] = build_asset_diagnostics_exports(price, model, config, asset_calculation_history)

    print("\n" + "-" * 100)
    print(f"{'Symbol':<8} {'beta':>8} {'R2':>6} {'IV std':>8} {'IV mass':>9} {'Mass corr':>12} {'Inertia':>10}   Status")
    print("-" * 100)
    for sym, p in profiles.items():
        print(f"{sym:<8} {p['beta']:>+8.4f} {p['r2']:>6.3f} "
              f"{p['iv_near']:>8.2%} {p['iv_mass_near']:>9.2%} "
              f"{p['mass_corr']:>+12.6f} {p['inertia_atm']:>+10.4f}   {p['classification']}")

    print("\n" + "-" * 100)
    print("  JANUS STRATEGY  (entry: H+^2 < 0 confirmed | exit: acc_plus > 0)")
    headline_stats = []
    all_stats = []
    pair_results = {}
    cost_summaries = []
    benchmark_summaries = []
    for sym_p, sym_n in PAIRS:
        if sym_p not in prices or sym_n not in prices:
            continue
        pair_name = f"{sym_p}/{sym_n}"
        print(f"\n  Pair: R+ = {sym_p}  /  R- = {sym_n}")
        res = run_pair_strategy(prices[sym_p], prices[sym_n], config=config)
        costed_history, cost_summary = apply_cost_model(res["history"], pair_name, config)
        benchmark_history, benchmark_summary = build_benchmark_exports(costed_history, pair_name, config)
        diagnostics = build_pair_diagnostics_exports(costed_history, res["diag"], config)
        robustness = build_pair_robustness_exports(costed_history, res["diag"], config)
        pair_role, pair_hypothesis = classify_pair_role(sym_p, sym_n, profiles)

        res["history"] = costed_history
        res["net_history"] = costed_history[[
            "gross_return", "base_total_cost", "stress_total_cost",
            "base_net_return", "stress_net_return",
            "strategy_equity", "base_net_equity", "stress_net_equity",
        ]].copy()
        res["costs_detail"] = costed_history[[
            "turnover", "switch_flag",
            "base_transaction_cost", "stress_transaction_cost",
            "base_carry_cost", "stress_carry_cost",
            "base_total_cost", "stress_total_cost",
        ]].copy()
        res["cost_summary"] = cost_summary
        res["benchmark_history"] = benchmark_history
        res["benchmark_summary"] = benchmark_summary
        res["diagnostics"] = diagnostics
        res["robustness"] = robustness
        res["pair_role"] = pair_role
        res["pair_hypothesis"] = pair_hypothesis

        regime = res["regime"]
        n_switches = int((regime.astype(int).diff() == 1).sum())
        print(f"    R- exposure: {regime.mean():.1%}  |  Regime switches: {n_switches}")

        pair_results[f"{sym_p}_{sym_n}"] = {"sym_plus": sym_p, "sym_minus": sym_n, **res}

        headline_stats.append(compute_stats(res["strat_ret"], f"JPP {pair_name}"))
        headline_stats.append(compute_stats(res["bh_ret"], f"B&H {sym_p}"))

        all_stats.append(compute_stats(res["strat_ret"], f"JPP {pair_name}"))
        all_stats.append(compute_stats(res["bh_ret"], f"B&H {sym_p}"))
        all_stats.append(compute_stats(costed_history["base_net_return"], f"JPP BASE_NET {pair_name}"))
        all_stats.append(compute_stats(costed_history["stress_net_return"], f"JPP STRESS_NET {pair_name}"))
        all_stats.extend(benchmark_summary.to_dict("records"))

        pair_cost_summary = cost_summary.copy()
        pair_cost_summary.insert(0, "pair", pair_name)
        cost_summaries.append(pair_cost_summary)

        pair_bench_summary = benchmark_summary.copy()
        pair_bench_summary.insert(0, "pair", pair_name)
        benchmark_summaries.append(pair_bench_summary)

    print("\n" + "=" * 100)
    print("  PERFORMANCE SUMMARY")
    print("-" * 100)
    print(f"{'Strategy':<30} {'CAGR':>10} {'Sharpe':>10} {'MaxDD':>10} {'Calmar':>10}")
    print("-" * 100)
    for stat in headline_stats:
        if "CAGR" in stat:
            print(f"{stat['strat']:<30} {stat['CAGR']:>9.2%} {stat['Sharpe']:>9.2f} "
                  f"{stat['MaxDD']:>9.2%} {stat['Calmar']:>9.2f}")

    print("\n" + "=" * 100)
    print("  GBM & BLACK-SCHOLES DEMONSTRATION (standard vs mass-corrected)")
    print("-" * 100)
    S0 = 100.0
    K = 105.0
    T = 0.5
    sigma = 0.2
    mu = 0.05
    beta_spy = profiles.get("SPY", {}).get("beta", 1.15)
    print(f"  S0={S0}  K={K}  T={T}y  sigma={sigma:.1%}  mu={mu:.1%}  beta={beta_spy:.4f}")
    bs_std_call = black_scholes_price(S0, K, T, config.rf, sigma, "call")
    bs_mass_call = black_scholes_mass_price(S0, K, T, config.rf, sigma, beta_spy, "call")
    print(f"  Black-Scholes standard (call)      : {bs_std_call:.4f}")
    print(f"  Black-Scholes mass-corrected (call): {bs_mass_call:.4f}")
    gbm_std = gbm_simulate(S0, mu, sigma, T, 100, beta=0.0)
    gbm_mass = gbm_simulate(S0, mu, sigma, T, 100, beta=beta_spy)
    print(f"  GBM standard last price : {gbm_std.iloc[-1]:.2f}")
    print(f"  GBM mass-corrected last : {gbm_mass.iloc[-1]:.2f}")

    global_exports = {}
    global_exports.update(build_data_coverage_exports(prices, chains, config))
    global_exports.update(run_parameter_grid(prices, profiles, PAIRS, config, run_pair_strategy, apply_cost_model))
    global_exports["cost_summary"] = pd.concat(cost_summaries, ignore_index=True) if cost_summaries else pd.DataFrame({"info": ["No cost summary"]})
    global_exports["benchmark_summary"] = pd.concat(benchmark_summaries, ignore_index=True) if benchmark_summaries else pd.DataFrame({"info": ["No benchmark summary"]})

    workbook_path = export_full_results_to_xlsx(
        prices=prices,
        models=models,
        chains=chains,
        profiles=profiles,
        asset_exports=asset_exports,
        pair_results=pair_results,
        global_exports=global_exports,
        all_stats=all_stats,
        demo_results={
            "S0": S0,
            "K": K,
            "T": T,
            "sigma": sigma,
            "mu": mu,
            "beta": beta_spy,
            "bs_standard_call": bs_std_call,
            "bs_mass_corrected_call": bs_mass_call,
            "gbm_standard": gbm_std,
            "gbm_mass_corrected": gbm_mass,
        },
        config=config,
    )
    print(f"\n[SAVE] Workbook exported: {workbook_path}")

    print("\n" + "=" * 100)
    print("  DONE.")
    print("=" * 100)


if __name__ == "__main__":
    main()
