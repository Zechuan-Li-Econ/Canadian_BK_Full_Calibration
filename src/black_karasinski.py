"""One-factor Black--Karasinski calibration on a recombining trinomial tree.

The model is

    d log(r_t) = [theta(t) - a log(r_t)] dt + sigma dW_t.

We write log(r_t) = alpha(t) + x_t, where x follows a zero-mean OU process.
The deterministic alpha values are solved sequentially so Arrow--Debreu state
prices reproduce the supplied initial discount curve.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Dict, Iterable

import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize


@dataclass(frozen=True)
class OUParameters:
    """Maximum-likelihood estimates for a mean-reverting log-rate process."""

    mean_reversion: float
    long_run_log_rate: float
    volatility: float
    log_likelihood: float
    converged: bool
    observations: int


def tenor_to_years(name: str) -> float:
    """Convert Bank of Canada names such as ZC025YR and ZC3000YR to years."""

    match = re.fullmatch(r"ZC(\d+)YR", str(name))
    if match is None:
        raise ValueError(f"Unrecognised tenor name: {name}")
    return float(match.group(1)) / 100.0


def load_yield_curve_data(path: str | Path) -> pd.DataFrame:
    """Load, validate, and return decimal zero-coupon yields indexed by date."""

    raw = pd.read_csv(path)
    if "Date" not in raw.columns:
        raise ValueError("The input must contain a Date column.")

    raw["Date"] = pd.to_datetime(raw["Date"], errors="coerce")
    raw = raw.dropna(axis=1, how="all").dropna(subset=["Date"])
    if raw["Date"].duplicated().any():
        raise ValueError("Duplicate dates found in input data.")

    tenor_columns = [column for column in raw.columns if column != "Date"]
    if not tenor_columns:
        raise ValueError("No yield tenor columns were found.")
    maturities = np.array([tenor_to_years(column) for column in tenor_columns])
    if np.any(np.diff(maturities) <= 0):
        raise ValueError("Yield tenors must be strictly increasing.")

    yields = raw.set_index("Date")[tenor_columns].apply(pd.to_numeric, errors="coerce")
    yields = yields.sort_index()
    if yields.isna().any().any():
        missing = int(yields.isna().sum().sum())
        raise ValueError(f"Input yield panel contains {missing} missing values.")
    if (yields <= 0).any().any():
        raise ValueError("Black--Karasinski requires strictly positive rates.")
    return yields


def estimate_ou_mle(log_rates: Iterable[float], dates: Iterable[pd.Timestamp]) -> OUParameters:
    """Estimate OU parameters with the exact transition density.

    Calendar-time gaps are used, so weekends and holidays do not silently count
    as one identical daily step. Parameters are annualised.
    """

    x = np.asarray(list(log_rates), dtype=float)
    date_index = pd.DatetimeIndex(dates)
    if len(x) != len(date_index) or len(x) < 20:
        raise ValueError("Rates and dates must have equal length and at least 20 observations.")
    if not np.isfinite(x).all():
        raise ValueError("Log rates must be finite.")

    delta = (date_index[1:] - date_index[:-1]).total_seconds().to_numpy() / (
        365.25 * 24 * 60 * 60
    )
    if np.any(delta <= 0):
        raise ValueError("Dates must be strictly increasing.")
    x_prev, x_next = x[:-1], x[1:]

    def negative_log_likelihood(parameters: np.ndarray) -> float:
        log_a, mu, log_sigma = parameters
        a = np.exp(log_a)
        sigma = np.exp(log_sigma)
        phi = np.exp(-a * delta)
        conditional_mean = mu + phi * (x_prev - mu)
        conditional_variance = sigma**2 * (-np.expm1(-2.0 * a * delta)) / (2.0 * a)
        residual = x_next - conditional_mean
        return float(
            0.5 * np.sum(
                np.log(2.0 * np.pi * conditional_variance)
                + residual**2 / conditional_variance
            )
        )

    starts = [
        np.array([np.log(a0), float(np.mean(x)), np.log(float(np.std(np.diff(x))) * np.sqrt(252))])
        for a0 in (0.05, 0.20, 1.00)
    ]
    bounds = [(-7.0, np.log(5.0)), (-12.0, 2.0), (-7.0, np.log(5.0))]
    fits = [minimize(negative_log_likelihood, start, method="L-BFGS-B", bounds=bounds) for start in starts]
    result = min(fits, key=lambda fit: fit.fun)
    a, mu, sigma = np.exp(result.x[0]), result.x[1], np.exp(result.x[2])
    return OUParameters(
        mean_reversion=float(a),
        long_run_log_rate=float(mu),
        volatility=float(sigma),
        log_likelihood=float(-result.fun),
        converged=bool(result.success),
        observations=len(x),
    )


class BlackKarasinskiTree:
    """Recombining moment-matched trinomial BK tree calibrated to a curve."""

    def __init__(self, mean_reversion: float, volatility: float, dt: float = 0.25):
        if mean_reversion <= 0 or volatility <= 0 or dt <= 0:
            raise ValueError("mean_reversion, volatility, and dt must be positive.")
        self.mean_reversion = float(mean_reversion)
        self.volatility = float(volatility)
        self.dt = float(dt)
        self.phi = float(np.exp(-self.mean_reversion * self.dt))
        self.conditional_variance = float(
            self.volatility**2
            * (-np.expm1(-2.0 * self.mean_reversion * self.dt))
            / (2.0 * self.mean_reversion)
        )
        self.dx = float(np.sqrt(3.0 * self.conditional_variance))
        self.alphas: list[float] = []
        self.state_prices: list[Dict[int, float]] = []
        self.market_discount_factors: np.ndarray | None = None

    def state_value(self, node: int) -> float:
        return node * self.dx

    def transition(self, node: int) -> tuple[tuple[int, float], ...]:
        """Return next-node probabilities matching exact OU mean and variance."""

        expected_x = self.phi * self.state_value(node)
        centre = int(np.floor(expected_x / self.dx + 0.5))
        eta = expected_x / self.dx - centre
        variance_ratio = self.conditional_variance / self.dx**2
        p_up = 0.5 * (variance_ratio + eta**2 + eta)
        p_mid = 1.0 - variance_ratio - eta**2
        p_down = 0.5 * (variance_ratio + eta**2 - eta)
        probabilities = np.array([p_down, p_mid, p_up])
        if np.min(probabilities) < -1e-12:
            raise ArithmeticError(f"Negative transition probability at node {node}: {probabilities}")
        probabilities = np.maximum(probabilities, 0.0)
        probabilities /= probabilities.sum()
        return (
            (centre - 1, float(probabilities[0])),
            (centre, float(probabilities[1])),
            (centre + 1, float(probabilities[2])),
        )

    def short_rate(self, step: int, node: int) -> float:
        if step >= len(self.alphas):
            raise IndexError("Tree is not calibrated through the requested step.")
        return float(np.exp(self.alphas[step] + self.state_value(node)))

    def calibrate(self, market_discount_factors: Iterable[float]) -> pd.DataFrame:
        """Calibrate one deterministic log-rate shift per time step."""

        discounts = np.asarray(list(market_discount_factors), dtype=float)
        if discounts.ndim != 1 or len(discounts) == 0:
            raise ValueError("market_discount_factors must be a non-empty vector.")
        if np.any(~np.isfinite(discounts)) or np.any(discounts <= 0) or np.any(discounts >= 1):
            raise ValueError("Discount factors must be finite and strictly between zero and one.")
        if np.any(np.diff(discounts) >= 0):
            raise ValueError("Positive-rate discount factors must be strictly decreasing.")

        self.alphas = []
        self.state_prices = [{0: 1.0}]
        self.market_discount_factors = discounts.copy()
        rows: list[dict[str, float]] = []

        for step, target_discount in enumerate(discounts):
            current_prices = self.state_prices[step]

            def objective(alpha: float) -> float:
                model_discount = sum(
                    state_price
                    * np.exp(-np.exp(alpha + self.state_value(node)) * self.dt)
                    for node, state_price in current_prices.items()
                )
                return float(model_discount - target_discount)

            lower, upper = -20.0, 5.0
            while objective(lower) < 0:
                lower -= 5.0
            while objective(upper) > 0:
                upper += 5.0
            alpha = float(brentq(objective, lower, upper, xtol=1e-14, rtol=1e-14))
            self.alphas.append(alpha)

            next_prices: Dict[int, float] = {}
            for node, state_price in current_prices.items():
                discount = np.exp(-np.exp(alpha + self.state_value(node)) * self.dt)
                for next_node, probability in self.transition(node):
                    next_prices[next_node] = next_prices.get(next_node, 0.0) + state_price * discount * probability
            self.state_prices.append(next_prices)
            model_discount = float(sum(next_prices.values()))
            rows.append(
                {
                    "step": step + 1,
                    "maturity_years": (step + 1) * self.dt,
                    "alpha": alpha,
                    "market_discount_factor": target_discount,
                    "model_discount_factor": model_discount,
                    "absolute_price_error": abs(model_discount - target_discount),
                    "nodes": len(current_prices),
                    "minimum_short_rate": min(np.exp(alpha + self.state_value(node)) for node in current_prices),
                    "maximum_short_rate": max(np.exp(alpha + self.state_value(node)) for node in current_prices),
                }
            )
        return pd.DataFrame(rows)

    def zero_bond_values(self, valuation_step: int, maturity_step: int) -> Dict[int, float]:
        """Return zero-coupon bond values at every node of a valuation layer."""

        if not (0 <= valuation_step < maturity_step <= len(self.alphas)):
            raise ValueError("Require 0 <= valuation_step < maturity_step <= calibrated steps.")
        values: Dict[int, float] = {node: 1.0 for node in self.state_prices[maturity_step]}
        for step in range(maturity_step - 1, valuation_step - 1, -1):
            previous: Dict[int, float] = {}
            for node in self.state_prices[step]:
                expected_value = sum(probability * values[next_node] for next_node, probability in self.transition(node))
                previous[node] = float(
                    np.exp(-self.short_rate(step, node) * self.dt) * expected_value
                )
            values = previous
        return values

    def european_zero_bond_call(self, expiry_step: int, maturity_step: int, strike: float) -> float:
        """Price a European call on a zero-coupon bond using state prices."""

        if strike <= 0:
            raise ValueError("strike must be positive.")
        bond_values = self.zero_bond_values(expiry_step, maturity_step)
        return float(
            sum(
                self.state_prices[expiry_step][node] * max(value - strike, 0.0)
                for node, value in bond_values.items()
            )
        )
