"""Run the complete historical-estimation and BK curve-calibration workflow."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.black_karasinski import BlackKarasinskiTree, estimate_ou_mle, load_yield_curve_data, tenor_to_years


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "CAD2000_2015Yield.csv"
OUTPUT_DIR = ROOT / "outputs"
SHORT_RATE_PROXY = "ZC025YR"
TREE_DT = 0.25


def run_analysis() -> dict[str, float | str | bool]:
    OUTPUT_DIR.mkdir(exist_ok=True)
    yields = load_yield_curve_data(DATA_PATH)
    maturities = np.array([tenor_to_years(column) for column in yields.columns])

    log_proxy = np.log(yields[SHORT_RATE_PROXY])
    estimates = estimate_ou_mle(log_proxy, yields.index)
    if not estimates.converged:
        raise RuntimeError("OU maximum-likelihood estimation did not converge.")

    curve_date = yields.index[-1]
    market_yields = yields.iloc[-1].to_numpy(dtype=float)
    market_discount_factors = np.exp(-market_yields * maturities)

    tree = BlackKarasinskiTree(
        mean_reversion=estimates.mean_reversion,
        volatility=estimates.volatility,
        dt=TREE_DT,
    )
    calibration = tree.calibrate(market_discount_factors)
    calibration["market_zero_yield"] = market_yields
    calibration["model_zero_yield"] = -np.log(calibration["model_discount_factor"]) / maturities
    calibration["yield_error_basis_points"] = (
        calibration["model_zero_yield"] - calibration["market_zero_yield"]
    ) * 10_000

    expiry_step, maturity_step = int(5 / TREE_DT), int(10 / TREE_DT)
    forward_bond_price = market_discount_factors[maturity_step - 1] / market_discount_factors[expiry_step - 1]
    illustrative_strike = float(forward_bond_price)
    illustrative_option_price = tree.european_zero_bond_call(
        expiry_step=expiry_step,
        maturity_step=maturity_step,
        strike=illustrative_strike,
    )

    calibration.to_csv(OUTPUT_DIR / "curve_calibration.csv", index=False)
    pd.DataFrame(
        {
            "date": yields.index[1:],
            "log_short_rate_proxy": log_proxy.iloc[1:].to_numpy(),
        }
    ).to_csv(OUTPUT_DIR / "historical_log_rate_proxy.csv", index=False)

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(9, 5))
    for tenor in ["ZC025YR", "ZC100YR", "ZC500YR", "ZC1000YR", "ZC3000YR"]:
        ax.plot(yields.index, yields[tenor] * 100, label=f"{tenor_to_years(tenor):g}Y")
    ax.set(title="Canadian zero-coupon yields, 2000–2015", xlabel="Date", ylabel="Yield (%)")
    ax.legend(title="Maturity")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "historical_yields.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(maturities, market_yields * 100, linewidth=2.5, label="Market curve")
    ax.scatter(maturities, calibration["model_zero_yield"] * 100, s=12, label="BK tree fit")
    ax.set(
        title=f"BK fit to Canadian zero-coupon curve on {curve_date.date()}",
        xlabel="Maturity (years)",
        ylabel="Continuously compounded zero yield (%)",
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "curve_fit.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(calibration["maturity_years"], calibration["alpha"], color="tab:purple")
    ax.set(title="Calibrated BK deterministic log-rate shift", xlabel="Time (years)", ylabel="alpha(t)")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "calibrated_alpha.png", dpi=160)
    plt.close(fig)

    summary: dict[str, float | str | bool] = {
        "data_start": str(yields.index.min().date()),
        "data_end": str(yields.index.max().date()),
        "curve_date": str(curve_date.date()),
        "observations": int(len(yields)),
        "tenors": int(len(yields.columns)),
        "short_rate_proxy": SHORT_RATE_PROXY,
        "historical_mean_reversion": estimates.mean_reversion,
        "historical_long_run_log_rate": estimates.long_run_log_rate,
        "historical_volatility": estimates.volatility,
        "mle_converged": estimates.converged,
        "max_discount_factor_error": float(calibration["absolute_price_error"].max()),
        "max_abs_yield_error_bp": float(calibration["yield_error_basis_points"].abs().max()),
        "minimum_tree_rate": float(calibration["minimum_short_rate"].min()),
        "maximum_tree_rate": float(calibration["maximum_short_rate"].max()),
        "illustrative_5y_into_10y_zcb_call_strike": illustrative_strike,
        "illustrative_5y_into_10y_zcb_call_price": illustrative_option_price,
    }
    (OUTPUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    result = run_analysis()
    print(json.dumps(result, indent=2))
