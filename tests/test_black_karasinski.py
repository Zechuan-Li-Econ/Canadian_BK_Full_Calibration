from pathlib import Path

import numpy as np

from src.black_karasinski import BlackKarasinskiTree, estimate_ou_mle, load_yield_curve_data, tenor_to_years


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "CAD2000_2015Yield.csv"


def calibrated_tree():
    yields = load_yield_curve_data(DATA_PATH)
    estimates = estimate_ou_mle(np.log(yields["ZC025YR"]), yields.index)
    maturities = np.array([tenor_to_years(column) for column in yields.columns])
    discounts = np.exp(-yields.iloc[-1].to_numpy() * maturities)
    tree = BlackKarasinskiTree(estimates.mean_reversion, estimates.volatility, dt=0.25)
    fit = tree.calibrate(discounts)
    return yields, estimates, tree, fit


def test_data_contract():
    yields = load_yield_curve_data(DATA_PATH)
    assert yields.shape == (3970, 120)
    assert str(yields.index.min().date()) == "2000-01-04"
    assert str(yields.index.max().date()) == "2015-12-31"
    assert float(yields.min().min()) > 0


def test_historical_mle_is_finite_and_converged():
    yields = load_yield_curve_data(DATA_PATH)
    estimates = estimate_ou_mle(np.log(yields["ZC025YR"]), yields.index)
    assert estimates.converged
    assert 0 < estimates.mean_reversion < 5
    assert 0 < estimates.volatility < 5
    assert np.isfinite(estimates.log_likelihood)


def test_transition_probabilities_are_valid():
    tree = BlackKarasinskiTree(mean_reversion=0.2, volatility=0.4, dt=0.25)
    for node in range(-100, 101):
        probabilities = np.array([probability for _, probability in tree.transition(node)])
        assert np.all(probabilities >= 0)
        assert abs(probabilities.sum() - 1.0) < 1e-14


def test_tree_reprices_market_curve_and_keeps_rates_positive():
    _, _, _, fit = calibrated_tree()
    assert fit["absolute_price_error"].max() < 1e-12
    assert fit["minimum_short_rate"].min() > 0
    assert np.isfinite(fit.select_dtypes(include=["number"])).all().all()


def test_zero_bond_option_price_is_bounded():
    _, _, tree, _ = calibrated_tree()
    call_price = tree.european_zero_bond_call(expiry_step=20, maturity_step=40, strike=0.90)
    underlying_price = tree.market_discount_factors[39]
    assert 0 <= call_price <= underlying_price
