"""Build the reader-facing notebook from reviewable source cells."""

from pathlib import Path

import nbformat as nbf


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_DIR = ROOT / "notebooks"
NOTEBOOK_PATH = NOTEBOOK_DIR / "bk_full_calibration.ipynb"


def build() -> Path:
    NOTEBOOK_DIR.mkdir(exist_ok=True)
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    nb.metadata["language_info"] = {"name": "python", "version": "3"}
    nb.cells = [
        nbf.v4.new_markdown_cell(
            "# Full Black–Karasinski Calibration on Canadian Yield Curves\n\n"
            "## tl;dr\n\n"
            "This notebook estimates mean reversion and volatility from the historical "
            "3-month log-yield proxy, builds a recombining Black–Karasinski trinomial tree, "
            "and calibrates its deterministic shift to the 2015-12-31 zero-coupon curve. "
            "The curve is fitted by construction; the economically important limitation is "
            "that no option-implied volatility data are available, so `a` and `sigma` are "
            "historical rather than risk-neutral market calibrations."
        ),
        nbf.v4.new_markdown_cell(
            "## Context & Methods\n\n"
            "The BK model keeps short rates positive by modeling the logarithm of the short "
            "rate. We decompose `log(r_t) = alpha(t) + x_t`, with `x_t` a zero-mean OU "
            "process. A moment-matched recombining tree evolves `x_t`; one `alpha` per "
            "quarter is solved from Arrow–Debreu state prices.\n\n"
            "### Key assumptions\n\n"
            "- The 3-month zero yield proxies the unobservable instantaneous short rate.\n"
            "- Historical OU estimates proxy risk-neutral `a` and `sigma`.\n"
            "- Supplied yields are continuously compounded decimals.\n"
            "- The last available curve, 2015-12-31, is the calibration curve."
        ),
        nbf.v4.new_code_cell(
            "from pathlib import Path\n"
            "import sys\n"
            "import matplotlib.pyplot as plt\n"
            "import numpy as np\n"
            "import pandas as pd\n\n"
            "ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\n"
            "sys.path.insert(0, str(ROOT))\n"
            "from src.black_karasinski import (\n"
            "    BlackKarasinskiTree, estimate_ou_mle, load_yield_curve_data, tenor_to_years\n"
            ")\n\n"
            "DATA_PATH = ROOT / 'data' / 'CAD2000_2015Yield.csv'\n"
            "TREE_DT = 0.25\n"
            "SHORT_RATE_PROXY = 'ZC025YR'"
        ),
        nbf.v4.new_markdown_cell("## Data\n\n### 1. Load and validate the yield panel"),
        nbf.v4.new_code_cell(
            "yields = load_yield_curve_data(DATA_PATH)\n"
            "maturities = np.array([tenor_to_years(c) for c in yields.columns])\n"
            "data_summary = pd.Series({\n"
            "    'Rows': len(yields), 'Tenors': len(yields.columns),\n"
            "    'Start': yields.index.min().date(), 'End': yields.index.max().date(),\n"
            "    'Minimum yield': yields.min().min(), 'Maximum yield': yields.max().max(),\n"
            "})\n"
            "data_summary"
        ),
        nbf.v4.new_code_cell(
            "fig, ax = plt.subplots(figsize=(10, 5))\n"
            "for tenor in ['ZC025YR', 'ZC100YR', 'ZC500YR', 'ZC1000YR', 'ZC3000YR']:\n"
            "    ax.plot(yields.index, yields[tenor] * 100, label=f'{tenor_to_years(tenor):g}Y')\n"
            "ax.set(title='Canadian zero-coupon yields, 2000–2015', xlabel='Date', ylabel='Yield (%)')\n"
            "ax.legend(title='Maturity')\n"
            "plt.show()"
        ),
        nbf.v4.new_markdown_cell("## Results\n\n### 2. Estimate historical OU parameters"),
        nbf.v4.new_code_cell(
            "log_proxy = np.log(yields[SHORT_RATE_PROXY])\n"
            "ou = estimate_ou_mle(log_proxy, yields.index)\n"
            "pd.Series({\n"
            "    'Mean reversion a (annual)': ou.mean_reversion,\n"
            "    'Long-run log rate': ou.long_run_log_rate,\n"
            "    'Volatility sigma (annual)': ou.volatility,\n"
            "    'Log likelihood': ou.log_likelihood,\n"
            "    'Converged': ou.converged,\n"
            "})"
        ),
        nbf.v4.new_markdown_cell("### 3. Calibrate the BK tree to the latest curve"),
        nbf.v4.new_code_cell(
            "curve_date = yields.index[-1]\n"
            "market_yields = yields.iloc[-1].to_numpy()\n"
            "market_discounts = np.exp(-market_yields * maturities)\n"
            "tree = BlackKarasinskiTree(ou.mean_reversion, ou.volatility, dt=TREE_DT)\n"
            "fit = tree.calibrate(market_discounts)\n"
            "fit['market_zero_yield'] = market_yields\n"
            "fit['model_zero_yield'] = -np.log(fit['model_discount_factor']) / maturities\n"
            "fit['yield_error_bp'] = 10_000 * (fit['model_zero_yield'] - fit['market_zero_yield'])\n"
            "fit[['maturity_years', 'market_zero_yield', 'model_zero_yield', 'yield_error_bp']].head()"
        ),
        nbf.v4.new_code_cell(
            "pd.Series({\n"
            "    'Maximum discount-factor error': fit['absolute_price_error'].max(),\n"
            "    'Maximum absolute yield error (bp)': fit['yield_error_bp'].abs().max(),\n"
            "    'Minimum tree short rate': fit['minimum_short_rate'].min(),\n"
            "    'Maximum tree short rate': fit['maximum_short_rate'].max(),\n"
            "    'Maximum transition probability sum error': max(\n"
            "        abs(sum(p for _, p in tree.transition(j)) - 1)\n"
            "        for layer in tree.state_prices[:-1] for j in layer\n"
            "    ),\n"
            "})"
        ),
        nbf.v4.new_code_cell(
            "fig, ax = plt.subplots(figsize=(10, 5))\n"
            "ax.plot(maturities, market_yields * 100, lw=2.5, label='Market curve')\n"
            "ax.scatter(maturities, fit['model_zero_yield'] * 100, s=14, label='BK tree fit')\n"
            "ax.set(title=f'BK fit on {curve_date.date()}', xlabel='Maturity (years)', "
            "ylabel='Continuously compounded zero yield (%)')\n"
            "ax.legend()\n"
            "plt.show()"
        ),
        nbf.v4.new_code_cell(
            "fig, ax = plt.subplots(figsize=(10, 5))\n"
            "ax.plot(fit['maturity_years'], fit['alpha'], color='tab:purple')\n"
            "ax.set(title='Calibrated deterministic BK shift', xlabel='Time (years)', ylabel='alpha(t)')\n"
            "plt.show()"
        ),
        nbf.v4.new_markdown_cell("### 4. Demonstrate backward-induction pricing"),
        nbf.v4.new_code_cell(
            "expiry_step, maturity_step = int(5 / TREE_DT), int(10 / TREE_DT)\n"
            "forward_zcb = market_discounts[maturity_step - 1] / market_discounts[expiry_step - 1]\n"
            "call_price = tree.european_zero_bond_call(expiry_step, maturity_step, strike=forward_zcb)\n"
            "pd.Series({\n"
            "    'Expiry (years)': 5.0, 'Underlying ZCB maturity (years)': 10.0,\n"
            "    'Illustrative strike': forward_zcb, 'Model call price': call_price,\n"
            "})"
        ),
        nbf.v4.new_markdown_cell(
            "## Takeaways\n\n"
            "- The implementation uses a single mean-reverting short-rate factor instead of "
            "120 unrelated tenor regressions.\n"
            "- Sequential Arrow–Debreu calibration reproduces the selected initial curve, "
            "while all modeled short rates remain positive.\n"
            "- The tree supports backward-induction pricing, demonstrated with a zero-bond option.\n"
            "- Exact curve fit is not evidence that `a` and `sigma` are market-calibrated. "
            "Production use requires liquid option-volatility instruments and stronger diagnostics."
        ),
    ]
    nbf.write(nb, NOTEBOOK_PATH)
    return NOTEBOOK_PATH


if __name__ == "__main__":
    print(build())
