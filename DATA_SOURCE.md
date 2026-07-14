# Data source and permitted use

## Source

The dataset contains daily Canadian zero-coupon government yield curves with
120 constant maturities from 0.25 to 30.00 years. The structure, units, and
series names correspond to the Bank of Canada zero-coupon yield-curve data:

- Bank of Canada, **Yield curves for zero-coupon bonds**:
  https://www.bankofcanada.ca/rates/interest-rates/bond-yield-curves/
- Bolder, Johnson, and Metzler (2004), **An Empirical Analysis of the Canadian
  Term Structure of Zero-Coupon Interest Rates**:
  https://doi.org/10.34989/swp-2004-48

The local course file was renamed from `CAD2000_2020Yield.csv` to
`CAD2000_2015Yield.csv` because direct inspection shows that its observations
run from 2000-01-04 through 2015-12-31. No yield observations were changed.
The fully empty trailing column in the source CSV is dropped by the loader.

## Units and transformation

Rates are decimal yields: `0.05` means 5%. Consistent with the Bank of Canada
methodology paper, this project treats the supplied zero yields as continuously
compounded and calculates discount factors as

`P(0,T) = exp(-z(0,T) * T)`.

## Attribution and license boundary

The MIT license in this repository applies to the original source code, tests,
and documentation. The data remain subject to the Bank of Canada terms of use:

https://www.bankofcanada.ca/terms/

The Bank of Canada is attributed as the data source, and the filename change
and removal of an empty column are disclosed here. No Bank of Canada logo or
wordmark is included.
