# SpotV2Net: BTC, ETH, and SOL data preparation and volatility

> EN: Data preparation and volatility exploration for BTC, ETH and SOL at 1-minute and 1-second frequency; includes the full pre-experimental volatility study (113M prices, GARCH persistence, structural breaks).

This repository covers the 2025 stage of the volatility research: loading and preparing series by asset, initial Fourier estimates of spot volatility, and wavelet-based variants. It also contains the pre-experimental volatility analysis that informed subsequent experiments.

**Question:** Which representation of intraday cryptoasset volatility is suitable as an input to a spot volatility forecasting network?

## Key result: baseline BTCUSDT volatility at 1 s ([`docs/volatilidad_base/`](docs/volatilidad_base/README.md))

| Horizon | Zero returns | Excess kurtosis | Median GARCH ρ | Residual ACF(1) |
|---:|---:|---:|---:|---:|
| 1 s | 45.3% | 726.8 | 0.99966 | 0.120 |
| 10 s | 18.4% | 98.6 | ≈ 1 | 0.097 |
| 15 s | 14.0% | 94.7 | ≈ 1 | 0.079 |

- The volatility signature ratio (1 s RV / 15 s RV) is 0.72: market microstructure noise biases the 1-second measurement.
- Gaussian GARCH achieved lower QLIKE than GARCH-t and GJR-t in all eight diagnostic months.
- The analysis proposes 27 variance regimes, 16 of which are robust to changes in the penalty. The variance stability rejection rate rises from 1.1% to 37.9% as the window expands from 7 to 90 days.

**Stack:** Python · pandas · NumPy · PyArrow · arch · statsmodels · Matplotlib

## Workflow

| Date (revision) | Stage |
|---|---|
| Aug 2025 | `SpotV2Net_1m_.ipynb` (`SV2N_min_g` branch): load 1-minute BTC, ETH, and SOL series |
| Sep–Oct 2025 | Fourier estimator (Mancino–Mariotti–Toscano) and 1-second variants, continued in [fourier](https://github.com/Miguithub/fourier) |
| Jan 2026 | `log_vol_wlt` and `FV2` branches: lagged wavelet volatility proxy at 10 and 15 s (`shift(1)`) and Fourier volatility by frequency level, continued in [Wavelets](https://github.com/Miguithub/Wavelets) |
| Dec 1, 2026 | Baseline volatility analysis on 113 million prices (Apr 2023 → Oct 2026) |

## Repository structure

| File | Purpose |
|---|---|
| `SpotV2Net_1m_.ipynb` | Load and prepare series by asset (available on `main` and `SP2N_min_g0`) |
| `docs/volatilidad_base/` | Copy of the pre-experimental analysis (canonical version in [fourier](https://github.com/Miguithub/fourier/tree/main/docs/volatilidad_base)) |

## Branches

| Branch | Contents |
|---|---|
| `main` | This overview, the 1-minute data preparation notebook, and the baseline volatility analysis |
| `SP2N_min_g0` | 1-minute data preparation notebook |
| `SV2N_min_g` | Original notebook (Aug 2025) |
| `log_vol_wlt` | Lagged wavelet volatility proxy at 10 and 15 s |
| `FV2` | Fourier volatility across aggregated frequency levels |

## Reproduction

1. Open the notebook from the selected branch in Colab. It mounts Drive at `/content/drive`. Adjust the paths for `1mbtc.parquet`, `1meth.parquet`, and `1msol.parquet`.
2. `pip install -r requirements.txt`.
3. Verify the schema, sampling frequency, and chronological order before running the preparation blocks. The repository documents the GARCH results separately under `docs/volatilidad_base/`.
