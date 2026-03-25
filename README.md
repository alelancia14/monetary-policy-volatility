# Monetary Policy & Equity Market Volatility: A Sector-Level Analysis

## Overview

This project estimates the impact of Federal Reserve interest rate decisions on S&P 500 sector-level volatility using GARCH and VAR models. The analysis covers 11 GICS sectors from 2018–2025 and finds that monetary policy significantly predicts volatility in rate-sensitive sectors (Real Estate, Financials, Utilities) but not in defensive sectors (Consumer Staples, Industrials), with transmission occurring primarily through market uncertainty and credit conditions rather than direct rate channels.

## Key Findings

**1. Volatility Clustering Justifies Conditional Modeling**
All 11 sectors exhibit significant excess kurtosis (7.3–17.5) and negative skewness, with Jarque-Bera tests rejecting normality at all conventional levels. GARCH(1,1) persistence parameters (α + β) range from 0.94 to 0.98, confirming that volatility shocks persist for weeks before dissipating. GJR-GARCH improves fit for most sectors, indicating that negative return shocks amplify volatility more than positive shocks of equal magnitude.

**2. Fed Funds Rate Granger-Causes Volatility in Rate-Sensitive Sectors**
Granger causality tests reject the null of no predictive power at the 5% level for 6 of 11 sectors: Real Estate (p ≈ 0), Health Care (p < 0.001), Utilities (p < 0.001), Financials (p = 0.014), Consumer Discretionary (p = 0.025), and Energy (p < 0.001). The effect is not significant for Consumer Staples, Industrials, Materials, or Communication Services.

**3. Transmission Is Primarily Indirect**
Forecast error variance decomposition reveals that the direct contribution of Fed Funds rate changes to sector volatility is small (0.1–3.0% at the 30-day horizon). The VIX accounts for 24–46% of forecast error variance across sectors, suggesting that monetary policy influences equity volatility primarily through its effect on broad market uncertainty and risk premia rather than through a direct rate channel.

**4. Real Estate Is the Most Rate-Sensitive Sector**
Real Estate stands out with the strongest Granger causality result (p < 1e-13), the highest direct Fed Funds FEVD contribution (3.0%), and the most negative return skewness (-1.04). This is consistent with the mechanical sensitivity of REIT valuations to discount rate changes.

## Methodology

| Stage | Method | Purpose |
|-------|--------|---------|
| Volatility Measurement | GARCH(1,1) and GJR-GARCH(1,1,1) | Extract time-varying conditional volatility for each sector |
| Stationarity | Augmented Dickey-Fuller tests | Ensure all VAR inputs are stationary (first-differenced where needed) |
| Lag Selection | AIC/BIC information criteria | Determine optimal VAR lag order |
| Causal Inference | Granger causality tests | Test whether Fed Funds rate changes predict sector volatility |
| Dynamic Effects | Impulse Response Functions | Trace the time path of volatility response to a rate shock |
| Importance | Forecast Error Variance Decomposition | Quantify the share of volatility explained by each macro driver |

## Data Sources

- **Federal Funds Rate**: FRED (series DFF), daily effective rate
- **Sector ETFs**: Yahoo Finance, S&P 500 SPDR sector ETFs (XLF, XLK, XLE, XLV, XLY, XLP, XLI, XLB, XLRE, XLC, XLU)
- **Control Variables**: FRED — CBOE VIX (VIXCLS), 10-Year Treasury yield (DGS10), ICE BofA corporate credit spread (BAMLC0A0CM)
- **Sample Period**: 2018–2025 (1,934 trading days after inner join across all series)

## Project Structure

```
monetary-policy-volatility/
├── data/
│   ├── raw/                    # Downloaded source files (gitignored)
│   └── processed/              # sector_prices.csv, sector_returns.csv,
│                               # merged_dataset.csv, conditional_volatility.csv
├── notebooks/
│   ├── 01_data_collection.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_volatility_modeling.ipynb
│   ├── 04_var_analysis.ipynb
│   └── 05_results_visualization.ipynb
├── src/
│   ├── __init__.py
│   ├── data_utils.py           # FRED + yfinance download helpers
│   ├── volatility.py           # GARCH / GJR-GARCH wrappers
│   └── var_model.py            # VAR, IRF, FEVD utilities
├── output/
│   ├── figures/                # 13 publication-ready PNGs
│   └── tables/                 # CSV tables (summary stats, GARCH params, etc.)
├── docs/
│   └── executive_summary.md
├── run_data_collection.py      # Step 1: download and save all data
├── run_eda.py                  # Step 2: EDA figures and summary statistics
├── run_volatility.py           # Step 3: GARCH / GJR-GARCH estimation
├── run_var.py                  # Step 4: VAR, Granger, IRFs, FEVD
├── requirements.txt
└── README.md
```

## Setup

```bash
# Clone and install dependencies
pip install -r requirements.txt

# Run the full pipeline in order
python run_data_collection.py
python run_eda.py
python run_volatility.py
python run_var.py
```

> **Note:** `pandas-datareader` 0.10.0 is incompatible with pandas 3.x. The scripts use direct FRED CSV downloads instead. `yfinance` 1.x serves adjusted prices under `"Close"` (not `"Adj Close"`). Both are handled automatically.

## Output Files

| File | Description |
|------|-------------|
| `output/tables/summary_statistics.csv` | Mean, std, skewness, kurtosis, JB p-value per sector |
| `output/tables/garch_parameters.csv` | GARCH(1,1) ω, α, β, persistence, AIC, BIC |
| `output/tables/gjr_garch_parameters.csv` | GJR-GARCH ω, α, γ, β, AIC, BIC |
| `output/tables/model_comparison.csv` | AIC/BIC preference: GARCH vs GJR per sector |
| `output/tables/adf_tests.csv` | ADF statistics and stationarity decisions |
| `output/tables/granger_causality.csv` | Fed Funds → sector vol Granger p-values |
| `output/tables/irf_summary.csv` | Peak response, peak day, cumulative IRF at 10d and 30d |
| `output/tables/fevd_30day.csv` | 30-day FEVD shares by variable for each sector |

## Reproducing the Analysis
```bash
git clone https://github.com/alelancia14/monetary-policy-volatility.git
cd monetary-policy-volatility
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

python run_data_collection.py
python run_eda.py
python run_volatility.py
python run_var.py
```

## Limitations and Extensions

- **Sample window**: The inner join across all 11 sector ETFs constrains the sample to 2018–present due to the late launch of XLRE (2015) and XLC (2018). Dropping these two ETFs would extend coverage to 2000 and capture additional rate cycles.
- **Monetary policy surprises**: The analysis uses the effective Fed Funds rate level rather than the surprise component of FOMC decisions. Incorporating high-frequency monetary policy surprises (e.g., Gürkaynak, Sack & Swanson 2005) would sharpen identification.
- **Cholesky ordering**: IRF identification relies on a recursive Cholesky decomposition with the Fed Funds rate ordered first. Alternative identification strategies (sign restrictions, external instruments) could be explored.
- **Asymmetric responses**: The linear VAR does not distinguish between tightening and easing shocks. A threshold VAR or regime-switching model could capture asymmetric transmission.

## Tools

Python 3.x | pandas | NumPy | statsmodels | arch | yfinance | matplotlib | seaborn | scipy

## Author

Alessandro Lancia
MS Economics (Data Science), Northeastern University
[GitHub](https://github.com/alelancia14) | alelancia040@gmail.com
