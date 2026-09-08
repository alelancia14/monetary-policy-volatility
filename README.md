# Monetary Policy & Equity Market Volatility

I built this project to answer a practical question: **when Federal Reserve policy changes, do some parts of the stock market become more volatile than others?**

Instead of looking only at the S&P 500 as a whole, I analyzed all 11 major S&P 500 sectors from 2018 through 2025. The goal was to measure volatility more realistically, test whether changes in the Federal Funds Rate help predict sector-level volatility, and then see how important that relationship is compared with broader market-risk variables such as the VIX and credit spreads.

What interested me most here was not just whether a p-value was significant, but whether the result actually made economic sense once I compared sectors and transmission channels.

## What I did

The analysis has two main parts.

First, I estimated **GARCH(1,1)** and **GJR-GARCH(1,1,1)** models for each sector. This gives a time-varying measure of volatility and allows negative market shocks to have a different effect from positive shocks.

Second, I combined sector volatility with the Federal Funds Rate, VIX, 10-Year Treasury yield, and corporate credit spreads in **Vector Autoregression (VAR)** models. I then used:

- **Granger-causality tests** to check whether Fed Funds changes contain predictive information for future sector volatility;
- **Impulse Response Functions (IRFs)** to trace how volatility responds over time after a rate shock;
- **Forecast Error Variance Decomposition (FEVD)** to compare how much of sector volatility is associated with the different macro and market-risk variables.

This is a predictive time-series analysis. I do **not** interpret Granger causality as clean causal identification of monetary-policy shocks.

## What I found

The relationship is not the same across sectors.

Fed Funds changes show statistically significant predictive relationships with volatility in several sectors, including **Real Estate, Financials, Utilities, Health Care, Consumer Discretionary, and Energy**. Real Estate stands out as the strongest result.

At the same time, the Fed Funds Rate itself explains only a relatively small share of forecast-error variance in sector volatility. The **VIX explains much more**, which suggests that the broader market-risk environment is more important than a simple direct rate channel.

The volatility models also show strong persistence across sectors, and GJR-GARCH generally captures the fact that negative return shocks tend to increase volatility more than positive shocks of the same size.

## Start here: where to see the outputs

If you only want the finished results, these are the best places to look:

- **[Executive summary](docs/executive_summary.md)** — short non-code explanation of the question, method, findings, and limitations.
- **[Fed Funds → volatility IRFs](output/figures/11_irf_fed_to_vol.png)** — shows the dynamic volatility response after a Fed Funds innovation.
- **[IRF comparison](output/figures/12_irf_comparison.png)** — compares responses across sectors.
- **[FEVD chart](output/figures/13_fevd.png)** — compares how much different variables contribute to volatility forecast errors.
- **[Conditional volatility](output/figures/08_conditional_volatility.png)** — estimated volatility through time for the sectors.
- **[Granger-causality results](output/tables/granger_causality.csv)** — predictive significance by sector.
- **[IRF summary](output/tables/irf_summary.csv)** — peak responses and cumulative effects.
- **[30-day FEVD results](output/tables/fevd_30day.csv)** — variance-decomposition shares by sector and variable.
- **[GARCH parameters](output/tables/garch_parameters.csv)** and **[GJR-GARCH parameters](output/tables/gjr_garch_parameters.csv)** — volatility-model estimates.

### Example output

![Fed Funds to sector volatility impulse responses](output/figures/11_irf_fed_to_vol.png)

## Skills demonstrated

**Time-series econometrics · market risk · GARCH / GJR-GARCH · VAR · impulse responses · Python · financial data analysis**

## Data

- **Federal Funds Rate:** FRED, DFF
- **Sector ETFs:** Yahoo Finance, S&P 500 SPDR sector ETFs
- **VIX:** FRED, VIXCLS
- **10-Year Treasury yield:** FRED, DGS10
- **Corporate credit spread:** FRED, BAMLC0A0CM
- **Sample:** 2018–2025, 1,934 trading days after merging the series

## Project structure

```text
monetary-policy-volatility/
├── notebooks/                  # exploratory and modeling notebooks
├── src/                        # reusable data, GARCH, and VAR functions
├── output/
│   ├── figures/                # final charts
│   └── tables/                 # model and test results
├── docs/
│   └── executive_summary.md    # non-technical summary
├── run_data_collection.py
├── run_eda.py
├── run_volatility.py
├── run_var.py
└── requirements.txt
```

## Reproducing the analysis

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

## Limitations

The biggest limitation is identification. The project uses changes in the effective Federal Funds Rate rather than high-frequency monetary-policy surprises, so the results should be read as **predictive relationships**, not as definitive causal effects of unexpected Fed decisions.

The sample also begins in 2018 because the full 11-sector ETF set limits the common data window. The VAR identification depends on a recursive Cholesky ordering, and the model is linear, so it does not separately estimate tightening versus easing regimes.

## Other projects

- **[Credit Model Validation — Mini MRM Pack](https://github.com/alelancia14/mini-mrm-credit-validation-pack)** — credit risk, validation metrics, model governance, and SQL/Python reproducibility.
- **[COVID-19 Lockdowns and Air Quality](https://github.com/alelancia14/lockdown-air-quality)** — causal inference, event studies, and robustness checks.
- **[Money Supply, Bitcoin & Gold](https://github.com/alelancia14/btc-gold-liquidity-study)** — regime-split VARs and robustness testing around a null result.

## About me

I’m **Alessandro Lancia**, an MS Economics (Data Science) student at Northeastern University. My interests sit at the intersection of finance, risk, and applied econometrics — especially problems where model output has to be interpreted carefully rather than taken at face value.

[GitHub profile](https://github.com/alelancia14)
