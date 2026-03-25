# Executive Summary: Monetary Policy & Equity Market Volatility

## Research Question

How do Federal Reserve interest rate decisions affect volatility across different sectors of the S&P 500, and through what channels does this transmission occur?

## Motivation

Understanding how monetary policy transmits to equity market volatility has direct applications in risk management, portfolio construction, and regulatory analysis. While aggregate market responses to Fed decisions are well-documented, sector-level heterogeneity in volatility transmission remains less explored. This analysis addresses that gap using daily data on 11 S&P 500 sectors from 2018 to 2025.

## Approach

The analysis proceeds in four stages:

First, daily log returns are computed for 11 S&P 500 sector ETFs and merged with the effective Federal Funds rate, VIX, 10-Year Treasury yield, and corporate credit spreads. The merged dataset contains 1,934 trading days.

Second, GARCH(1,1) and GJR-GARCH(1,1,1) models are estimated for each sector to extract conditional volatility — a time-varying measure of risk that accounts for the well-documented clustering of volatile periods. Model selection between symmetric and asymmetric specifications is conducted via BIC.

Third, Vector Autoregressions (VARs) are estimated for each sector, treating the change in conditional volatility, change in the Fed Funds rate, and changes in control variables as an interdependent system. All series are first-differenced to ensure stationarity, verified by Augmented Dickey-Fuller tests.

Fourth, Granger causality tests, impulse response functions, and forecast error variance decompositions are computed to characterize the strength, dynamics, and relative importance of the monetary policy channel.

## Principal Findings

**Monetary policy has statistically significant predictive power for volatility in rate-sensitive sectors.** Granger causality tests reject the null at the 5% level for 6 of 11 sectors, with Real Estate showing the strongest result (p < 1e-13) followed by Health Care and Utilities. Defensive sectors such as Consumer Staples and Industrials show no significant relationship.

**The transmission channel is primarily indirect.** The direct contribution of Fed Funds rate innovations to sector volatility forecast error is small (0.1–3.0%). However, the VIX — which captures broad market uncertainty influenced by monetary policy expectations — explains 24–46% of sector volatility variation. This suggests that the Fed affects equity volatility mainly by shifting the overall risk environment rather than through sector-specific rate exposure.

**Sectors differ meaningfully in their sensitivity.** Real Estate, Financials, and Utilities are the most responsive to monetary policy shocks, consistent with their direct exposure to interest rate levels through REIT valuations, net interest margins, and regulated return structures. Technology and Consumer Discretionary show moderate sensitivity, while Consumer Staples and Materials are largely insulated.

**Volatility exhibits strong persistence with asymmetric responses.** GARCH persistence parameters range from 0.94 to 0.98, and GJR-GARCH models reveal that negative return shocks amplify volatility more than positive shocks across most sectors, consistent with the leverage effect documented in the finance literature.

## Implications

For portfolio risk management, these findings suggest that rate-sensitive sectors warrant closer monitoring during FOMC cycles, and that the VIX serves as a more informative real-time signal of monetary policy transmission than the rate itself. For economic consulting applications, the sector-level heterogeneity demonstrated here illustrates the importance of disaggregated analysis — aggregate market-level studies would mask the differential impact across industries.

## Limitations

The analysis uses the effective Fed Funds rate rather than high-frequency monetary policy surprises, which would provide cleaner identification of causal effects. The sample is constrained to 2018–2025 by data availability for newer sector ETFs. The Cholesky identification scheme in the VAR assumes a recursive ordering that may not capture all contemporaneous interactions.
