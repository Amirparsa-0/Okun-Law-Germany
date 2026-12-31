from pathlib import Path
import pandas as pd
import numpy as np
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.tsa.ardl import ardl_select_order
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.stats.stattools import jarque_bera

#01-Setup
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"

paths = {
    "unemp": RAW_DIR / "monthly unemployment rate.csv",
    "gdp": RAW_DIR / "seasonally adjusted GDP.csv",
    "lab": RAW_DIR / "labour-force participation.csv",
}

#02-Load and Inspect
frames = {i: pd.read_csv(j) for i, j in paths.items()}

for i, j in frames.items():
    print(i)
    print(j.head(), j.tail())
    print(j.dtypes)
    print(j.columns.tolist())

frames["unemp"] = frames["unemp"].drop(columns = "TIME PERIOD")
old_col_unemp = frames["unemp"].columns[1]
old_col_gdp = frames["gdp"].columns[1]
old_col_lab = frames["lab"].columns[1]
frames["unemp"] = frames["unemp"].rename(columns={old_col_unemp: "unemp_rate",
                                                  "DATE": "date"})
frames["gdp"] = frames["gdp"].rename(columns={old_col_gdp: "gdp_val",
                                              "observation_date": "date"})
frames["lab"] = frames["lab"].rename(columns={old_col_lab: "lab_rate",
                                              "observation_date" : "date"})
for i, j in frames.items():
     j["date"] = pd.to_datetime(j["date"])
     frames[i] = j.set_index("date")
     

#03-Align and Tansform
#Syncing quarterly GDP(seasonally adjusted) data with monthly unemployment data
frames["unemp"] = frames["unemp"].resample("QS").mean()
print(frames["gdp"].shape[0], frames["unemp"].shape[0])
frames["unemp"] = frames["unemp"].iloc[:-1] #dropped the last row to match the number of observations with GDP growth
print(frames["gdp"].shape[0] == frames["unemp"].shape[0]) 
# print(frames["unemp"].head()) 
# print(frames["gdp"].head()) 

#Calculating GDP growth and unemployment change
frames["gdp"]["gdp_gr"] = np.log(frames["gdp"]/frames["gdp"].shift(1))*100
# print(frames["gdp"].head())
frames["unemp"]["unemp_chg"] = frames["unemp"].diff()
# print(frames["unemp"].head())

#04-Test
#preparing data for stationarity  tests
combined_df = frames["gdp"].join(frames["unemp"])
combined_df = combined_df.dropna()

#4.1-stationarity tests--ADF
adf_gdp = adfuller(combined_df["gdp_gr"])
adf_unemp = adfuller(combined_df["unemp_chg"])
print(f"P-Value for ADF Test Value for GDP Growth is {adf_gdp[1]}")
print(f"P-Value for ADF Test Value for Unemployment Change is {adf_unemp[1]}")
print(adf_gdp[1] < 0.05) #True: H0 is rejected
print(adf_unemp[1] < 0.05) #True: H0 is rejected

#4.2-stationarity tests-KPSS
kpss_gdp = kpss(combined_df["gdp_gr"])
kpss_unemp = kpss(combined_df["unemp_chg"])
print(f"P-Value for KPSS Test Value for GDP Growth is {kpss_gdp[1]}")
print(f"P-Value for KPSS Test Value for Unemployment Change is {kpss_unemp[1]}")
print(kpss_gdp[1] > 0.05) #True: H0 is not rejected
print(kpss_unemp[1] > 0.05) #True: H0 is not rejected

#OLS estimation to extract log-likelihoos, AIC/BIC, rsquared, adjusted r-squared
x = sm.add_constant(combined_df["gdp_gr"]) #our exogenous variable
y = combined_df["unemp_chg"] #our endegenous variable
ols = sm.OLS(y, x).fit()
print(f"Log-Likelihood: {ols.llf:.4f}") #higher is better
print(f"AIC: {ols.aic:.4f}") #lower is better
print(f"BIC: {ols.bic:.4f}") #lower is better
print(f"R^2: {ols.rsquared:.4f}") 
print(f"Adjusted R^2: {ols.rsquared_adj:.4f}")

#Since both R^2 values are low and the AIC/BIC don't mean anything substantial unless compared, we must compute the optimal lag to compare
orders_aic = ardl_select_order(combined_df["unemp_chg"], exog=combined_df["gdp_gr"],
                          maxlag=20, maxorder=20, ic="aic", hold_back=20)

fitted_aic = orders_aic.model.fit()
print(f"AR Lags(Unemployment Change): {fitted_aic.model.ar_lags}")
print(f"DL Lags(GDP Growth): {fitted_aic.model.dl_lags}")
print(fitted_aic.summary())

orders_bic = ardl_select_order(combined_df["unemp_chg"], exog=combined_df["gdp_gr"],
                               maxlag=20, maxorder=20, ic="bic", hold_back=20)

fitted_bic = orders_bic.model.fit()
print(f"AR Lags(Unemployment Change): {fitted_bic.model.ar_lags}")
print(f"DL Lags(GDP Growth): {fitted_bic.model.dl_lags}")
print(fitted_bic.summary())

#BIC and AIC point out different lags and orders; however, Okun's law operates at 1-4 quarters, making ARDL(1, 1) a good specification but it must be verified whether their residuls are white noise or not
#The results now must be validated through ljung-box test

#4.31-Ljung-Box Test BIC(ARDL(1, 1))
lb = acorr_ljungbox(fitted_bic.resid, lags=[11, 24], return_df=True) #max lag for Ljung-Box is min(10, n/5) which is approximatly 11, 24
print(lb)
print(f"LB-BIC(11) p = {lb['lb_pvalue'].iloc[0]:.4f}")
print(f"LB-BIC(24) p = {lb['lb_pvalue'].iloc[1]:.4f}")
#since both p-values are below 0.05, our H0 hypothethis which was : residuals are white noise is rejected

#4.32-Ljung-Box Test AIC(ARDL(11, 5))
lb_aic = acorr_ljungbox(fitted_aic.resid, lags=[11, 24], return_df=True)
print(lb_aic)
print(f"LB-AIC(11) p = {lb_aic['lb_pvalue'].iloc[0]:.4f}")
print(f"LB-AIC(24) p = {lb_aic['lb_pvalue'].iloc[1]:.4f}")
#since both p-values are above  0.05, our H0 hypothethis which was : residuals are white noise is not rejected
#Given the results, I choose ARDL(11, 5), no matter how odd it looks, for my estimation since it is statistically acceptable and there is not theoretical limits to it.

#4.4 Jarque-Bera
resid_aic = fitted_aic.resid.dropna()
print(resid_aic.shape[0]) #confirming the number of residuals
jb = jarque_bera(resid_aic)
print(f"JB statistic: {jb[0]:.4f}")
print(f"JB p-value: {jb[1]:.4f}")
print(f"Skew: {jb[2]:.4f}") #left tail is heavier, demonstrating more large negative residuals
print(f"Excess kurtosis: {jb[3]:.4f}") #since the value is > 0, tails are heavier than normal
#The p-value is < 0.05, meaning H0 hypothetis is rejected; therefore, we basically reject normality of residuals. This; however, does not affect the coefficients
#Given the potential homoskedasticity, p-values must be recomputed.

#4.5 HAC
fit_hac = fitted_aic.model.fit(cov_type="HAC", cov_kwds={"maxlags": 11})
print(fit_hac.summary())
# Newey-West SEs (cov_type="HAC") valid under heteroskedasticity and
# autocorrelation. Coefficients unchanged; significance pattern confirmed
# and strengthened. Robustness check, not a respecification.


