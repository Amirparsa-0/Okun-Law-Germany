from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.tsa.ardl import ardl_select_order
from statsmodels.stats.diagnostic import acorr_breusch_godfrey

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

#stationarity tests--ADF
adf_gdp = adfuller(combined_df["gdp_gr"])
adf_unemp = adfuller(combined_df["unemp_chg"])
print(f"P-Value for ADF Test Value for GDP Growth is {adf_gdp[1]}")
print(f"P-Value for ADF Test Value for Unemployment Change is {adf_unemp[1]}")
print(adf_gdp[1] < 0.05) #True: H0 is rejected
print(adf_unemp[1] < 0.05) #True: H0 is rejected

#stationary tests-KPSS
kpss_gdp = kpss(combined_df["gdp_gr"])
kpss_unemp = kpss(combined_df["unemp_chg"])
print(f"P-Value for KPSS Test Value for GDP Growth is {kpss_gdp[1]}")
print(f"P-Value for KPSS Test Value for Unemployment Change is {kpss_unemp[1]}")
print(kpss_gdp[1] > 0.05) #True: H0 is not rejected
print(kpss_unemp[1] > 0.05) #True: H0 is not rejected

#ols estimation to extract log-likelihoos, AIC/BIC, rsquared, adjusted r-squared
x = sm.add_constant(combined_df["gdp_gr"]) #our exogenous variable
y = combined_df["unemp_chg"] #our endegenous variable
ols = sm.OLS(y, x).fit()
print(f"Log-Likelihood: {ols.llf:.4f}") #higher is better
print(f"AIC: {ols.aic:.4f}") #lower is better
print(f"BIC: {ols.bic:.4f}") #lower is better
print(f"R^2: {ols.rsquared:.4f}") 
print(f"Adjusted R^2: {ols.rsquared_adj:.4f}")

#Since both R^2 values are low anf the AIC/BIC don't mean anything substantial unless compared, we must compute the optimal lag to compare
orders_aic = ardl_select_order(combined_df["unemp_chg"], exog=combined_df["gdp_gr"],
                          maxlag=20, maxorder=20, ic="aic")

fitted_aic = orders_aic.model.fit()
print(f"AR Lags(Unemployment Change): {fitted_aic.model.ar_lags}")
print(f"DL Lags(GDP Growth): {fitted_aic.model.dl_lags}")
print(fitted_aic.summary())

#Since the aic model introduced 11 lags and started from 1994, i'll cut 11 observations from the bic as well
orders_bic = ardl_select_order(combined_df["unemp_chg"].iloc[10:], exog=combined_df["gdp_gr"].iloc[10:],
                               maxlag=20, maxorder=20, ic="bic")

fitted_bic = orders_bic.model.fit()
print(f"AR Lags(Unemployment Change): {fitted_bic.model.ar_lags}")
print(f"DL Lags(GDP Growth): {fitted_bic.model.dl_lags}")
print(fitted_bic.summary())

aic_scores = pd.to_numeric(orders_aic.aic, errors="coerce").dropna()
top_aic = aic_scores.sort_values().head(10)
print(top_aic)

# lb_aic = fitted_aic.test_serial_correlation(lags=4, model_df=11)
# print(lb_aic)


# #since results for ardl(11, 5 using aic method) and ardl(1, 1 using bic method) were contradictory, I'll do a Godfrey test.
# #Godfrey test requires an ols-like series so i have to refit again.

# df_copy = combined_df.copy()
# df_copy["unemp_shift_1"] = df_copy["unemp_chg"].shift(1)
# df_copy["gdp_shift_1"] = df_copy["gdp_gr"].shift(1)
# df_copy = df_copy.dropna()
# ols_lag_1 = sm.OLS(df_copy["unemp_shift_1"], df_copy["gdp_shift_1"]).fit()
# breush_godfrey_1 = acorr_breusch_godfrey(ols_lag_1, nlags=4,
#                                          result_object=True) #since data is quarterly, i used 4 lags
# print(breush_godfrey_1)
# #p values fall below 0.05 therefore, we reject H0 meaning hour residuals are autocorrelated