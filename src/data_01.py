from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller, kpss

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
#Syncing quarterly GDP data with monthly unemployment data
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


