import numpy as np, pandas as pd
ENG_COLS = ["Rain_x_Temp", "Rain_x_Irr", "Temp_x_Irr", "Fert_x_Irr", "Rain_sq", "Temp_sq"]
def fe_yield(X):
    X = X.copy()
    X["Rain_x_Temp"] = X["Rainfall_mm"] * X["Temperature_Celsius"]
    X["Rain_x_Irr"] = X["Rainfall_mm"] * X["Irrigation_Used"]
    X["Temp_x_Irr"] = X["Temperature_Celsius"] * X["Irrigation_Used"]
    X["Fert_x_Irr"] = X["Fertilizer_Used"] * X["Irrigation_Used"]
    X["Rain_sq"] = X["Rainfall_mm"] ** 2
    X["Temp_sq"] = X["Temperature_Celsius"] ** 2
    return X
