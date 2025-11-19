import pandas as pd
import numpy as np


def prepare_time_series(df, date_col='Date', value_col='Index Value'):
    ts = df[[date_col, value_col]].copy()
    ts = ts.set_index(date_col).asfreq('D')
    # keep original values, missing days will be NaN
    return ts


def impute_missing(ts, method='linear'):
    if method == 'linear':
        return ts.interpolate(method='time')
    elif method == 'ffill':
        return ts.fillna(method='ffill')
    else:
        return ts.fillna(ts.mean())


def create_window_features(series, lags=7):
    df = pd.DataFrame(series.copy())
    for i in range(1, lags+1):
        df[f'lag_{i}'] = df['Index Value'].shift(i)
    df = df.dropna()
    return df