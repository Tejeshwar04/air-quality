import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from sklearn.ensemble import GradientBoostingRegressor
from joblib import dump, load
from .utils import rmse, mape


class HybridForecaster:
    """Hybrid forecaster: ARIMA for linear temporal structure 
    and a tree model on residuals."""

    def __init__(self, arima_order=(1, 1, 1), lags=7):
        self.arima_order = arima_order
        self.lags = lags
        self.arima_model = None
        self.resid_model = GradientBoostingRegressor(
            n_estimators=100, random_state=42
        )

    def fit(self, train_series):
        """Fit ARIMA and the residual model."""
        
        # Fit ARIMA model
        self.arima_model = ARIMA(train_series, order=self.arima_order).fit()
        arima_fitted = self.arima_model.fittedvalues

        # Compute residuals aligned with train index
        resid = train_series.loc[arima_fitted.index] - arima_fitted

        # Build window features for residual model
        df = pd.DataFrame({"resid": resid})
        for i in range(1, self.lags + 1):
            df[f"lag_{i}"] = train_series.shift(i)

        df = df.dropna()

        X = df[[f"lag_{i}" for i in range(1, self.lags + 1)]].values
        y = df["resid"].values

        # Fit residual learning model
        self.resid_model.fit(X, y)

        return self

    def predict_next(self, full_series):
        """Predict next value using ARIMA + residual correction."""
        
        # ARIMA forecast
        arima_forecast = float(self.arima_model.forecast(steps=1))

        # Prepare lag features
        lags = [full_series.iloc[-i] for i in range(1, self.lags + 1)]
        X = np.array(lags).reshape(1, -1)

        # Residual prediction
        resid_pred = self.resid_model.predict(X)[0]

        return arima_forecast + resid_pred

    def predict_range(self, full_series, steps=7):
        """Multi-step forecast."""
        
        preds = []
        series_copy = full_series.copy()

        for _ in range(steps):
            p = self.predict_next(series_copy)
            preds.append(p)

            # Add predicted value to series
            next_index = series_copy.index[-1] + pd.Timedelta(days=1)
            series_copy.loc[next_index] = p  # replace deprecated append()

        return np.array(preds)


def evaluate_forecast(y_true, y_pred):
    """Return evaluation metrics."""
    return {
        "RMSE": rmse(y_true, y_pred),
        "MAE": np.mean(np.abs(y_true - y_pred)),
        "MAPE": mape(y_true, y_pred),
    }
