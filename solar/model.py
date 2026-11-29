"""Train and honestly test the next-day solar model for one city, following the San Jose notebook.

Steps (same as the notebook, numbers refer to its steps):
  1  NASA history -> target = tomorrow's peak sun hours, split oldest 80% / newest 20% by date
  2  Baseline: tomorrow = today
  5  Random forest, min_samples_leaf picked using ONLY the training years
  7a Add Open-Meteo's archived forecast for tomorrow as an input
  7b Honest check on the test days with forecasts really made 1 day ahead
Upgrade: the forest predicts the "clearness" of tomorrow (sun / clear-sky sun for that time of year)
and also knows the season, so the same recipe works in any climate and either hemisphere.
"""
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

from . import data

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
MODEL_VERSION = 2         # bump to force every saved model to retrain
RETRAIN_AFTER_DAYS = 30    # saved models older than this are retrained with the newest data

FEATURES = data.WEATHER_COLS + ["forecast_sun", "forecast_clearness", "season_sin", "season_cos"]
LEAF_CHOICES = [1, 10, 20, 50, 100]   # same choices as Step 5


# ---------- building the table ----------

def clear_sky_by_day_of_year(nasa):
    """Typical clear-sky peak sun hours for each day of the year (1-366) at this place.

    Averaged over all years and smoothed over +-7 days. If NASA has no clear-sky values,
    the sunniest 5% of real days for that time of year is used instead.
    """
    doy = nasa["date"].dt.dayofyear
    if nasa["CLRSKY_SFC_SW_DWN"].notna().sum() > 365:
        by_day = nasa.groupby(doy)["CLRSKY_SFC_SW_DWN"].mean()
    else:
        by_day = nasa.groupby(doy)["ALLSKY_SFC_SW_DWN"].quantile(0.95)
    by_day = by_day.reindex(range(1, 367)).interpolate(limit_direction="both")
    wrapped = pd.concat([by_day.iloc[-7:], by_day, by_day.iloc[:7]])       # year wraps around
    smooth = wrapped.rolling(15, center=True, min_periods=1).mean().iloc[7:-7]
    smooth.index = range(1, 367)
    return smooth.clip(lower=0.05)   # never divide by ~0 (polar winter)


def add_season(df, clear_sky, date_col="date"):
    """Add tomorrow's clear-sky sun and the season (as a point on a circle, so Dec 31 is next to Jan 1)."""
    tomorrow = df[date_col] + pd.Timedelta(days=1)
    doy = tomorrow.dt.dayofyear
    df["clear_sky_tomorrow"] = doy.map(clear_sky).to_numpy()
    df["season_sin"] = np.sin(2 * np.pi * doy / 365.25)
    df["season_cos"] = np.cos(2 * np.pi * doy / 365.25)
    return df


def build_table(nasa):
    """Step 1: one row per day with today's weather and target = tomorrow's peak sun hours."""
    df = nasa.dropna(subset=data.WEATHER_COLS).copy()
    # Tomorrow's sun, matched by calendar date (so a missing day never pairs two days apart)
    tomorrow_sun = df.set_index("date")["ALLSKY_SFC_SW_DWN"]
    df["target"] = (df["date"] + pd.Timedelta(days=1)).map(tomorrow_sun)
    return df.dropna(subset=["target"]).sort_values("date").reset_index(drop=True)


def add_forecast_inputs(df, forecast_col, clear_sky):
    """Inputs the forest needs on top of today's weather: forecast sun, its clearness, the season."""
    df = add_season(df.copy(), clear_sky)
    df["forecast_sun"] = df[forecast_col]
    df["forecast_clearness"] = df["forecast_sun"] / df["clear_sky_tomorrow"]
    return df


def new_forest(leaf):
    return RandomForestRegressor(n_estimators=200, min_samples_leaf=leaf, random_state=42, n_jobs=-1)


def predict_sun(forest, df):
    """Forest predicts clearness (0-1ish); multiply back by clear-sky sun to get peak sun hours."""
    return np.clip(forest.predict(df[FEATURES]), 0, None) * df["clear_sky_tomorrow"].to_numpy()


# ---------- training + honest check ----------

def train_city(lat, lon, timezone, progress=lambda msg: None):
    """Download everything for this place, train, run the honest check, and return a result dict."""
    progress("Downloading NASA POWER history (2015 to today)...")
    nasa = data.get_nasa_history(lat, lon)
    progress("Downloading Open-Meteo archived forecasts...")
    archive = data.get_archive_forecasts(lat, lon, timezone, progress)
    progress("Downloading Open-Meteo true 1-day-ahead forecasts...")
    try:
        dayahead = data.get_dayahead_forecasts(lat, lon, timezone, progress)
    except Exception as err:   # server busy: fall back to testing with the archived forecasts (Step 7a)
        progress(f"Couldn't get the 1-day-ahead forecasts ({type(err).__name__}); "
                 "testing with archived forecasts instead.")
        dayahead = None

    progress("Training and testing the model...")
    clear_sky = clear_sky_by_day_of_year(nasa)
    df = build_table(nasa)
    if len(df) < 1000:
        raise ValueError("NASA has too little weather data for this location to train a model.")

    # Step 1: oldest 80% train, newest 20% test (shuffle=False keeps date order)
    train, test = train_test_split(df, test_size=0.2, shuffle=False)

    # Step 7a: add the archived forecast for tomorrow (match by date)
    train_fc = add_forecast_inputs(train.merge(archive, on="date"), "forecast_sun", clear_sky)
    test_fc = test.merge(archive, on="date")
    train_fc["clearness_target"] = train_fc["target"] / train_fc["clear_sky_tomorrow"]

    # Step 5: pick min_samples_leaf using ONLY the training years (oldest 80% fit, newest 20% check)
    fit_part, check_part = train_test_split(train_fc, test_size=0.2, shuffle=False)
    leaf_scores = {}
    for leaf in LEAF_CHOICES:
        forest = new_forest(leaf).fit(fit_part[FEATURES], fit_part["clearness_target"])
        leaf_scores[leaf] = mean_absolute_error(check_part["target"], predict_sun(forest, check_part))
    best_leaf = min(leaf_scores, key=leaf_scores.get)

    # Train on all training years, then test ONCE (Step 7b: honest, true 1-day-ahead forecasts)
    forest = new_forest(best_leaf).fit(train_fc[FEATURES], train_fc["clearness_target"])
    honest = test_fc.drop(columns="forecast_sun").merge(dayahead, on="date") if dayahead is not None else []
    check_type = "dayahead"
    if len(honest) < 60:
        # Fallback: archived forecasts (made a few hours ahead, so the score looks a little too good)
        honest = test_fc.rename(columns={"forecast_sun": "dayahead_sun"})
        check_type = "archive"
    honest = add_forecast_inputs(honest, "dayahead_sun", clear_sky)

    real = honest["target"]
    honest_pred = predict_sun(forest, honest)
    forest_name = ("Random forest + 1-day-ahead forecast" if check_type == "dayahead"
                   else "Random forest + archived forecast")
    alone_name = "Open-Meteo forecast alone (no ML)"
    mae = {
        "Baseline (tomorrow = today)": mean_absolute_error(real, honest["ALLSKY_SFC_SW_DWN"]),
        alone_name: mean_absolute_error(real, honest["dayahead_sun"]),
        forest_name: mean_absolute_error(real, honest_pred),
    }
    method = "forest" if mae[forest_name] <= mae[alone_name] else "forecast"
    used_name = forest_name if method == "forest" else alone_name
    used_mae = mae[used_name]

    # Final model for the app: same settings, retrained on ALL days so it knows the latest weather
    all_fc = add_forecast_inputs(df.merge(archive, on="date"), "forecast_sun", clear_sky)
    all_fc["clearness_target"] = all_fc["target"] / all_fc["clear_sky_tomorrow"]
    final_forest = new_forest(best_leaf).fit(all_fc[FEATURES], all_fc["clearness_target"])

    chart = pd.DataFrame({
        "date": honest["date"] + pd.Timedelta(days=1),   # the day being predicted
        "real": real.to_numpy(),
        "predicted": honest_pred if method == "forest" else honest["dayahead_sun"].to_numpy(),
    })

    return {
        "version": MODEL_VERSION,
        "trained_on": date.today().isoformat(),
        "lat": lat, "lon": lon, "timezone": timezone,
        "forest": final_forest,
        "clear_sky": clear_sky,
        "best_leaf": best_leaf,
        "method": method,                       # "forest" or "forecast" (whichever was better here)
        "mae": mae,                             # honest-check errors in peak sun hours
        "used_mae": used_mae,
        "used_name": used_name,
        "check_type": check_type,               # "dayahead" (honest) or "archive" (fallback)
        "test_days": len(honest),
        "test_start": honest["date"].min().date().isoformat(),
        "test_end": honest["date"].max().date().isoformat(),
        "train_start": train["date"].min().date().isoformat(),
        "test_chart": chart,
        "importances": dict(zip(FEATURES, final_forest.feature_importances_)),
    }


def get_model(lat, lon, timezone, progress=lambda msg: None):
    """Load this place's saved model, or train (and save) a new one if missing or old."""
    MODEL_DIR.mkdir(exist_ok=True)
    path = MODEL_DIR / f"{data.location_key(lat, lon)}.joblib"
    if path.exists():
        try:
            saved = joblib.load(path)
            age = (date.today() - date.fromisoformat(saved["trained_on"])).days
            max_age = RETRAIN_AFTER_DAYS if saved.get("check_type") == "dayahead" else 1   # retry fallbacks daily
            if saved.get("version") == MODEL_VERSION and age < max_age:
                return saved
        except Exception:
            pass   # unreadable file: just retrain
    result = train_city(lat, lon, timezone, progress)
    joblib.dump(result, path)
    return result


# ---------- live prediction ----------

def predict_tomorrow(result, live_daily):
    """Step 7d: tomorrow's peak sun hours from today's weather + tomorrow's live forecast."""
    today, tomorrow = live_daily.iloc[0], live_daily.iloc[1]
    if result["method"] == "forecast":
        return float(tomorrow["sun"])
    row = pd.DataFrame({
        "date": [today["date"]],
        "ALLSKY_SFC_SW_DWN": [today["sun"]],
        "T2M": [today["temperature_2m_mean"]],
        "CLOUD_AMT": [today["cloud_cover_mean"]],
        "RH2M": [today["relative_humidity_2m_mean"]],
        "tomorrow_sun": [tomorrow["sun"]],
    })
    row = add_forecast_inputs(row, "tomorrow_sun", result["clear_sky"])
    return float(predict_sun(result["forest"], row)[0])
