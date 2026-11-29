"""Download the same 4 datasets as the San Jose notebook, for any latitude/longitude.

1. NASA POWER daily history (Step 1): peak sun hours, temperature, cloud cover, humidity
   (+ clear-sky sun, used to measure how cloudy a day was compared with a perfect day)
2. Open-Meteo historical forecasts (Step 7a): what Open-Meteo predicted for each day
3. Open-Meteo previous runs (Step 7b): forecasts really made 1 day ahead (from 2024-01-19)
4. Open-Meteo live forecast (Step 7d): today + the next days, daily and hourly

Downloads 1-3 are saved to disk so a city is only fetched once per day.
"""
import time
from datetime import date, timedelta
from pathlib import Path
from io import StringIO

import pandas as pd
import requests

CACHE_DIR = Path(__file__).resolve().parent.parent / "cache"

NASA_URL = "https://power.larc.nasa.gov/api/temporal/daily/point"
ARCHIVE_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
PREVIOUS_RUNS_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
LIVE_URL = "https://api.open-meteo.com/v1/forecast"

NASA_START = date(2015, 1, 1)          # same as the San Jose notebook
ARCHIVE_START = date(2018, 1, 1)       # same as Step 7a
DAYAHEAD_START = date(2024, 1, 19)     # first day of true 1-day-ahead forecasts (Step 7b)

WEATHER_COLS = ["ALLSKY_SFC_SW_DWN", "T2M", "CLOUD_AMT", "RH2M"]


def location_key(lat, lon):
    """Cache key: about 10 km squares, so nearby searches reuse the same downloads and model."""
    return f"{lat:.1f}_{lon:.1f}".replace("-", "m")


def _cached(name, lat, lon, download):
    """Load today's saved copy of a download, or download it and save it."""
    folder = CACHE_DIR / location_key(lat, lon)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}_{date.today():%Y%m%d}.csv"
    if path.exists():
        return pd.read_csv(path, parse_dates=["date"])
    for old in folder.glob(f"{name}_*.csv"):   # remove copies from earlier days
        old.unlink()
    df = download()
    df.to_csv(path, index=False)
    return df


def _get_json(url, params, timeout=30, tries=3):
    """GET with retries: waits 3, then 6 s between tries (busy servers and rate limits are usually brief)."""
    for attempt in range(tries):
        try:
            reply = requests.get(url, params=params, timeout=timeout)
            if reply.status_code == 429 or reply.status_code >= 500:
                raise requests.HTTPError(f"{reply.status_code} from {url}", response=reply)
            reply.raise_for_status()
            return reply.json()
        except (requests.Timeout, requests.ConnectionError, requests.HTTPError) as err:
            if attempt == tries - 1 or (isinstance(err, requests.HTTPError) and err.response is not None
                                        and 400 <= err.response.status_code < 500
                                        and err.response.status_code != 429):
                raise
            time.sleep(3 * 2 ** attempt)


def _download_by_year(url, start, section, params, progress=None):
    """Download start..yesterday one calendar year per request (big single requests can time out)."""
    end = date.today() - timedelta(days=1)
    parts = []
    for year in range(start.year, end.year + 1):
        chunk_start = max(start, date(year, 1, 1))
        chunk_end = min(end, date(year, 12, 31))
        if progress:
            progress(f"  {year}...")
        reply = _get_json(url, {**params, "start_date": f"{chunk_start}", "end_date": f"{chunk_end}"})
        parts.append(pd.DataFrame(reply[section]))
    return pd.concat(parts, ignore_index=True)


def get_nasa_history(lat, lon):
    """Step 1: NASA POWER daily data from 2015 to today, one row per day."""
    def download():
        reply = requests.get(NASA_URL, params={
            # Same 4 parameters as San Jose, plus the clear-sky sun for the same day
            "parameters": ",".join(WEATHER_COLS + ["CLRSKY_SFC_SW_DWN"]),
            "community": "RE",
            "longitude": round(lon, 4),
            "latitude": round(lat, 4),
            "start": f"{NASA_START:%Y%m%d}",
            "end": f"{date.today():%Y%m%d}",
            "format": "CSV",
        }, timeout=180)
        reply.raise_for_status()
        text = reply.text
        # NASA puts notes above the table between "-BEGIN HEADER-" and "-END HEADER-"
        # (12 lines for San Jose; counted here so it also works if the notes change)
        if "-END HEADER-" in text:
            text = text.split("-END HEADER-", 1)[1].lstrip("\r\n")
        df = pd.read_csv(StringIO(text))
        df["date"] = pd.to_datetime(dict(year=df["YEAR"], month=df["MO"], day=df["DY"]))
        df = df.sort_values("date")
        # NASA uses -999 for missing values (and for the last few days it hasn't processed yet)
        return df.replace(-999, float("nan"))

    return _cached("nasa", lat, lon, download)


def get_archive_forecasts(lat, lon, timezone, progress=None):
    """Step 7a: Open-Meteo's archived forecast for every day from 2018, in peak sun hours.

    Each forecast is for tomorrow, so it is put on TODAY's row (date minus 1 day).
    """
    def download():
        fc = _download_by_year(ARCHIVE_URL, ARCHIVE_START, "daily", {
            "latitude": lat, "longitude": lon,
            "daily": "shortwave_radiation_sum",
            "timezone": timezone,
        }, progress)
        fc["forecast_sun"] = fc["shortwave_radiation_sum"] / 3.6   # MJ/m2 -> peak sun hours
        fc["date"] = pd.to_datetime(fc["time"]) - pd.Timedelta(days=1)
        return fc[["date", "forecast_sun"]].dropna()

    return _cached("archive", lat, lon, download)


def get_dayahead_forecasts(lat, lon, timezone, progress=None):
    """Step 7b: forecasts really made 1 day ahead, added up from hourly data, in peak sun hours.

    Also put on TODAY's row (date minus 1 day), like Step 7a.
    """
    def download():
        hourly = _download_by_year(PREVIOUS_RUNS_URL, DAYAHEAD_START, "hourly", {
            "latitude": lat, "longitude": lon,
            "hourly": "shortwave_radiation_previous_day1",
            "timezone": timezone,
        }, progress).dropna()
        hourly["date"] = pd.to_datetime(hourly["time"]).dt.normalize()
        daily = hourly.groupby("date")["shortwave_radiation_previous_day1"].agg(["sum", "count"])
        daily = daily[daily["count"] == 24]               # only days with all 24 hours
        daily["dayahead_sun"] = daily["sum"] / 1000        # Wh/m2 -> peak sun hours
        daily = daily.reset_index()
        daily["date"] = daily["date"] - pd.Timedelta(days=1)
        return daily[["date", "dayahead_sun"]]

    return _cached("dayahead", lat, lon, download)


def get_live_forecast(lat, lon, timezone, days=7):
    """Step 7d: today's weather and the forecast for the coming days (not cached).

    Returns (daily table, hourly table). Row 0 of daily is TODAY, row 1 is TOMORROW.
    """
    params = {
        "latitude": lat, "longitude": lon,
        "daily": "shortwave_radiation_sum,temperature_2m_mean,cloud_cover_mean,relative_humidity_2m_mean",
        "hourly": "shortwave_radiation",
        "forecast_days": days + 1,
        "timezone": timezone,
    }
    try:
        data = _get_json(LIVE_URL, params, timeout=20, tries=2)
    except requests.RequestException:
        # Backup: the historical-forecast server also serves the live forecast (the notebook's Step 7d link)
        data = _get_json(ARCHIVE_URL, params, timeout=30)

    daily = pd.DataFrame(data["daily"])
    daily["date"] = pd.to_datetime(daily["time"])
    daily["sun"] = daily["shortwave_radiation_sum"] / 3.6       # peak sun hours, same as Step 7d

    hourly = pd.DataFrame(data["hourly"])
    hourly["time"] = pd.to_datetime(hourly["time"])
    hourly["date"] = hourly["time"].dt.normalize()
    return daily, hourly
