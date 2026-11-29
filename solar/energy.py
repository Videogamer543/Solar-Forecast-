"""Turn peak sun hours into kWh, a likely range, a YES/NO decision and savings (Steps 6, 7d, 8)."""
import pandas as pd

LOSSES = 0.8   # real systems lose about 20% to heat, wiring and dust (same as the notebook)


def system_kw(panels, watts_per_panel):
    return panels * watts_per_panel / 1000


def sun_to_kwh(sun_hours, kw):
    """kWh = peak sun hours x system size (kW) x 0.8"""
    return sun_hours * kw * LOSSES


def likely_range(kwh, mae_sun_hours, kw):
    """Forecast +- the honest average error for this city."""
    err = sun_to_kwh(mae_sun_hours, kw)
    return max(0.0, kwh - err), kwh + err


def savings(kwh, daily_use_kwh, rate, export_credit):
    """Step 8: solar your home uses saves the full rate; extra solar sent to the grid earns the export credit."""
    used_at_home = min(kwh, daily_use_kwh)
    sent_to_grid = max(0.0, kwh - daily_use_kwh)
    return {
        "used_at_home": used_at_home,
        "sent_to_grid": sent_to_grid,
        "dollars": used_at_home * rate + sent_to_grid * export_credit,
    }


def hourly_kwh(total_kwh, hourly_forecast, day):
    """Spread a day's kWh across its hours using the shape of Open-Meteo's hourly sunlight forecast."""
    hours = hourly_forecast.copy()
    # Open-Meteo gives each hour's AVERAGE over the PRECEDING hour (the 10:00 value covers 9-10),
    # so label each value by the hour it starts at
    hours["time"] = hours["time"] - pd.Timedelta(hours=1)
    hours = hours[hours["time"].dt.normalize() == day]
    total_light = hours["shortwave_radiation"].sum()
    hours["kWh"] = total_kwh * hours["shortwave_radiation"] / total_light if total_light > 0 else 0.0
    hours["hour"] = hours["time"].dt.strftime("%H:00")
    return hours[["time", "hour", "kWh"]].reset_index(drop=True)


def best_window(hours, length=3):
    """The run of `length` hours with the most solar (for running big chores)."""
    if hours["kWh"].sum() <= 0:
        return None
    rolling = hours["kWh"].rolling(length).sum()
    end = int(rolling.idxmax())
    start = end - length + 1
    return hours.loc[start, "time"], hours.loc[end, "time"] + pd.Timedelta(hours=1), float(rolling.max())
