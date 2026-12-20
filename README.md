# ☀️ Solar Energy Forecast: any city

Initially made for the Veritas AI Hackathon, I upgraded it after the fact to be a full working app that works
for any city the user enters.

**Try it live: https://solar-forecast-any-city.streamlit.app**

Type in a city, enter your solar panels, and get **tomorrow's solar output in kWh**, a likely range,
a YES/NO on whether solar will cover your daily use, the best hours to run big chores, a 7-day outlook
and an estimate of the savings.

This grew out of my San Jose hackathon project (`Solar_Energy_Forecast_SUBMISSION.ipynb`), which forecast
next-day solar for San Jose and cut the error by 38% compared with guessing that tomorrow will be like today.
This app runs the same recipe for **any city in the world**.

## How it works

For the city you pick, the app downloads the same four datasets as the San Jose notebook, using that
city's latitude, longitude and timezone:

| Dataset | Source | Used for |
|---|---|---|
| Daily sun, temperature, cloud cover, humidity (2015 to now) | NASA POWER | Today's weather + what really happened tomorrow |
| Archived forecasts for each day (2018 to now) | Open-Meteo historical forecast API | Training the model with a "tomorrow's forecast" input |
| Forecasts really made 1 day ahead (2024 to now) | Open-Meteo previous runs API | Honest testing |
| Today + next 7 days, daily and hourly | Open-Meteo forecast API | The live prediction |

Then, like the notebook:

1. **Split by date:** the oldest 80% of days train the model and the newest 20% test it.
2. **Random forest:** today's weather + Open-Meteo's forecast for tomorrow → tomorrow's sunshine.
   The leaf size is picked using only the training years.
3. **Honest check:** the model is scored on the test days with forecasts that were really made a day ahead,
   against "tomorrow = today" and against Open-Meteo's forecast alone. If the forest doesn't beat the
   forecast alone in a city, the app uses the forecast directly and says so.
4. **kWh** = peak sun hours × system size (kW) × 0.8.

**What's new compared with the notebook:** the forest predicts tomorrow's *clearness* (sunshine ÷ clear-sky
sunshine for that time of year at that place) and is told the season. That lets one recipe work in any
climate and in both hemispheres. It also does slightly better than the notebook's exact method:

| City | Baseline | Open-Meteo alone | Notebook's forest | This app's forest |
|---|---|---|---|---|
| San Jose | 0.545 | 0.426 | 0.359 | **0.344** |
| Seattle | 0.933 | 0.626 | 0.547 | **0.501** |
| Phoenix | 0.563 | 0.381 | 0.344 | **0.330** |
| Sydney | 1.125 | 0.487 | 0.486 | **0.480** |

*Average error in peak sun hours on 852 test days (Apr 2024 to Aug 2026) with true 1-day-ahead forecasts. Lower is better.*

The first time you look up a city, it takes about 30–60 seconds to download the data and train.
After that, the model is saved for that area (about 10 km) and retrained every 30 days.

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

No API keys needed. If your terminal says `streamlit` is not recognized (common on Windows),
run it through Python instead: `python -m streamlit run app.py` (or `py -m streamlit run app.py`).

## Feedback setup

The feedback form saves to a Google Sheet. Until this is set up, the app just says "Feedback isn't set up yet".

1. Make a blank Google Sheet. Keep its sharing **Restricted**.
2. In the [Google Cloud console](https://console.cloud.google.com), create a project, then enable the **Google Sheets API**.
3. Go to **IAM & Admin → Service Accounts** and create a service account (it needs no roles).
   Open it, then **Keys → Add key → Create new key → JSON**. A key file downloads.
4. Share the Sheet with the service account's email (`...@...iam.gserviceaccount.com`) as **Editor**.
5. On share.streamlit.io, open the app's **Settings → Secrets**, and paste this with your own Sheet link and the
   whole contents of the key file:

```toml
feedback_sheet_url = "https://docs.google.com/spreadsheets/d/..."
gcp_service_account = '''
{ ...everything in the JSON key file... }
'''
```

The key file is a password: never commit it or share it. To run the form locally, put the same text in
`.streamlit/secrets.toml` (ignored by git).

## Project layout

```
app.py            Streamlit app (inputs, charts, results)
assets/style.css  page styles (theme colors and fonts are in .streamlit/config.toml)
solar/geocode.py  city name -> latitude, longitude, timezone
solar/data.py     NASA POWER + Open-Meteo downloads (saved to cache/)
solar/model.py    training, honest check, saved models (models/)
solar/energy.py   kWh, likely range, savings, best hours
solar/ui.py       the solar panel chart and other custom page pieces
solar/feedback.py saves feedback to a Google Sheet
```

## Limits

This is a prediction, not a guarantee. It doesn't account for panel angle, direction, shade or age.
Default electricity rates are approximate PG&E values, so enter your own from your bill.
Days 2–7 of the outlook use Open-Meteo's forecast directly, because the model needs today's real weather.
