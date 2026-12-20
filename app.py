"""Solar Energy Forecast: tomorrow's solar output (kWh) for any city.

Run with:  streamlit run app.py
"""
from datetime import date

import altair as alt
import pandas as pd
import streamlit as st

from solar import data, energy, feedback, geocode, model

st.set_page_config(page_title="Solar Energy Forecast", page_icon="☀️", layout="wide")


# ---------- cached helpers ----------

@st.cache_data(ttl=24 * 3600, show_spinner=False)
def search_city(query):
    return geocode.find_city(query)


@st.cache_data(ttl=30 * 60, show_spinner=False)
def live_forecast(lat, lon, timezone):
    return data.get_live_forecast(lat, lon, timezone)


@st.cache_resource(show_spinner=False)
def model_store():
    """Trained models kept in memory and shared by all visitors (also saved to disk by model.get_model)."""
    return {}


def load_model(lat, lon, timezone, progress):
    # Not wrapped in st.cache_*: it writes progress messages to the page, which cached functions can't replay
    store, key, today = model_store(), data.location_key(lat, lon), date.today()
    if key in store and store[key][0] == today:   # re-check the saved model at most once a day
        return store[key][1]
    saved = model.get_model(lat, lon, timezone, progress)   # loads from disk, or trains
    if len(store) >= 20:
        store.pop(next(iter(store)))
    store[key] = (today, saved)
    return saved


@st.cache_resource(show_spinner=False, ttl=3600)
def feedback_sheet():
    return feedback.open_sheet(st.secrets)


# ---------- sidebar: city + system ----------

with st.sidebar:
    st.header("1. Your city")
    query = st.text_input("City", value="San Jose, CA",
                          help='Add a state or country to narrow it down, e.g. "Portland, OR" or "Perth, Australia".')
    places = search_city(query) if query.strip() else []
    if not places:
        st.warning("No matching city found. Try a different spelling, or add the country.")
        st.stop()
    place = st.selectbox("Pick the right one", places, format_func=geocode.label)

    st.header("2. Your solar system")
    panels = st.number_input("Number of panels", min_value=1, max_value=200, value=12, step=1)
    watts = st.number_input("Watts per panel", min_value=50, max_value=1000, value=400, step=10)
    daily_use = st.number_input("Daily home use (kWh)", min_value=0.0, max_value=200.0, value=20.0, step=1.0)

    st.header("3. Your electricity bill")
    rate = st.number_input("Electricity rate ($/kWh)", min_value=0.0, max_value=2.0, value=0.40, step=0.01,
                           help="From your bill. Default is about PG&E E-TOU-C (2026).")
    export_credit = st.number_input("Export credit ($/kWh)", min_value=0.0, max_value=2.0, value=0.05, step=0.01,
                                    help="What the utility pays for solar you send to the grid. "
                                         "About $0.05 on California Net Billing (NEM 3); about your full rate on NEM 2.")

    sidebar_click = st.button("☀️ Forecast my solar", type="primary", width="stretch", key="go_sidebar")

lat, lon, tz = place["latitude"], place["longitude"], place["timezone"]
kw = energy.system_kw(panels, watts)


# ---------- header ----------

st.title("☀️ Solar Energy Forecast")
st.caption(f"Next-day solar output for **{geocode.label(place)}** "
           f"({lat:.3f}, {lon:.3f}) · {panels} × {watts} W = **{kw:.1f} kW** system")


# ---------- wait for the button ----------
# Nothing is downloaded or trained until it's pressed. The pressed city is remembered, so changing
# panels or rates updates the numbers right away, while picking a new city needs a new press.

if sidebar_click:
    st.session_state["forecast_city"] = (lat, lon)

if st.session_state.get("forecast_city") != (lat, lon):
    st.markdown(
        "See how much electricity your solar panels should make **tomorrow**, the best hours to run big chores, "
        "a 7-day outlook, and how accurate the forecast is where you live."
    )
    st.markdown("Pick your city and solar system in the sidebar (tap **»** at the top left if it's hidden), "
                "then press the button.")
    # Also here because the sidebar starts closed on phones
    if st.button(f"☀️ Forecast my solar in {place['name']}", type="primary", key="go_main"):
        st.session_state["forecast_city"] = (lat, lon)
        st.rerun()
    st.caption("The first forecast for a new city takes 1–2 minutes while the model trains. After that it's quick.")
    st.stop()


# ---------- model (train on first visit, then saved) ----------

status = st.status(f"Loading the model for {place['name']}...", expanded=False)
try:
    result = load_model(lat, lon, tz, lambda msg: status.write(msg))
    live_daily, live_hourly = live_forecast(lat, lon, tz)
except Exception as err:
    status.update(label="Something went wrong", state="error", expanded=True)
    st.error(f"Couldn't build a forecast for this location: {err}")
    st.stop()
status.update(label=f"Model ready (trained {result['trained_on']} on NASA data from {result['train_start']})",
              state="complete")


# ---------- tomorrow ----------

tomorrow = live_daily.iloc[1]
sun = model.predict_tomorrow(result, live_daily)
kwh = energy.sun_to_kwh(sun, kw)
low, high = energy.likely_range(kwh, result["used_mae"], kw)
money = energy.savings(kwh, daily_use, rate, export_credit)
yes = kwh >= daily_use

st.subheader(f"Tomorrow, {tomorrow['date']:%A %B %d}")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Expected solar", f"{kwh:.1f} kWh", help=f"{sun:.2f} peak sun hours × {kw:.1f} kW × 0.8")
c2.metric("Likely range (kWh)", f"{low:.1f}–{high:.1f}", help="Forecast ± this city's average error in the honest check")
c3.metric("Covers daily use?", "YES" if yes else "NO", help=f"YES if solar ≥ your {daily_use:.0f} kWh daily use")
c4.metric("Savings", f"${money['dollars']:.2f}",
          help=f"{money['used_at_home']:.1f} kWh used at home × ${rate:.2f} + "
               f"{money['sent_to_grid']:.1f} kWh to the grid × ${export_credit:.2f}")

hours = energy.hourly_kwh(kwh, live_hourly, tomorrow["date"])
window = energy.best_window(hours)
if yes:
    st.success("**YES:** solar should cover your daily use tomorrow. Run big chores (EV, laundry, dishwasher) during the day.")
else:
    st.warning("**NO:** solar won't cover your daily use tomorrow. If you can, run big chores during the sunniest hours below.")
if window:
    def clock(t):
        return f"{t:%I %p}".lstrip("0")
    st.info(f"🕑 Best 3 hours for big chores: **{clock(window[0])} – {clock(window[1])}** "
            f"(about {window[2]:.1f} kWh of solar)")


# ---------- hourly + 7 day ----------

left, right = st.columns(2)

with left:
    st.markdown("**Tomorrow hour by hour**")
    sunny_hours = hours[hours["kWh"] > 0.005]
    st.altair_chart(
        alt.Chart(sunny_hours).mark_bar(color="#f5a623").encode(
            x=alt.X("hour:O", title=None),
            y=alt.Y("kWh:Q", title="kWh"),
            tooltip=["hour", alt.Tooltip("kWh:Q", format=".2f")],
        ).properties(height=280),
        width="stretch",
    )

with right:
    st.markdown("**7-day outlook**")
    outlook = live_daily.iloc[1:].copy()
    outlook["kWh"] = energy.sun_to_kwh(outlook["sun"], kw)
    outlook.loc[outlook.index[0], "kWh"] = kwh   # tomorrow uses the model, later days use Open-Meteo directly
    outlook["day"] = outlook["date"].dt.strftime("%a %d")
    outlook["source"] = ["This model"] + ["Open-Meteo forecast"] * (len(outlook) - 1)
    bars = alt.Chart(outlook).mark_bar().encode(
        x=alt.X("day:O", sort=None, title=None),
        y=alt.Y("kWh:Q", title="kWh"),
        color=alt.Color("source:N", scale=alt.Scale(domain=["This model", "Open-Meteo forecast"],
                                                    range=["#f5a623", "#9aa5b1"]),
                        legend=alt.Legend(orient="bottom", title=None)),
        tooltip=["day", alt.Tooltip("kWh:Q", format=".1f"), "source"],
    )
    use_line = alt.Chart(pd.DataFrame({"y": [daily_use]})).mark_rule(strokeDash=[4, 4]).encode(y="y:Q")
    st.altair_chart((bars + use_line).properties(height=280), width="stretch")
    st.caption("Dashed line = your daily use. Days 2–7 are Open-Meteo's forecast without the model "
               "(the model needs today's real weather, which isn't known yet for those days).")


# ---------- honest check ----------

st.divider()
st.subheader(f"How accurate is this in {place['name']}?")
mae = result["mae"]
base = mae["Baseline (tomorrow = today)"]
table = pd.DataFrame({
    "Approach": list(mae.keys()),
    "Avg error (peak sun hours)": list(mae.values()),
})
table[f"Avg error (kWh/day, your {kw:.1f} kW)"] = energy.sun_to_kwh(table["Avg error (peak sun hours)"], kw)
table["vs baseline"] = ((table["Avg error (peak sun hours)"] - base) / base * 100).map(lambda v: f"{v:+.0f}%")

used = result["used_name"]
better = (base - result["used_mae"]) / base
honest = result["check_type"] == "dayahead"
st.markdown(
    f"Tested on **{result['test_days']} days** ({result['test_start']} to {result['test_end']}) that the model "
    f"never trained on, using {'forecasts really made a day ahead' if honest else 'archived forecasts'}. "
    f"Here, the app uses **{used}**, which is **{better:.0%} better** than guessing tomorrow = today."
)
if not honest:
    st.caption("⚠️ Open-Meteo's 1-day-ahead forecasts couldn't be downloaded just now, so this check uses archived "
               "forecasts, which were made only a few hours ahead and make the model look a bit better than it is. "
               "The app tries again tomorrow.")
if result["method"] == "forecast":
    st.caption("In this city the random forest didn't beat Open-Meteo's forecast on its own, so the app uses the forecast directly.")
st.dataframe(table.round(3), hide_index=True, width="stretch")

with st.expander("Predicted vs real on the test days"):
    chart = result["test_chart"].copy()
    chart["Real"] = energy.sun_to_kwh(chart["real"], kw)
    chart["Predicted"] = energy.sun_to_kwh(chart["predicted"], kw)
    long = chart.melt("date", ["Real", "Predicted"], var_name="series", value_name="kWh")
    st.altair_chart(
        alt.Chart(long).mark_line(strokeWidth=1).encode(
            x=alt.X("date:T", title=None), y=alt.Y("kWh:Q", title="kWh per day"),
            color=alt.Color("series:N", legend=alt.Legend(orient="bottom", title=None)),
        ).properties(height=300),
        width="stretch",
    )

with st.expander("How it works"):
    st.markdown(f"""
1. **Data for your city:** daily sun, temperature, cloud cover and humidity from NASA POWER (2015 to now),
   Open-Meteo's archived forecasts (2018 to now) and forecasts really made one day ahead (2024 to now).
2. **Split by date:** the oldest 80% of days train the model; the newest 20% test it.
3. **Random forest:** learns tomorrow's sunshine from today's weather plus Open-Meteo's forecast for tomorrow and the time of year.
   It predicts how *clear* tomorrow will be compared with a perfect day for that season at your location,
   which lets the same recipe work in any climate. Leaf size ({result['best_leaf']}) was picked using only the training years.
4. **Honest check:** scored on the test days with true 1-day-ahead forecasts, against "tomorrow = today" and the forecast alone.
5. **kWh:** peak sun hours × system size (kW) × 0.8 (about 20% lost to heat, wiring and dust).

The model is saved for this area and retrained every {model.RETRAIN_AFTER_DAYS} days.
*This is a prediction, not a guarantee. Panel angle, direction, shade and age aren't included.*
""")


# ---------- feedback ----------

st.divider()
st.subheader("💬 Feedback")
if st.session_state.get("feedback_sent"):
    st.success("Thanks! Your feedback was sent.")
elif not feedback.is_configured(st.secrets):
    st.caption("Feedback isn't set up yet.")
else:
    with st.form("feedback"):
        st.markdown("Was this forecast useful?")
        thumbs = st.feedback("thumbs")
        has_solar = st.radio("Do you have solar panels?", ["Yes", "No", "Planning to"], index=None, horizontal=True)
        past = st.radio("If you've used this before, how close was a past forecast?",
                        ["Way off", "A bit off", "Close", "Spot on"], index=None, horizontal=True)
        comment = st.text_area("What would make this more useful? (optional)", max_chars=feedback.MAX_COMMENT)
        st.caption("Sent with your answers: the city, system size and forecast shown above. "
                   "Please don't include names or contact details.")
        submitted = st.form_submit_button("Send feedback")
    if submitted:
        if thumbs is None and has_solar is None and past is None and not comment.strip():
            st.warning("Answer at least one question first.")
        else:
            try:
                feedback.save(feedback_sheet(), {
                    "useful": {1: "Yes", 0: "No"}.get(thumbs),
                    "has_solar": has_solar,
                    "past_forecast": past,
                    "comment": comment,
                    "city": geocode.label(place),
                    "system_kw": round(kw, 2),
                    "forecast_for": f"{tomorrow['date']:%Y-%m-%d}",
                    "forecast_kwh": round(kwh, 1),
                })
            except Exception as err:
                print(f"Feedback not saved: {type(err).__name__}: {err}")   # shows in Streamlit's logs
                st.error("Sorry, your feedback couldn't be sent. Please try again in a minute.")
            else:
                st.session_state["feedback_sent"] = True
                st.rerun()
