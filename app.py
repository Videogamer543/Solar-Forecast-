"""Solar Energy Forecast: tomorrow's solar output (kWh) for any city.

Run with:  streamlit run app.py
"""
from datetime import date
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from solar import data, energy, feedback, geocode, model, ui

BLUE, PALE_BLUE, INK, QUIET = "#24418F", "#A9B8DA", "#15203B", "#566079"

st.set_page_config(page_title="Solar Energy Forecast", page_icon=":material/solar_power:", layout="wide")
st.html(Path(__file__).parent / "assets" / "style.css")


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


def load_model(lat, lon, timezone, name, slot):
    """This place's model. Progress shows in `slot`, and only when there's something to wait for."""
    # Not wrapped in st.cache_*: it writes progress messages to the page, which cached functions can't replay
    store, key, today = model_store(), data.location_key(lat, lon), date.today()
    if key in store and store[key][0] == today:   # re-check the saved model at most once a day
        return store[key][1]
    status = slot.status(f"Learning the weather in {name}. A new city takes 1 to 2 minutes.", expanded=True)
    saved = model.get_model(lat, lon, timezone, status.write)   # loads from disk, or trains
    if len(store) >= 20:
        store.pop(next(iter(store)))
    store[key] = (today, saved)
    return saved


@st.cache_resource(show_spinner=False, ttl=3600)
def feedback_sheet():
    return feedback.open_sheet(st.secrets)


# ---------- sidebar: city + system ----------

st.html('<p class="sf-brand">Solar Energy Forecast</p>')

with st.sidebar:
    st.subheader("Your city")
    query = st.text_input("City", value="San Jose, CA",
                          help='Add a state or country to narrow it down, e.g. "Portland, OR" or "Perth, Australia".')
    places = search_city(query) if query.strip() else []
    place = st.selectbox("Match", places, format_func=geocode.label) if places else None

    st.subheader("Your panels")
    panels = st.number_input("Number of panels", min_value=1, max_value=200, value=12, step=1)
    watts = st.number_input("Watts per panel", min_value=50, max_value=1000, value=400, step=10)

    st.subheader("Your electricity")
    daily_use = st.number_input("Daily home use (kWh)", min_value=0.0, max_value=200.0, value=20.0, step=1.0)
    rate = st.number_input("Electricity rate ($/kWh)", min_value=0.0, max_value=2.0, value=0.40, step=0.01,
                           help="From your bill. Default is about PG&E E-TOU-C (2026).")
    export_credit = st.number_input("Export credit ($/kWh)", min_value=0.0, max_value=2.0, value=0.05, step=0.01,
                                    help="What the utility pays for solar you send to the grid. "
                                         "About $0.05 on California Net Billing (NEM 3); about your full rate on NEM 2.")

    sidebar_click = st.button("Forecast my solar", type="primary", width="stretch", key="go_sidebar",
                              disabled=place is None)

if place is None:
    st.warning("No city matches that name. Check the spelling, or add the state or country, like \"Perth, Australia\".")
    st.stop()

lat, lon, tz = place["latitude"], place["longitude"], place["timezone"]
kw = energy.system_kw(panels, watts)


# ---------- wait for the button ----------
# Nothing is downloaded or trained until it's pressed. The pressed city is remembered, so changing
# panels or rates updates the numbers right away, while picking a new city needs a new press.

if sidebar_click:
    st.session_state["forecast_city"] = (lat, lon)

if st.session_state.get("forecast_city") != (lat, lon):
    st.html(ui.answer(
        "How much solar will you make tomorrow?",
        "Get your panels' output hour by hour, the best time to run the dishwasher or charge the car, "
        "and how accurate the forecast is where you live."))
    # Also here because the sidebar starts closed on phones
    if st.button(f"Forecast my solar in {place['name']}", type="primary", key="go_main"):
        st.session_state["forecast_city"] = (lat, lon)
        st.rerun()
    st.caption(f"Set for {panels} panels of {watts} W in {geocode.label(place)}. Change this in the sidebar "
               "(the » button at the top left if it's closed). A new city takes 1 to 2 minutes the first time.")
    st.html(ui.dark_panel())
    st.stop()


# ---------- model (train on first visit, then saved) ----------

slot = st.empty()
try:
    result = load_model(lat, lon, tz, place["name"], slot)
    live_daily, live_hourly = live_forecast(lat, lon, tz)
except Exception as err:
    print(f"Forecast failed for {lat},{lon}: {type(err).__name__}: {err}")   # shows in Streamlit's logs
    slot.empty()
    st.error(f"The weather data for {place['name']} couldn't be loaded, so there's no forecast yet. "
             "The weather services are sometimes busy: wait a minute, then press Forecast my solar again.")
    with st.expander("Technical details"):
        st.code(f"{type(err).__name__}: {err}", language=None, wrap_lines=True)
    st.stop()
slot.empty()


# ---------- tomorrow ----------

tomorrow = live_daily.iloc[1]
sun = model.predict_tomorrow(result, live_daily)
kwh = energy.sun_to_kwh(sun, kw)
low, high = energy.likely_range(kwh, result["used_mae"], kw)
money = energy.savings(kwh, daily_use, rate, export_credit)
hours = energy.hourly_kwh(kwh, live_hourly, tomorrow["date"])
window = energy.best_window(hours)

day = f"{tomorrow['date']:%A, %B} {tomorrow['date'].day}"
if kwh >= daily_use:
    covers = f"That covers the {daily_use:g} kWh you use in a day."
else:
    covers = f"That's less than the {daily_use:g} kWh you use in a day, so the grid will supply the rest."
headline = f"Expect about {kwh:.1f} kWh tomorrow."
if window:
    headline += f" Run big chores {ui.clock_range(window[0], window[1])}."
st.html(ui.answer(headline, f"{day} in {geocode.label(place)}, for your {kw:.1f}\u00a0kW system. {covers}"))

sunny_hours = hours[hours["kWh"] > 0.005]
if sunny_hours.empty:
    st.info("No usable sunlight is forecast tomorrow.")
else:
    st.html(ui.lit_panel(sunny_hours, window))

savings_note = f"{money['used_at_home']:.1f} kWh used at home at ${rate:.2f}"
if money["sent_to_grid"] > 0:
    savings_note += f", plus {money['sent_to_grid']:.1f} kWh sent to the grid at ${export_credit:.2f}"
facts = [
    ("Likely range", f"{low:.1f}–{high:.1f} kWh", "The forecast, give or take its average error here"),
    ("Worth to you", f"${money['dollars']:.2f}", savings_note),
]
if window:
    facts.insert(1, ("In the best hours", f"{window[2]:.1f} kWh",
                     f"Made from {ui.clock_range(window[0], window[1])}, when chores use the most sun"))
st.html(ui.facts(facts))


# ---------- 7 days ----------

st.header("The next 7 days")
outlook = live_daily.iloc[1:].copy()
outlook["kWh"] = energy.sun_to_kwh(outlook["sun"], kw)
outlook.loc[outlook.index[0], "kWh"] = kwh   # tomorrow uses the model, later days use Open-Meteo directly
outlook["day"] = [f"{d:%a} {d.day}" for d in outlook["date"]]
outlook["source"] = ["This app's model"] + ["Open-Meteo's forecast"] * (len(outlook) - 1)
base_chart = alt.Chart(outlook).encode(
    x=alt.X("day:O", sort=None, title=None, axis=alt.Axis(labelAngle=0, ticks=False, domain=False,
                                                         labelColor=INK, labelFontSize=14, labelPadding=8)),
    y=alt.Y("kWh:Q", axis=None),
    tooltip=[alt.Tooltip("day", title="Day"), alt.Tooltip("kWh:Q", format=".1f"),
             alt.Tooltip("source", title="From")],
)
bars = base_chart.mark_bar(size=44).encode(
    color=alt.Color("source:N", legend=None, scale=alt.Scale(
        domain=["This app's model", "Open-Meteo's forecast"], range=[BLUE, PALE_BLUE])))
values = base_chart.mark_text(dy=-9, fontSize=14, fontWeight=600, color=INK).encode(text=alt.Text("kWh:Q", format=".1f"))
use = pd.DataFrame({"y": [daily_use], "label": [f"You use {daily_use:g} kWh a day"]})
use_line = alt.Chart(use).mark_rule(strokeDash=[5, 4], color=QUIET).encode(y="y:Q")
use_label = alt.Chart(use).mark_text(align="left", dy=-9, fontSize=13, color=QUIET).encode(
    x=alt.value(0), y="y:Q", text="label:N")
st.altair_chart((bars + values + use_line + use_label).properties(height=240).configure_view(stroke=None),
                width="stretch")
st.caption("Tomorrow, in dark blue, comes from this app's model. The lighter days are Open-Meteo's forecast as is, "
           "because the model needs the real weather from the day before.")


# ---------- honest check ----------

st.header(f"How accurate is this in {place['name']}?")
mae = result["mae"]
base = mae["Baseline (tomorrow = today)"]
used = result["used_name"]
better = (base - result["used_mae"]) / base
honest = result["check_type"] == "dayahead"
st.markdown(
    f"Over {result['test_days']} past days it had never seen, the forecast was off by "
    f"**{energy.sun_to_kwh(result['used_mae'], kw):.1f} kWh a day** on average for a system your size. That's "
    f"**{better:.0%} closer** than assuming tomorrow will be like today."
)
if not honest:
    st.caption("Open-Meteo's 1-day-ahead forecasts couldn't be downloaded, so this check uses archived "
               "forecasts, which were made only a few hours ahead and make the model look a bit better than it is. "
               "The app tries again tomorrow.")
if result["method"] == "forecast":
    st.caption("Here the random forest didn't beat Open-Meteo's forecast on its own, so the app uses that forecast directly.")

plain_names = {"Baseline (tomorrow = today)": "Assume tomorrow is like today",
               "Open-Meteo forecast alone (no ML)": "Open-Meteo's forecast alone"}
errors = pd.DataFrame({
    "approach": [plain_names.get(name, "This app's model") for name in mae],
    "kWh": [energy.sun_to_kwh(v, kw) for v in mae.values()],
    "used": [name == used for name in mae],
})
error_base = alt.Chart(errors).encode(
    y=alt.Y("approach:N", sort=None, title=None, axis=alt.Axis(
        ticks=False, domain=False, labelColor=INK, labelFontSize=14, labelLimit=220, labelPadding=10)),
    x=alt.X("kWh:Q", axis=None, scale=alt.Scale(domain=[0, errors["kWh"].max() * 1.35])),
)
st.altair_chart(
    (error_base.mark_bar(size=24).encode(
        color=alt.condition("datum.used", alt.value(BLUE), alt.value(PALE_BLUE)),
        tooltip=[alt.Tooltip("approach", title="Approach"), alt.Tooltip("kWh:Q", title="Average error (kWh)", format=".2f")])
     + error_base.mark_text(align="left", dx=6, fontSize=14, color=INK).encode(text=alt.Text("kWh:Q", format=".2f"))
     ).properties(height=130).configure_view(stroke=None),
    width="stretch",
)
st.caption("Average error in kWh a day. Shorter is better.")

with st.expander("Compare the forecast with what really happened"):
    chart = result["test_chart"].copy()
    chart["Real"] = energy.sun_to_kwh(chart["real"], kw)
    chart["Forecast"] = energy.sun_to_kwh(chart["predicted"], kw)
    long = chart.melt("date", ["Real", "Forecast"], var_name="series", value_name="kWh")
    st.altair_chart(
        alt.Chart(long).mark_line(strokeWidth=1.25).encode(
            x=alt.X("date:T", title=None), y=alt.Y("kWh:Q", title="kWh a day"),
            color=alt.Color("series:N", scale=alt.Scale(domain=["Real", "Forecast"], range=["#8C97AB", BLUE]),
                            legend=alt.Legend(orient="top", title=None)),
            tooltip=[alt.Tooltip("date:T", title="Day"), alt.Tooltip("series", title="Line"),
                     alt.Tooltip("kWh:Q", format=".1f")],
        ).properties(height=300),
        width="stretch",
    )

with st.expander("See the full test results"):
    table = pd.DataFrame({
        "Approach": list(mae.keys()),
        "Error (peak sun hours)": list(mae.values()),
        f"Error (kWh a day, {kw:.1f} kW)": [energy.sun_to_kwh(v, kw) for v in mae.values()],
        "Compared with the baseline": [f"{(v - base) / base:+.0%}" for v in mae.values()],
    })
    st.dataframe(table.round(3), hide_index=True, width="stretch")
    st.caption(f"Tested on {result['test_start']} to {result['test_end']}, using "
               f"{'forecasts really made a day ahead' if honest else 'archived forecasts'}. "
               f"Model trained {result['trained_on']} on NASA data from {result['train_start']}.")

with st.expander("How the forecast works"):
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
""")
st.caption("This is a prediction, not a guarantee. It doesn't include your panels' angle, direction, shade or age.")


# ---------- feedback ----------

st.header("Tell me how it did")
if st.session_state.get("feedback_sent"):
    st.success("Feedback sent. Thank you!")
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
            st.warning("Answer at least one question, then send.")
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
                st.error("Your feedback wasn't sent. Your answers are still here, so try again in a minute.")
            else:
                st.session_state["feedback_sent"] = True
                st.rerun()
