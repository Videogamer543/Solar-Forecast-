"""Save visitor feedback as rows in a Google Sheet.

Needs two things in Streamlit's secrets (see "Feedback setup" in the README):
  feedback_sheet_url    link to the Google Sheet
  gcp_service_account   the service account's JSON key file, pasted whole between triple single quotes
"""
import json
from datetime import datetime, timezone

import gspread

COLUMNS = ["submitted_utc", "useful", "has_solar", "past_forecast", "comment",
           "city", "system_kw", "forecast_for", "forecast_kwh"]
MAX_COMMENT = 1000


def is_configured(secrets):
    """True if both secrets are filled in (no secrets file at all counts as not set up)."""
    try:
        return bool(secrets["feedback_sheet_url"]) and bool(secrets["gcp_service_account"])
    except (KeyError, FileNotFoundError):
        return False


def open_sheet(secrets):
    """Connect to the first tab of the feedback sheet, adding the header row if the tab is empty."""
    key = secrets["gcp_service_account"]
    key = json.loads(key) if isinstance(key, str) else dict(key)   # pasted JSON, or a TOML table
    client = gspread.service_account_from_dict(key)
    client.set_timeout(20)
    sheet = client.open_by_url(secrets["feedback_sheet_url"]).sheet1
    if not sheet.row_values(1):
        sheet.append_row(COLUMNS, value_input_option="RAW")
    return sheet


def save(sheet, answers):
    """Add one row. RAW stores text exactly as typed, so a comment like "=1+1" never runs as a formula."""
    row = {"submitted_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"), **answers}
    row["comment"] = (row.get("comment") or "").strip()[:MAX_COMMENT]
    sheet.append_row([row.get(col) if row.get(col) is not None else "" for col in COLUMNS],
                     value_input_option="RAW")
