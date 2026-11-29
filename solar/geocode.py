"""Turn a city name the user types into latitude, longitude and timezone.

Uses Open-Meteo's free geocoding API (no key needed).
"""
import requests

GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"


def find_city(query, max_results=8):
    """Return a list of matching places for text like "San Jose", "Austin, TX" or "Sydney, Australia".

    Open-Meteo only searches by place name, so anything after the first comma
    ("TX", "Australia") is used to filter the matches by state or country.
    """
    parts = [p.strip() for p in query.split(",") if p.strip()]
    if not parts:
        return []
    name, extra = parts[0], [p.lower() for p in parts[1:]]

    reply = requests.get(
        GEOCODE_URL,
        params={"name": name, "count": 20, "language": "en", "format": "json"},
        timeout=15,
    )
    reply.raise_for_status()
    results = reply.json().get("results", [])

    places = []
    for r in results:
        place = {
            "name": r["name"],
            "admin1": r.get("admin1", ""),           # state / province
            "country": r.get("country", ""),
            "country_code": r.get("country_code", ""),
            "latitude": r["latitude"],
            "longitude": r["longitude"],
            "timezone": r.get("timezone", "auto"),
        }
        # Keep it only if every extra word (state, country) matches something about the place
        haystack = " ".join([place["admin1"], place["country"], place["country_code"],
                             _state_code(place)]).lower()
        if all(word in haystack for word in extra):
            places.append(place)

    return places[:max_results]


def label(place):
    """Readable name like "San Jose, California, United States"."""
    return ", ".join(p for p in [place["name"], place["admin1"], place["country"]] if p)


# Lets users type "Austin, TX" instead of "Austin, Texas"
_US_STATES = {
    "Alabama": "AL", "Alaska": "AK", "Arizona": "AZ", "Arkansas": "AR", "California": "CA",
    "Colorado": "CO", "Connecticut": "CT", "Delaware": "DE", "Florida": "FL", "Georgia": "GA",
    "Hawaii": "HI", "Idaho": "ID", "Illinois": "IL", "Indiana": "IN", "Iowa": "IA",
    "Kansas": "KS", "Kentucky": "KY", "Louisiana": "LA", "Maine": "ME", "Maryland": "MD",
    "Massachusetts": "MA", "Michigan": "MI", "Minnesota": "MN", "Mississippi": "MS",
    "Missouri": "MO", "Montana": "MT", "Nebraska": "NE", "Nevada": "NV", "New Hampshire": "NH",
    "New Jersey": "NJ", "New Mexico": "NM", "New York": "NY", "North Carolina": "NC",
    "North Dakota": "ND", "Ohio": "OH", "Oklahoma": "OK", "Oregon": "OR", "Pennsylvania": "PA",
    "Rhode Island": "RI", "South Carolina": "SC", "South Dakota": "SD", "Tennessee": "TN",
    "Texas": "TX", "Utah": "UT", "Vermont": "VT", "Virginia": "VA", "Washington": "WA",
    "West Virginia": "WV", "Wisconsin": "WI", "Wyoming": "WY", "District of Columbia": "DC",
}


def _state_code(place):
    if place["country_code"] == "US":
        return _US_STATES.get(place["admin1"], "")
    return ""
