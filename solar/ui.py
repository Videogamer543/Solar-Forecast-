"""HTML pieces Streamlit has no widget for (styled by assets/style.css)."""
from html import escape


def clock(t):
    return f"{t:%I %p}".lstrip("0")


def clock_range(start, end):
    """ "8 to 11 AM", or "10 AM to 1 PM" when it crosses noon."""
    first = f"{start:%I}".lstrip("0") if f"{start:%p}" == f"{end:%p}" else clock(start)
    return f"{first} to {clock(end)}"


def answer(headline, detail):
    return f'<h1 class="sf-answer">{escape(headline)}</h1><p class="sf-detail">{escape(detail)}</p>'


def dark_panel(columns=11):
    """The panel before a forecast: no light on it yet."""
    cells = '<div class="sf-cell"></div>' * columns
    return (f'<div class="sf-panel" style="--n:{columns}" aria-hidden="true">'
            f'<div class="sf-frame"><div class="sf-cells">{cells}</div></div></div>')


def lit_panel(hours, window):
    """Tomorrow's kWh by hour. `hours` has time and kWh; `window` is (start, end, kWh) or None."""
    top = hours["kWh"].max()
    cells, labels, best = [], [], []
    for i, row in enumerate(hours.itertuples()):
        in_window = window is not None and window[0] <= row.time < window[1]
        if in_window:
            best.append(i)
        cls = " sf-best" if in_window else ""
        cells.append(f'<div class="sf-cell{cls}" style="--h:{82 * row.kWh / top:.1f}%;--i:{i}">'
                     f'<div class="sf-fill"></div><div class="sf-value">{row.kWh:.1f}</div></div>')
        number, half = clock(row.time).split()
        labels.append(f'<div class="sf-hour{cls}">{number}<span>{half}</span></div>')
    bracket = ""
    if best:
        bracket = (f'<div class="sf-window" style="grid-column:{best[0] + 1} / {best[-1] + 2}">'
                   "Best for big chores</div>")
    spoken = ", ".join(f"{clock(r.time)} {r.kWh:.1f}" for r in hours.itertuples())
    return (f'<div class="sf-panel" style="--n:{len(hours)}" role="img" '
            f'aria-label="Solar output by hour tomorrow, in kWh: {spoken}">'
            f'<div class="sf-frame"><div class="sf-cells">{"".join(cells)}</div></div>'
            f'<div class="sf-hours">{"".join(labels)}{bracket}</div>'
            '<p class="sf-scale">kWh your panels should make in the hour starting at each time</p></div>')


def facts(items):
    """Row of (label, value, explanation)."""
    return '<dl class="sf-facts">' + "".join(
        f"<div><dt>{escape(label)}</dt><dd><strong>{escape(value)}</strong><small>{escape(note)}</small></dd></div>"
        for label, value, note in items) + "</dl>"
