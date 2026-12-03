import numpy as np
import pandas as pd
import plotly.express as px

# --- Shared filter -----------------------------------------------------------
# radio label -> value in the perpetrator column (None = no filter)
PERPETRATORS = {"All": None, "Maoists": "Maoist", "Security forces": "Security"}


def filter_rows(df: pd.DataFrame, state: str, years: tuple[int, int],
                perpetrator: str | None = None) -> pd.DataFrame:
    """Rows in the selected state, year range and perpetrator.
    Works on any table with state, year and perpetrator columns."""
    out = df[df["year"].between(years[0], years[1])]
    if state != "All states":
        out = out[out["state"] == state]
    if perpetrator is not None:
        out = out[out["perpetrator"] == perpetrator]
    return out

# -- Column-label dictionary --------------------------------------------------
ACTION_LABELS = {"armed_assault": "Armed assault", "arrest": "Arrest", "bombing": "Bombing",
                 "infrastructure": "Infrastructure attack", "surrender": "Surrender",
                 "seizure": "Seizure", "abduction": "Abduction"}

TARGET_LABELS = {"civilians": "Civilians", "maoist": "Maoists", "government_officials": "Government officials",
                 "security": "Security forces", "private_property": "Private property",
                 "mining_company": "Mining companies", "ngos": "NGOs",
                 "government_infrastructure": "Government infrastructure",
                 "non_maoist_armed_group": "Non-Maoist armed groups", "no_target": "No one (mostly surrenders)"}

# --- Map ---------------------------------------------------------------------
def class_breaks(values: pd.Series, k: int = 5, decimals: int = 1) -> list[float]:
    """Quantile class breaks for the choropleth: k classes with about equal numbers of districts.

    Rounded to `decimals` for a readable legend (0 for counts); the outer edges are rounded
    outward so every value still fits. Repeated edges (few distinct values) are dropped.

    ColorBrewer palettes need at least 3 classes, so when there are too few distinct values
    for that (one or two districts), this falls back to 3 equal classes from 0 to the maximum.
    """
    v = values.dropna()
    scale = 10 ** decimals
    edges = np.round(v.quantile(np.linspace(0, 1, k + 1)).to_numpy(), decimals)
    edges[0] = np.floor(v.min() * scale) / scale
    edges[-1] = np.ceil(v.max() * scale) / scale
    edges = sorted(set(edges.tolist()))
    if len(edges) < 4:
        top = edges[-1]
        edges = [0, round(top / 3, decimals + 1), round(2 * top / 3, decimals + 1), top]
    return edges


def map_view(bounds, height: int, width: int = 800, pad: float = 0.95) -> tuple[list[float], float]:
    """Center [lat, lon] and zoom level that fit `bounds` into a map of height x width pixels.

    `bounds` is geopandas' total_bounds: (minx, miny, maxx, maxy) = (lon, lat, lon, lat).
    Leaflet's own fit_bounds runs before Streamlit widens the map to the page, so it zooms out
    too far; computing the view here avoids that. Web maps use the Mercator projection, so
    latitude is converted to Mercator y before measuring the north-south extent.
    `width` is a guess at the narrowest likely map width; the height usually decides for India.
    """
    minx, miny, maxx, maxy = bounds

    def merc_y(lat):
        return np.log(np.tan(np.pi / 4 + np.radians(lat) / 2))

    # at zoom z the whole world is 256 * 2**z pixels wide: 360 degrees, or 2*pi in Mercator y
    zoom_x = np.log2(pad * width * 360 / (256 * max(maxx - minx, 1e-6)))
    zoom_y = np.log2(pad * height * 2 * np.pi / (256 * max(merc_y(maxy) - merc_y(miny), 1e-6)))
    zoom = min(np.floor(min(zoom_x, zoom_y) * 4) / 4, 10)   # quarter steps (zoom_snap=0.25)

    mid_y = (merc_y(miny) + merc_y(maxy)) / 2
    center_lat = np.degrees(2 * np.arctan(np.exp(mid_y)) - np.pi / 2)
    return [float(center_lat), float((minx + maxx) / 2)], float(zoom)   # [lat, lon] for folium


def legend_html(edges: list[float], colors: list[str], title: str, decimals: int,
                empty_color: str = "#eeeeee") -> str:
    """A legend with one equal-width box per class, plus 'no incidents'.

    folium's own legend spaces the classes by value, so with skewed data (1 to 732) the low
    classes are squashed together. Classes include their lower edge (as folium assigns them);
    for whole-number counts, a class therefore ends one below the next class's start.
    """
    def fmt(x):
        return f"{x:,.{decimals}f}"

    labels = []
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        last = i == len(edges) - 2
        if decimals == 0 and not last:
            hi = hi - 1
        labels.append(fmt(lo) if lo == hi else f"{fmt(lo)}–{fmt(hi)}")

    box = ("<span style='display:inline-block;width:2.2em;height:0.9em;background:{c};"
           "border:1px solid #999;vertical-align:middle;margin-right:0.3em'></span>{t}")
    items = [box.format(c=c, t=t) for c, t in zip(colors, labels)]
    items.append(box.format(c=empty_color, t="No incidents"))
    return (f"<div style='font-size:0.9em'><b>{title}</b>&nbsp;&nbsp; "
            + " &nbsp; ".join(items) + "</div>")


# --- Heatmap -----------------------------------------------------------------
def heat_table(df: pd.DataFrame, labels: dict, years: tuple[int, int]) -> tuple[pd.DataFrame, pd.Series]:
    """Incidents per category (rows) and year (columns), and the number of incidents per year.

    Every year in the range is included; years with no incidents get zeros.
    """
    year_range = range(years[0], years[1] + 1)
    counts = df.groupby("year")[list(labels)].sum().reindex(year_range, fill_value=0)
    totals = df.groupby("year").size().reindex(year_range, fill_value=0)
    return counts.T.rename(index=labels), totals


def drop_rare_rows(counts: pd.DataFrame, n_incidents: int,
                   min_share: float = 0.01) -> tuple[pd.DataFrame, pd.Series]:
    """Drop rows (categories) involved in fewer than min_share of the selected incidents.

    Returns the kept rows, and the dropped rows' totals so the caption can list them.
    """
    row_totals = counts.sum(axis="columns")
    rare = row_totals < min_share * n_incidents
    return counts[~rare], row_totals[rare]


def heatmap(counts: pd.DataFrame, totals: pd.Series, share: bool, row_title: str,
            zmax: float | None = None, title: str | None = None):
    """Category x year heatmap of counts, or of shares of each year's incidents.

    The tooltip always shows the count behind the cell and that year's number of incidents.
    """
    if share:
        # divide each year's column by that year's incidents; a year with none becomes blank (NaN), not 0
        values = counts.div(totals.replace(0, np.nan), axis="columns")
    else:
        values = counts

    # extra numbers for the tooltip: [count, incidents that year] for every cell
    year_totals = np.broadcast_to(totals.to_numpy(), counts.shape)
    custom = np.dstack([counts.to_numpy(), year_totals])

    fig = px.imshow(values, text_auto=".0%" if share else True, aspect="auto",
                    color_continuous_scale="OrRd", zmin=0, zmax=zmax,
                    labels=dict(x="Year", y=row_title,
                                color="Share of incidents" if share else "Incidents"))

    first_lines = "Year: %{x}<br>" + row_title + ": %{y}<br>"
    if share:
        rest = "Share: %{z:.0%}<br>Incidents: %{customdata[0]} of %{customdata[1]}"
    else:
        rest = "Incidents: %{z} (of %{customdata[1]} that year)"
    fig.update_traces(customdata=custom, hovertemplate=first_lines + rest + "<extra></extra>")

    fig.update_xaxes(dtick=1)   # label every year
    if title:
        fig.update_layout(title=title)
    return fig
