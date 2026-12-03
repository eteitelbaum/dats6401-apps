# app.py — DATS 6401 midterm: Maoist violence in India, 2005–2016 (SATP coded data)
# Run from the repo root:  streamlit run midterm/app.py
from pathlib import Path

import folium
import geopandas as gpd
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium
import matplotlib.pyplot as plt
from wordcloud import WordCloud
from helpers import (filter_rows, class_breaks, map_view, legend_html, heat_table, drop_rare_rows, heatmap,
                     PERPETRATORS, ACTION_LABELS, TARGET_LABELS)

DATA = Path(__file__).resolve().parent / "data"

# --- Data --------------------------------------------------------------------
# the 2011 district IDs, the join key for the map
KEYS = ["pc11_state_id", "pc11_district_id"]

@st.cache_data
def load_incidents() -> pd.DataFrame:
    # IDs are text with leading zeros ("07"); read as numbers they would not match the boundaries
    return pd.read_csv(DATA / "satp_incidents.csv", dtype={k: str for k in KEYS})

@st.cache_data
def load_term_counts() -> pd.DataFrame:
    return pd.read_csv(DATA / "term_counts.csv")

@st.cache_data
def load_districts() -> gpd.GeoDataFrame:
    """641 simplified 2011 districts with population (SHRUG); for drawing only."""
    return gpd.read_file(DATA / "districts_2011.geojson")

@st.cache_data
def load_state_lines() -> str:
    """2011 state outlines as GeoJSON text, drawn over the districts.
    Mainland only: Lakshadweep (31) and the Andaman and Nicobar Islands (35) have no incidents."""
    states = gpd.read_file(DATA / "states_2011.geojson")
    return states[~states["pc11_state_id"].isin(["31", "35"])].to_json()

incidents = load_incidents()
term_counts = load_term_counts()
districts = load_districts()
state_lines = load_state_lines()

# ---Title ---------------------------------------------------------------------
first, last = int(incidents["year"].min()), int(incidents["year"].max())

st.set_page_config(page_title="Maoist Violence in India", layout="wide")
st.title(f"Maoist Violence in India, {first}–{last}") # so that if I add years the title updates automatically

# --- Tabs --------------------------------------------------------------------
tab_map, tab_heat, tab_text, tab_about = st.tabs(
    ["Map", "Over Time", "Words", "About"], on_change="rerun", key="tab")

# --- Sidebar: shared filters first, tab-only controls below -------------------
measure = "Incidents"     # defaults, for tabs that don't show these controls
rows_by = "Action type"
share = False

with st.sidebar:
    state = st.selectbox("State", ["All states"] + sorted(incidents["state"].unique()))

    years = st.slider("Years", min_value=first, max_value=last, value=(first, last))

    perp_label = st.radio("Action taker", list(PERPETRATORS), horizontal=True)
    perpetrator = PERPETRATORS[perp_label]   # "Maoist", "Security", or None for all

    if tab_map.open:
        measure = st.radio("Map shows", ["Incidents", "Incidents per 100,000 people per year"])

    if tab_heat.open:
        rows_by = st.radio("Heatmap rows", ["Action type", "Directed at"])
        share = st.radio("Show", ["Count", "Share of each year's incidents"]) != "Count"

# --- Filter rows based on selected state, years and perpetrator ----------------

inc = filter_rows(incidents, state, years, perpetrator)
words = filter_rows(term_counts, state, years, perpetrator)

st.sidebar.caption(f"{len(inc):,} incidents selected")   # display number of incidents selected for reference

# --- Tab content --------------------------------------------
with tab_map:
    # the map is the slowest part of the app: build it only while its tab is open
    if tab_map.open:
        per_year = measure != "Incidents"
        st.subheader("Incidents per 100,000 people per year, by district" if per_year
                     else "Incidents by district")

        # --- Step 2: count the selected incidents in each district ---------------------
        by_district = inc.groupby(KEYS).size().rename("incidents").reset_index()
        n_unmatched = inc["pc11_district_id"].isna().sum()

        # --- Step 3: attach the counts to every district; annual rate per 100,000 --------
        n_years = years[1] - years[0] + 1
        rates = districts.merge(by_district, on=KEYS, how="left")
        rates["incidents"] = rates["incidents"].fillna(0).astype(int)
        # per year, so the rate doesn't grow with the number of years on the slider
        rates["rate"] = (rates["incidents"] / rates["population"] / n_years * 100_000).round(2)
        rates["population"] = rates["population"].astype("Int64")   # whole people; Int64 allows missing

        # --- Step 4: which districts to draw -------------------------------------------
        if state == "All states":
            # mainland only: Lakshadweep (31) and the Andaman and Nicobar Islands (35) have no incidents
            show = rates[~rates["pc11_state_id"].isin(["31", "35"])]
        else:
            # the selected state's 2011 ID(s); Telangana incidents carry Andhra Pradesh's,
            # since Telangana was part of Andhra Pradesh in 2011
            ids = incidents.loc[incidents["state"] == state, "pc11_state_id"].dropna().unique()
            show = rates[rates["pc11_state_id"].isin(ids)]

        # the column the colors come from, only for districts with incidents;
        # districts with none stay light grey (zero is not "low")
        value = "rate" if per_year else "incidents"
        show = show.assign(color_value=show[value].where(show["incidents"] > 0))

        if show["color_value"].isna().all():
            st.warning("None of the selected incidents could be placed in a district.")
        else:
            # quantiles: about equal numbers of districts per color
            bins = class_breaks(show["color_value"], decimals=2 if per_year else 0)
            # only the columns the map uses, to keep what the browser loads small
            geo = show[["pc11_district_id", "district_name", "incidents", "rate", "population",
                        "geometry"]].to_json()

            # center and zoom that fit the districts shown. (Leaflet's fit_bounds zoomed out too far:
            # it measures the map before Streamlit widens it.) map_view takes total_bounds in
            # (lon, lat) order and returns the center as [lat, lon], the order folium wants.
            MAP_HEIGHT = 700
            center, zoom = map_view(show.total_bounds, height=MAP_HEIGHT)

            # light grey basemap; zoom_snap allows zoom levels between whole steps
            m = folium.Map(location=center, zoom_start=zoom, zoom_snap=0.25, tiles="Esri.WorldGrayCanvas")

            choropleth = folium.Choropleth(
                geo_data=geo,
                data=show, columns=["pc11_district_id", "color_value"],
                key_on="feature.properties.pc11_district_id",
                bins=bins,
                fill_color="OrRd", fill_opacity=0.8,
                line_color="#999999", line_weight=0.3,
                nan_fill_color="#eeeeee", nan_fill_opacity=0.6,
            )
            # folium's legend spaces classes by value, squashing the low ones (1 ... 732), so remove
            # it and draw one with equal-width boxes above the map, using the same colors
            colors = [choropleth.color_scale.rgb_hex_str(x) for x in bins[:-1]]
            for key in list(choropleth._children):
                if key.startswith("color_map"):
                    del choropleth._children[key]
            choropleth.add_to(m)

            # hover tooltips, attached to the colored layer itself rather than to an invisible
            # second copy of the districts (as in Week 10): half as much for the browser to load.
            # Both measures plus population, so a high rate can be checked against its count
            folium.GeoJsonTooltip(
                fields=["district_name", "incidents", "rate", "population"],
                aliases=["District", "Incidents", "Per 100,000 people per year", "Population (2011)"],
                localize=True,   # thousands separators
            ).add_to(choropleth.geojson)

            # state outlines on top; not interactive, so hovering still reaches the districts
            folium.GeoJson(state_lines, interactive=False,
                           style_function=lambda f: {"fill": False, "color": "#555555", "weight": 1}).add_to(m)

            # returned_objects=[]: panning and zooming the map doesn't rerun the whole app
            st.markdown(legend_html(bins, colors, measure, decimals=2 if per_year else 0),
                        unsafe_allow_html=True)
            st_folium(m, height=MAP_HEIGHT, use_container_width=True, returned_objects=[])

            period = f"{years[0]}–{years[1]}" if n_years > 1 else str(years[0])
            if per_year:
                what = (f"incidents per 100,000 people (2011 Census) per year, averaged over {period}. "
                        "Rates in districts with small populations can rest on a few incidents; "
                        "hover for the count")
            else:
                what = f"number of incidents, {period}"
            st.caption(
                f"Each district's color is its {what}. Colors are {len(bins) - 1} quantile classes "
                "of the districts with at least one incident; light grey: no incidents in the selection.")

        st.caption(f"{n_unmatched} of the {len(inc):,} selected incidents have no matched district "
                   "and are not counted on the map.")

        label = "rates" if per_year else "numbers of incidents"
        with st.expander(f"Table: the 10 districts with the highest {label}"):
            top = show.sort_values(value, ascending=False).head(10)
            st.dataframe(top[["district_name", "incidents", "rate", "population"]].rename(columns={
                             "district_name": "District", "incidents": "Incidents",
                             "rate": "Per 100,000 per year", "population": "Population (2011)"}),
                         hide_index=True)

with tab_heat:
    st.subheader("Action types by year" if rows_by == "Action type" else "Who actions were directed at, by year")

    ROW_SETS = {"Action type": ACTION_LABELS, "Directed at": TARGET_LABELS}
    labels = ROW_SETS[rows_by]

    if inc.empty:
        st.warning("No incidents for this state and period.")
    else:
        counts, totals = heat_table(inc, labels, years)

        # with one perpetrator chosen, drop rows that hardly apply to it (e.g., bombings by security forces)
        dropped = pd.Series(dtype=int)
        if perpetrator is not None:
            counts, dropped = drop_rare_rows(counts, len(inc))

        st.plotly_chart(heatmap(counts, totals, share, rows_by))

        if not dropped.empty:
            listed = ", ".join(f"{name} ({n})" for name, n in dropped.items())
            st.caption(f"Not shown, each in under 1% of the {len(inc):,} incidents selected: {listed}.")

    if not inc.empty:
        what = "action types (up to three)" if rows_by == "Action type" else "targets (up to two)"
        st.caption(
            f"Each cell counts the incidents in that row. An incident can have several "
            f"{what}, so a year's column can add up to more than its number of incidents"
            + (", and shares to more than 100%." if share else ".")
            + " Darker means more incidents; the color does not show who took the action."
            + (" Shares are of each year's incidents; hover for the count behind each one, since a share "
               "in a small state can rest on a few incidents. Blank cells are years with no incidents."
               if share else ""))

with tab_text:
    st.subheader("Most common words in incident summaries")

    if words.empty:
        st.warning("No incidents for this state and period.") 
    else:
        freq = words.groupby("term")["count"].sum().nlargest(20)   # top 20 words

        wc = WordCloud(width=420, height=280, background_color="white",
                       colormap="GnBu", random_state=42).generate_from_frequencies(freq.to_dict())

        fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
        freq.sort_values().plot.barh(ax=axes[0], color="#2E6E8E")
        axes[0].set_ylabel("")
        axes[0].set_title("Sorted bars")
        axes[1].imshow(wc); axes[1].axis("off")
        axes[1].set_title("Word cloud")
        plt.tight_layout()
        st.pyplot(fig)  

with tab_about:
    # numbers computed from the data, so the text stays right if the data are rebuilt
    n_incidents = len(incidents)
    n_unplaced = int(incidents["pc11_district_id"].isna().sum())

    st.subheader("About this app")
    st.markdown(f"""
This app explores **{n_incidents:,} incidents** in India's Maoist (Naxalite) insurgency, {first}–{last}.
Each incident is a short report from the [South Asia Terrorism Portal](https://www.satp.org) (SATP).
A team of human coders read every report and recorded who acted, what they did, against whom, and where.

The filters in the sidebar (state, years, action taker) apply to every tab.

- **Map:** incidents by 2011 Census district, as a count or per 100,000 people per year.
- **Over Time:** what kind of incident, by year, as counts or as shares of each year's incidents.
- **Words:** the most common words in the incident reports.
""")

    st.markdown("#### How the incidents were coded")
    st.markdown("""
- **Action taker:** Maoists, security forces, or unknown.
- **Action type:** armed assault, bombing, infrastructure attack, abduction, arrest, surrender, or seizure.
  An incident can have up to three, so a year's column on the Over Time tab can add up to more than its number of incidents.
- **Target:** civilians, security forces, Maoists, government officials, and others. An incident can have up to two.
- **Location:** the state and district named in the report.

These are human codes, not model predictions. The coding manual is in the
[code-satp repository](https://github.com/eteitelbaum/code-satp) (`documentation/`).
""")

    st.markdown("#### Placing incidents in districts")
    st.markdown(f"""
SATP's district names do not always match the 2011 Census: spellings differ, and some districts were
split after 2011 (Chhattisgarh in 2012, Telangana in 2014). A crosswalk matches each coded state–district
name to a 2011 district. **{n_unplaced} incidents ({n_unplaced / n_incidents:.1%})** could not be matched.
They are left off the map but are counted on the other tabs.

District rates use 2011 Census population, so they are only approximate for later years.
""")

    st.markdown("#### Sources and licenses")
    st.markdown("""
- **SATP coded data:** Teitelbaum, Emmanuel, Mohiddin Bacha Shaik, and Shiva Chakrabarty Sharma. 2026.
  "The Limits and Promise of Automated Event Coding: Evidence from the South Asia Terrorism Portal."
  SSRN Working Paper. [doi:10.2139/ssrn.6163986](https://dx.doi.org/10.2139/ssrn.6163986). CC BY 4.0.
- **Incident reports:** South Asia Terrorism Portal, under its [terms of use](https://www.satp.org/disclaimer).
  The app stores only word counts, not the report text.
- **District boundaries and population:** SHRUG v2.2, from the 2011 Census of India.
  Asher, Sam, Tobias Lunt, Ryu Matsuura, and Paul Novosad. 2021. "Development Research at High Geographic
  Resolution: An Analysis of Night-Lights, Firms, and Poverty in India Using the SHRUG Open Data Platform."
  *World Bank Economic Review* 35(4). [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/):
  the map layers may not be used commercially.
- **Basemap:** Esri World Gray Canvas.
""")

    st.markdown("#### Rebuilding the data")
    st.markdown("""
The files in `midterm/data/` are built by two scripts. `prep_data.py` makes the incident table and word counts
from the code-satp data. `prep_boundaries.py` simplifies the SHRUG boundaries. Simplified borders can be off
by up to about 2 km; they are for drawing only. `midterm/data/README.md` lists every file.

Built for DATS 6401, Visualization of Complex Data, George Washington University.
""")
