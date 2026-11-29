# an app to explore topics in SATP reports of maoist violence
import matplotlib.pyplot as plt
import plotly.express as px
import streamlit as st
from wordcloud import WordCloud

from helpers.labels import ACTIONS, topic_name
from helpers.load import (load_params, load_points, load_state_year, load_stopwords,
                          load_sweep, load_term_counts, load_topic_info, load_topic_words)

st.set_page_config(page_title="Maoist Violence Topics", layout="wide")
st.title("Modeling Topics in Reports on Maoist Violence in India")

# --- Data --------------------------------------------------------------------
points, topic_info, topic_words = load_points(), load_topic_info(), load_topic_words()
term_counts, sweep, params, satp_stopwords = (
    load_term_counts(), load_sweep(), load_params(), load_stopwords())
counts = load_state_year()

# --- Tabs --------------------------------------------------------------------
tab_freq, tab_topics, tab_map, tab_about = st.tabs(
    ["Frequency", "Topics", "Embedding map", "About"], on_change="rerun", key="tab")

# --- Sidebar: different controls for each tab ---------------------------------
year, state = "All years", "All states"   # defaults, for tabs that don't show these controls
selected = None
color_by = "first_action"

with st.sidebar:
    if tab_freq.open:
        year = st.select_slider("Year", ["All years"] + list(range(2005, 2017)))
        state = st.selectbox("State", ["All states"] + sorted(counts["state"].unique()))
    if tab_topics.open or tab_map.open:
        topic_options = [None] + topic_info["topic"].tolist()   # None = all incidents
        selected = st.selectbox(
            "Topic",
            topic_options,
            format_func=lambda t: "All incidents" if t is None else topic_name(t, topic_info),
        )
    if tab_map.open:
        radio_labels = {"first_action": "Main action type", "topic": "BERT model topic",
                        "perpetrator": "Perpetrator", "state": "State"}
        color_by = st.radio("Color the map by", list(radio_labels),
                            format_func=lambda c: radio_labels[c])

# The incidents in the current topic selection; the Topics and map tabs use this.
sel = points if selected is None else points[points["topic"] == selected]

# --- Tab content -------------------------------------------------------------
with tab_freq:
    st.subheader("Top 20 words in SATP incident summaries")

    rows = counts if year == "All years" else counts.query("year == @year")  # year slider filter
    if state != "All states":
        rows = rows.query("state == @state") # state filter

    if rows.empty:
        st.warning("No incidents for this state and period.") 
    else:
        freq = rows.groupby("term")["count"].sum().nlargest(20)   # top 20 words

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

with tab_topics:
    st.subheader("Topics BERTopic found in 9,921 incident summaries")

    c1, c2 = st.columns(2)
    c1.metric("Topics", params["n_topics"])
    c2.metric("Outliers (no topic)", f"{params['outlier_share']:.0%}")

    st.dataframe(topic_info[["topic", "count", "top_words"]], hide_index=True)

    if selected is None:
        st.info("Pick a topic in the dropdown menu to see its words and action types.")
    else:
        words = topic_words.query("topic == @selected").set_index("word")["weight"]
        mix = sel[list(ACTIONS)].mean().rename(ACTIONS) * 100

        fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
        words.sort_values().plot.barh(ax=axes[0], color="#2E6E8E")
        axes[0].set_title("Top words (c-TF-IDF weight)"); axes[0].set_ylabel("")
        mix.sort_values().plot.barh(ax=axes[1], color="#5a6672")
        axes[1].set_title("Action type labels (% of incidents)"); axes[1].set_ylabel("")
        plt.tight_layout()
        st.pyplot(fig)
        st.caption("Incidents can have several action types, so the bars can add up to more than 100%.")

with tab_map:
    st.subheader("Each dot is one incident, placed by the meaning of its summary")

    legend_titles = {"first_action": "Main action type (human-coded)", "topic": "BERT model topic",
                     "perpetrator": "Perpetrator (human-coded)", "state": "State"}
    u = params["map_umap"]

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.scatter(points["x"], points["y"], s=2, color="lightgrey")          # all incidents
    colors = {"Maoist": "#d62728", "Security": "#1f77b4", "Unknown": "#7f7f7f",   # red, blue, grey
              "Civilians": "#2ca02c", "Non-Maoist Armed Group": "#ff7f0e"}   # green, orange
    for label, grp in sel.groupby(color_by):                               # selection in color
        ax.scatter(grp["x"], grp["y"], s=3, alpha=0.7, label=label, color=colors.get(label))
    ax.legend(title=legend_titles[color_by], markerscale=4, fontsize=8,
              bbox_to_anchor=(1, 1), loc="upper left")
    ax.axis("off")                                                         # UMAP axes have no units
    st.pyplot(fig)
    st.caption(f"Embeddings: {params['embedding_model']}. Projection: UMAP to 2-D "
               f"(n_neighbors={u['n_neighbors']}, min_dist={u['min_dist']}, seed={params['seed']}). "
               "Nearby dots have similar summaries; distances between clusters and cluster sizes are not meaningful.")

with tab_about:
    st.subheader("About")
    st.markdown(f"""
**The questions.** How were events characterized in reporting on India's Maoist insurgency
during its peak years? What do different ways of modeling that reporting capture?

**What I found.**
- **The reporting shifts from violence to policing.** Armed assaults make up 85% of incidents
  in 2005 but about 30% from 2012 on. Arrests rise from 7% to 36–39% of incidents (2012–2015),
  and surrenders from under 5% before 2010 to 12–14% in 2014–2016. Use the year slider on the
  Frequency tab to watch "arrested" and "surrendered" climb.
- **States differ.** Andhra Pradesh stands out for surrenders (21% of its incidents). Bihar is
  dominated by arrests (43%) with almost no surrenders (2%). West Bengal and Maharashtra have
  the highest shares of armed assaults (47% and 49%).
- **The map's clusters line up with the human-coded action types.** Colored by main action type,
  the embedding map separates into fairly clean regions suggesting that summaries of the same kind of event read similarly.
- **BERTopic gives a finer, multidimensional view.** Instead of one topic per action type, it
  splits incidents by action *and* target, rank or group: arrests of commanders vs. arrests in
  joint operations vs. arrests of PLFI members; killings of suspected informers vs. encounters
  with security forces; attacks on schools, railway tracks, mobile towers or panchayat buildings.
  Surrenders and abductions each form a single clean topic.

These are patterns in *reporting*. A rise in arrests and surrenders may reflect changes in
policing, surrender policies and what SATP chose to record, not only changes in the conflict.

**The data.** {params['n_incidents']:,} incidents from India's Maoist insurgency, 2005–2016,
hand-coded by a team of trained coders from incident reports on the
[South Asia Terrorism Portal](https://www.satp.org) (SATP). Each incident has a one- or
two-sentence summary and human codes for action type, perpetrator, target, casualties and
location. To see what the summaries look like, browse SATP's monthly timelines, e.g.
[June 2007](https://www.satp.org/terrorist-activity/india-maoistinsurgency-Jun-2007).
The app shows no summary text, only counts and codes derived from it.

**How each view was made.**
- **Frequency:** summaries split into words; common English words and 16 SATP-specific words
  ({", ".join(satp_stopwords)}) removed; words counted by state and year.
- **Topics:** each summary turned into a 384-number embedding ({params['embedding_model']}),
  reduced to 5 dimensions with UMAP, clustered with HDBSCAN (minimum topic size
  {params['min_topic_size']}), and each cluster labeled by its most distinctive words (c-TF-IDF).
  Incidents that fit no cluster go to the outlier bin ({params['outlier_share']:.0%}).
- **Embedding map:** the same embeddings reduced to 2 dimensions with UMAP for plotting.

**Limits.**
- Word counts depend on which words are removed; a different stop-word list gives a different ranking.
- The word cloud sizes words by area, which readers judge poorly; the bar chart shows the same 20 words.
- Topic results depend on settings. With a minimum topic size of 30, one topic absorbs half the
  incidents and outliers fall to 4%; at 50, the largest topic holds 9% but a quarter are outliers.
- Each incident gets one topic, though 22% have more than one coded action type.
- On the map, nearby dots have similar summaries, but distances between clusters and cluster sizes
  are not meaningful, and a different UMAP seed would draw a different picture.

**Source and citation.** Data and coding: Teitelbaum, Shaik and Sharma (2026), "The Limits and
Promise of Automated Event Coding: Evidence from the South Asia Terrorism Portal,"
[SSRN Working Paper](https://dx.doi.org/10.2139/ssrn.6163986). Incident reports are from SATP;
see its [terms of use](https://www.satp.org/disclaimer).
""")
