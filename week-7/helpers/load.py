# Data loaders for maoist_topics_app.py. Files are written by fit_satp.py.
import json
from pathlib import Path

import pandas as pd
import streamlit as st

DATA = Path(__file__).parent.parent / "data"   # week-7/data


@st.cache_data
def load_points():
    return pd.read_csv(DATA / "satp_points.csv")  # coded data with BERTopic's topics and UMAP positions


@st.cache_data
def load_topic_info():
    return pd.read_csv(DATA / "topic_info.csv")  # topic, count, label, top_words (from BERTopic)


@st.cache_data
def load_topic_words():
    return pd.read_csv(DATA / "topic_words.csv")  # top 10 words per topic


@st.cache_data
def load_term_counts():
    return pd.read_csv(DATA / "term_counts.csv", dtype={"scope": str})  # word counts, all and per topic


@st.cache_data
def load_state_year():
    return pd.read_csv(DATA / "term_counts_state_year.csv")  # word counts per state x year (frequency tab)


@st.cache_data
def load_sweep():
    return pd.read_csv(DATA / "fit_sweep.csv")  # sensitivity check


@st.cache_data
def load_params():
    return json.loads((DATA / "fit_params.json").read_text())  # settings for the model run


@st.cache_data
def load_stopwords():
    return (DATA / "satp_stopwords.txt").read_text().split()  # custom SATP stop words
