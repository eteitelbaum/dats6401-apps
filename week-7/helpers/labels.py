# Labels for charts and menus in maoist_topics_app.py.
import pandas as pd

ACTIONS = {  # mapping of action types based on column names
    "armed_assault": "Armed assault",
    "arrest": "Arrest",
    "bombing": "Bombing",
    "infrastructure": "Infrastructure attack",
    "surrender": "Surrender",
    "seizure": "Seizure",
    "abduction": "Abduction",
}


def topic_name(t: int, topic_info: pd.DataFrame) -> str:
    """'3: set, ablaze, construction, vehicles, road' — or the outlier bin."""
    if t == -1:
        return "Outliers (no topic)"
    words = topic_info.loc[topic_info["topic"] == t, "top_words"].iloc[0]
    return f"{t}: {words}"
