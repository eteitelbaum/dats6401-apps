"""Build the midterm app's data files from the SATP coded data.

Run from the repo root:
    .venv/bin/python midterm/prep_data.py

Reads:  ~/Documents/code-satp/data/satp_clean.csv  (SATP text; never copied here)

Writes, safe to commit (no summary text):
    midterm/data/satp_incidents.csv   one row per incident: every coded column except the two text ones
    midterm/data/term_counts.csv      word counts per state x year x perpetrator
    midterm/data/satp_stopwords.txt   the custom SATP stop words, so the app can show them

The summaries are SATP text, covered by SATP's terms of use
(https://www.satp.org/disclaimer), so only text-free files are written here.
The word counts use the same stop words as week-7/fit_satp.py.
"""

from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer

SATP_CSV = Path.home() / "Documents/code-satp/data/satp_clean.csv"
# SATP state-district names -> 2011 Census district IDs (SHRUG), built in code-satp/location-labeling
CROSSWALK = Path.home() / "Documents/code-satp/location-labeling/data/district_crosswalk.csv"
OUT = Path(__file__).resolve().parent / "data"

# Same as week-7/fit_satp.py: words in a large share of summaries that say little
# about what happened, plus boilerplate. Action words ("arrested", "killed") are kept.
SATP_STOP_WORDS = sorted([
    "district", "police", "maoist", "maoists", "cpi", "cadre", "cadres",
    "village", "said", "area", "station", "identified", "near", "alias",
    "limits", "including",
])

# Spelling variants in satp_clean.csv (4 incidents)
# Free-text columns left out of satp_incidents.csv: the summary is SATP's text, and
# value_property_damage is the coders' description of the damage, often copied from it
TEXT_COLUMNS = ["incident_summary", "value_property_damage"]

STATE_FIXES = {"Andhra pradesh": "Andhra Pradesh", "Kerela": "Kerala", "New Delhi": "Delhi"}


def add_district_ids(df: pd.DataFrame) -> pd.DataFrame:
    """Add each incident's 2011 Census district IDs (SHRUG) from the code-satp crosswalk.

    The crosswalk was built on the raw SATP state names, so this runs BEFORE STATE_FIXES.
    Incidents whose district could not be matched get missing IDs (NaN).
    """
    # the IDs are text with leading zeros ("07"): read every column as text
    cw = pd.read_csv(CROSSWALK, dtype=str,
                     usecols=["state", "district", "state_id", "district_id_2011"])
    # use the same column names as districts_2011.geojson, so the app can join on them
    cw = cw.rename(columns={"state_id": "pc11_state_id", "district_id_2011": "pc11_district_id"})

    # left join: keep every incident, matched or not
    out = df.merge(cw, on=["state", "district"], how="left", validate="many_to_one")

    unmatched = out["pc11_district_id"].isna()
    print(f"district IDs: {(~unmatched).sum()} of {len(out)} incidents matched, {unmatched.sum()} unmatched")
    return out


def term_counts(df: pd.DataFrame) -> pd.DataFrame:
    """Word counts for every state x year x perpetrator, so the app can filter
    on any of them and sum the rest.

    Long format (state, year, perpetrator, term, count). Only words used in at
    least 5 incidents are kept; zero counts are dropped.
    """
    stop_words = list(ENGLISH_STOP_WORDS) + SATP_STOP_WORDS
    cv = CountVectorizer(stop_words=stop_words, min_df=5)
    X = cv.fit_transform(df["incident_summary"].astype(str))
    terms = cv.get_feature_names_out()
    frames = []
    groups = df.groupby(["state", "year", "perpetrator"], dropna=False).indices
    for (state, year, perp), idx in groups.items():
        counts = X[idx].sum(axis=0).A1
        keep = counts > 0
        frames.append(pd.DataFrame({"state": state, "year": year, "perpetrator": perp,
                                    "term": terms[keep], "count": counts[keep]}))
    return pd.concat(frames, ignore_index=True)


def main() -> None:
    OUT.mkdir(exist_ok=True)

    df = pd.read_csv(SATP_CSV)
    df = add_district_ids(df)   # before STATE_FIXES: the crosswalk uses the raw state names
    df["state"] = df["state"].replace(STATE_FIXES)
    print(f"{len(df)} incidents read")

    incidents = df.drop(columns=TEXT_COLUMNS)
    incidents.to_csv(OUT / "satp_incidents.csv", index=False)
    print(f"satp_incidents.csv: {len(incidents)} rows, {incidents.shape[1]} columns")

    with_text = df[df["incident_summary"].notna()]
    print(f"{len(df) - len(with_text)} incidents without a summary left out of the word counts")
    terms = term_counts(with_text)
    terms.to_csv(OUT / "term_counts.csv", index=False)
    print(f"term_counts.csv: {len(terms)} rows, {terms['term'].nunique()} distinct words")

    (OUT / "satp_stopwords.txt").write_text("\n".join(SATP_STOP_WORDS) + "\n")


if __name__ == "__main__":
    main()
