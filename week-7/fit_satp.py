"""Fit BERTopic on SATP incident summaries and write text-free files for the Week 7 app.

Run from the repo root:
    .venv/bin/python week-7/fit_satp.py                    # default min_topic_size=50
    .venv/bin/python week-7/fit_satp.py --min-topic-size 30

Reads:  ~/Documents/code-satp/data/satp_clean.csv  (SATP text; never copied here)

Writes, safe to commit (no summary text):
    week-7/data/satp_points.csv   one row per incident: topic, 2-D UMAP x/y, coded fields
    week-7/data/topic_info.csv    one row per topic: size, label, top words
    week-7/data/topic_words.csv   top c-TF-IDF words per topic, with weights
    week-7/data/term_counts.csv   top word counts, corpus-wide and per topic, two stop-word settings
    week-7/data/term_counts_state_year.csv  word counts per state x year (English + SATP stop words removed)
    week-7/data/satp_stopwords.txt  the custom SATP stop words, so the app can show them
    week-7/data/fit_params.json   model and parameter settings, for captions
    week-7/data/fit_sweep.csv     how topics/outliers change with the HDBSCAN settings

Writes, local only (gitignored; the saved model stores representative documents, i.e. raw text):
    week-7/local/satp_embeddings.npy
    week-7/local/bertopic_model/
"""

import argparse
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from bertopic import BERTopic
from hdbscan import HDBSCAN
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer
from umap import UMAP

SATP_CSV = Path.home() / "Documents/code-satp/data/satp_clean.csv"
HERE = Path(__file__).resolve().parent
OUT = HERE / "data"
LOCAL = HERE / "local"

EMBEDDING_MODEL = "all-MiniLM-L6-v2"
SEED = 42

ACTIONS = ["armed_assault", "arrest", "bombing", "infrastructure",
           "surrender", "seizure", "abduction"]
KEEP_COLS = ["incident_number", "first_action", *ACTIONS,
             "perpetrator", "state", "district", "year"]

# Words in a large share of summaries that say little about what happened
# (district appears in 91% of summaries, police 63%, cpi 68%), plus boilerplate.
# Action words such as "arrested", "killed" and "surrendered" are kept on purpose.
SATP_STOP_WORDS = sorted([
    "district", "police", "maoist", "maoists", "cpi", "cadre", "cadres",
    "village", "said", "area", "station", "identified", "near", "alias",
    "limits", "including",
])

TOPIC_UMAP = dict(n_neighbors=15, n_components=5, min_dist=0.0, metric="cosine")
MAP_UMAP = dict(n_neighbors=15, n_components=2, min_dist=0.1, metric="cosine")
N_TOPIC_WORDS = 10
N_TERMS = 30

def embed(docs: list[str]) -> np.ndarray:
    """Encode the summaries once and cache them; reuse the cache when it matches."""
    path = LOCAL / "satp_embeddings.npy"
    if path.exists():
        cached = np.load(path)
        if cached.shape[0] == len(docs):
            print(f"Using cached embeddings: {path}")
            return cached
    model = SentenceTransformer(EMBEDDING_MODEL)
    emb = model.encode(docs, show_progress_bar=True)
    np.save(path, emb)
    return emb

# get counts for bar chart
def top_terms(texts: pd.Series, stop_words: list[str], n: int) -> pd.DataFrame:
    cv = CountVectorizer(stop_words=stop_words)
    X = cv.fit_transform(texts)
    counts = pd.Series(X.sum(axis=0).A1, index=cv.get_feature_names_out())
    top = counts.sort_values(ascending=False).head(n)
    return pd.DataFrame({"term": top.index, "count": top.values})


def state_year_counts(df: pd.DataFrame, stop_words: list[str]) -> pd.DataFrame:
    """Word counts for every state x year, so the app can sum any year range.

    Long format (state, year, term, count). Only words used in at least 5
    incidents are kept, which keeps the file small; zero counts are dropped.
    """
    cv = CountVectorizer(stop_words=stop_words, min_df=5)
    X = cv.fit_transform(df["incident_summary"].astype(str))
    terms = cv.get_feature_names_out()
    frames = []
    for (state, year), idx in df.groupby(["state", "year"]).indices.items():
        counts = X[idx].sum(axis=0).A1
        keep = counts > 0
        frames.append(pd.DataFrame({"state": state, "year": year,
                                    "term": terms[keep], "count": counts[keep]}))
    return pd.concat(frames, ignore_index=True)


def sweep(reduced: np.ndarray, first_action: pd.Series) -> pd.DataFrame:
    """Re-cluster the same reduced embeddings under other HDBSCAN settings.

    Shows the trade-off between a big outlier bin and one giant catch-all topic.
    purity = share of clustered incidents whose topic's most common first_action
    matches their own.
    """
    rows = []
    for method in ["eom", "leaf"]:
        for size in [15, 30, 50, 100]:
            lab = HDBSCAN(min_cluster_size=size, cluster_selection_method=method).fit_predict(reduced)
            s = pd.Series(lab)
            sizes = s[s != -1].value_counts()
            ct = pd.crosstab(lab[lab != -1], first_action[lab != -1])
            rows.append({
                "selection": method, "min_topic_size": size, "n_topics": len(sizes),
                "outlier_share": round((s == -1).mean(), 4),
                "largest_topic_share": round(sizes.iloc[0] / len(s), 4),
                "first_action_purity": round(ct.max(axis=1).sum() / ct.values.sum(), 4),
            })
    return pd.DataFrame(rows)


def main(min_topic_size: int) -> None:
    OUT.mkdir(exist_ok=True)
    LOCAL.mkdir(exist_ok=True)

    df = pd.read_csv(SATP_CSV)
    df = df[df["incident_summary"].notna()].reset_index(drop=True)
    # spelling variants in satp_clean.csv (4 incidents)
    df["state"] = df["state"].replace(
        {"Andhra pradesh": "Andhra Pradesh", "Kerela": "Kerala", "New Delhi": "Delhi"})
    docs = df["incident_summary"].astype(str).tolist()
    print(f"{len(docs)} incidents")

    embeddings = embed(docs)

    topic_model = BERTopic(
        embedding_model=SentenceTransformer(EMBEDDING_MODEL),
        umap_model=UMAP(**TOPIC_UMAP, random_state=SEED),
        hdbscan_model=HDBSCAN(min_cluster_size=min_topic_size, metric="euclidean",
                              cluster_selection_method="eom", prediction_data=True),
        vectorizer_model=CountVectorizer(
            stop_words=list(ENGLISH_STOP_WORDS) + SATP_STOP_WORDS, min_df=2),
        verbose=True,
    )
    topics, _ = topic_model.fit_transform(docs, embeddings=embeddings)
    topic_model.save(LOCAL / "bertopic_model", serialization="safetensors",
                     save_ctfidf=True, save_embedding_model=EMBEDDING_MODEL)

    xy = UMAP(**MAP_UMAP, random_state=SEED).fit_transform(embeddings)

    # same 5-D reduction BERTopic clustered on, re-clustered under other settings
    sweep(topic_model.umap_model.embedding_, df["first_action"]).to_csv(
        OUT / "fit_sweep.csv", index=False)

    # --- satp_points.csv: coded fields + topic + map coordinates, no text
    points = df[KEEP_COLS].copy()
    # one incident lacks a number; nullable Int64 keeps the rest from becoming floats
    points["incident_number"] = points["incident_number"].astype("Int64")
    points["topic"] = topics
    points["x"], points["y"] = xy[:, 0].round(4), xy[:, 1].round(4)
    points.to_csv(OUT / "satp_points.csv", index=False)

    # --- topic_info.csv and topic_words.csv
    info = topic_model.get_topic_info()[["Topic", "Count", "Name"]]
    info.columns = ["topic", "count", "label"]
    rows = []
    for t in info["topic"]:
        for rank, (word, weight) in enumerate(topic_model.get_topic(t)[:N_TOPIC_WORDS], 1):
            rows.append({"topic": t, "rank": rank, "word": word, "weight": round(weight, 5)})
    words = pd.DataFrame(rows)
    info["top_words"] = info["topic"].map(
        words.groupby("topic")["word"].apply(lambda w: ", ".join(w[:5])))
    info.to_csv(OUT / "topic_info.csv", index=False)
    words.to_csv(OUT / "topic_words.csv", index=False)

    # --- term_counts.csv: word counts for the frequency view
    texts = df["incident_summary"].astype(str)
    settings = {"english": list(ENGLISH_STOP_WORDS),
                "english+satp": list(ENGLISH_STOP_WORDS) + SATP_STOP_WORDS}
    frames = []
    for name, sw in settings.items():
        f = top_terms(texts, sw, N_TERMS)
        frames.append(f.assign(scope="all", stop_words=name))
        for t in sorted(set(topics)):
            f = top_terms(texts[np.array(topics) == t], sw, N_TERMS)
            frames.append(f.assign(scope=str(t), stop_words=name))
    terms = pd.concat(frames)[["scope", "stop_words", "term", "count"]]
    terms.to_csv(OUT / "term_counts.csv", index=False)

    state_year_counts(df, settings["english+satp"]).to_csv(
        OUT / "term_counts_state_year.csv", index=False)

    (OUT / "satp_stopwords.txt").write_text("\n".join(SATP_STOP_WORDS) + "\n")

    outliers = int((np.array(topics) == -1).sum())
    params = {
        "fitted_on": date.today().isoformat(),
        "n_incidents": len(docs),
        "n_topics": int(info["topic"].ne(-1).sum()),
        "n_outliers": outliers,
        "outlier_share": round(outliers / len(docs), 4),
        "embedding_model": f"sentence-transformers/{EMBEDDING_MODEL}",
        "min_topic_size": min_topic_size,
        "topic_umap": TOPIC_UMAP,
        "map_umap": MAP_UMAP,
        "seed": SEED,
        "hdbscan_selection": "eom",
        "ctfidf_stop_words": "sklearn english + satp_stopwords.txt",
    }
    (OUT / "fit_params.json").write_text(json.dumps(params, indent=2) + "\n")

    print(f"\n{params['n_topics']} topics; {outliers} outliers "
          f"({params['outlier_share']:.1%}). Files written to {OUT}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-topic-size", type=int, default=50)
    main(ap.parse_args().min_topic_size)
