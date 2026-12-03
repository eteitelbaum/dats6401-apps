# DATS 6401 — Streamlit apps

Homework apps for DATS 6401 (Visualization of Complex Data), GWU.

| Week | App | Source |
|---|---|---|
| 1 | Gapminder scatter | [week-1/hw1_app.py](week-1/hw1_app.py) |
| 2 | One question, two encodings | [week-2/hw2_app.py](week-2/hw2_app.py) |
| 3 | PCA explorer: 1970s–80s cars | [week-3/hw3_app.py](week-3/hw3_app.py) |
| 4 | Temporal patterns in strike activity (GDELT) | [week-4/hw4_app.py](week-4/hw4_app.py) |
| 5 | Where and when strikes happen: animated ADM-1 map linked to the time series | [week-5/hw5_app.py](week-5/hw5_app.py) |
| 6 | Where do the defectors go? Party-switching network in India (TCPD) | [week-6/hw6_app.py](week-6/hw6_app.py) |
| 7 | Topics in reports on India's Maoist insurgency (SATP, BERTopic) | [week-7/maoist_topics_app.py](week-7/maoist_topics_app.py) |
| 8 | Brick kilns from space: does a simple model look at the kiln? (SentinelKilnDB) | [week-8/app_kiln_browser.py](week-8/app_kiln_browser.py) |
| Midterm | Maoist violence in India, 2005–2016: district map, coded events over time, words in reports (SATP, SHRUG) | [midterm/app.py](midterm/app.py) |

Run locally: `pip install -r requirements.txt`, then `streamlit run week-N/hwN_app.py`
(week 7: `streamlit run week-7/maoist_topics_app.py`; week 8:
`streamlit run week-8/app_kiln_browser.py`; midterm: `streamlit run midterm/app.py`).

## License

The code is released under the [MIT License](LICENSE).

## Data

The MIT License does not cover the data. The files in `week-*/data/` are derived from
third-party sources and remain under their original terms. Check those terms before
reusing them.

- **Weeks 4–5:** strike events from the [GDELT Project](https://www.gdeltproject.org/).
  Week 5 also uses administrative boundaries from [GADM](https://gadm.org/).
- **Week 6:** the Lok Dhaba election data and the Political Parties of India dataset
  from the Trivedi Centre for Political Data (TCPD), Ashoka University.
- **Week 7:** incident reports on India's Maoist insurgency (2005–2016) from the
  [South Asia Terrorism Portal](https://www.satp.org) (SATP), hand-coded by the team behind
  Teitelbaum, Shaik and Sharma (2026), "The Limits and Promise of Automated Event Coding:
  Evidence from the South Asia Terrorism Portal,"
  [SSRN Working Paper](https://dx.doi.org/10.2139/ssrn.6163986). The codings are released
  under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) in
  [code-satp](https://github.com/eteitelbaum/code-satp). `week-7/data/` contains **no SATP
  text**: only those codings, BERTopic topic assignments and 2-D map coordinates, topic
  words, and word counts by state and year. The incident summaries themselves are covered by
  SATP's [terms of use](https://www.satp.org/disclaimer). `week-7/fit_satp.py` rebuilds the
  data files from a local copy of `code-satp`; it also needs `bertopic` and
  `sentence-transformers`, which the deployed app does not.
- **Week 8:** Sentinel-2 image tiles and kiln labels from SentinelKilnDB (Mondal et al.,
  NeurIPS 2025 Datasets & Benchmarks), distributed on
  [Hugging Face](https://huggingface.co/datasets/SustainabilityLabIITGN/SentinelKilnDB) under
  CC BY-NC 4.0 (the [project repo](https://github.com/rishabh-mondal/SENTINELKILNDB_NeurIPS_2025)
  lists CC BY-NC-SA 4.0). `week-8/data/` holds files derived from the dataset's test split:
  a 1,481-tile sample of the images, tile and box tables, and a logistic regression trained on
  64×64 grayscale versions of the tiles. They are shared under CC BY-NC-SA 4.0, for
  non-commercial use only. `week-8/kiln_prep.ipynb` rebuilds them from `test/test.parquet`
  (608 MB, not included).
- **Midterm:** the same SATP codings as week 7 (CC BY 4.0), plus 2011 Census district and
  state boundaries and population from [SHRUG](https://www.devdatalab.org/shrug) v2.2
  (Asher, Lunt, Matsuura and Novosad 2021), under
  [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/): the boundary files
  are for non-commercial use only. `midterm/data/` contains **no SATP text**: the codings
  (without the report summaries or the coders' free-text damage descriptions) and word
  counts by state, year and action taker. `midterm/data/README.md` lists every file;
  `midterm/prep_data.py` and `midterm/prep_boundaries.py` rebuild them from local copies of
  `code-satp` and SHRUG.
- **Weeks 1–3:** example datasets that ship with the plotting libraries used.
