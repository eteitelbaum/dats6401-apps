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

Run locally: `pip install -r requirements.txt`, then `streamlit run week-N/hwN_app.py`.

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
- **Weeks 1–3:** example datasets that ship with the plotting libraries used.
