# Maoist Violence in India, 2005–2016

DATS 6401 midterm. A multi-tab Streamlit app on 9,921 incidents in India's Maoist insurgency, hand-coded from South Asia Terrorism Portal (SATP) reports.

## Tabs

The sidebar filters (state, year range, action taker) apply to every tab.

| Tab | Data type | What it shows |
|---|---|---|
| **Map** | Spatial | Folium choropleth of 2011 Census districts. Shows incidents, or incidents per 100,000 people per year. |
| **Over Time** | Time series | Plotly heatmap of coded action types or targets (rows) by year (columns). Shows counts, or shares of each year's incidents. |
| **Words** | Text | Top 20 words in the incident reports, as a sorted bar chart beside a word cloud. |
| **About** | — | Coding scheme, district matching, sources, licenses and citations. |

## Running it

From the repository root, with Python 3.12:

```bash
pip install -r requirements.txt
streamlit run midterm/app.py
```

The app reads only the files in `midterm/data/`, which are committed. You don't need to rebuild them to run the app.

## Files

| File | Purpose |
|---|---|
| `app.py` | The app: data loading, sidebar filters, and the four tabs |
| `helpers.py` | Filtering, map class breaks, map view and legend, and heatmap table and figure |
| `prep_data.py` | Builds `satp_incidents.csv` and `term_counts.csv` from the code-satp data, and adds 2011 district IDs |
| `prep_boundaries.py` | Builds simplified 2011 district and state boundaries, with population, from SHRUG |
| `data/README.md` | Every data file: contents, source, license |

The prep scripts read from local copies of the code-satp repository and SHRUG 2.2 (paths at the top of each script). The SATP report text is not stored here, under SATP's terms of use; `term_counts.csv` keeps only word counts.

## Accessibility

- **Color:** sequential ColorBrewer scales (OrRd for the map and heatmap, a single blue for the bars). Districts with no incidents are light grey and labeled in the legend.
- **Map legend:** drawn above the map with equal-width boxes and explicit class ranges, instead of Folium's default scale.
- **Captions:** each chart has a caption that says how to read it: classification scheme and number of classes, incidents left out, and why heatmap columns can sum to more than the number of incidents.
- **Tooltips:** map tooltips give the district, count, rate and population. Heatmap tooltips give the count behind each share.
- **Redundant encoding:** the sorted bars carry the same data as the word cloud.

## Sources

- SATP coded data: Teitelbaum, Shaik and Sharma (2026), CC BY 4.0.
- District boundaries and population: SHRUG v2.2 (Asher, Lunt, Matsuura and Novosad 2021), from the 2011 Census of India. CC BY-NC-SA 4.0.

Full citations are on the app's About tab and in `data/README.md`.

## Use of AI

I built this app with Claude Code (Anthropic's coding assistant, running Claude Opus 5.5) in VS Code. I decided what the app shows and how it looks, and I ran and checked every change in the app.

- **Planning:** I talked through the design with Claude: which data types to use, how the midterm differs from the Week 9–10 map assignment, and what each tab should show. Claude wrote up the plan from those discussions.
- **Data preparation:** Claude wrote `prep_data.py` and `prep_boundaries.py` at my direction. It also helped me choose and download the SHRUG files and check their license.
- **App code:** We built the app one piece of functionality at a time. For the title, the shared filters, the `filter_rows()` helper and parts of the map tab, Claude left blanks for me to fill in, then checked my code. I adapted the Words tab from my Week 7 app with Claude's guidance. Claude wrote other parts directly, at my request: the count/share toggle, the action-taker filter, the map's zoom, its incidents-vs-rate toggle and legend, and a fix so the map builds only while its tab is open. I made the design calls, such as the "Action taker" and "Directed at" labels and the map dropping the island territories.
- **Text:** Claude drafted the About tab and this README. I reviewed and edited them.
- **Learning:** I used Claude to explain code as we went: pandas and Streamlit functions, and pandas compared with dplyr.
