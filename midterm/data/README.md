# Midterm Data

Built by the two prep scripts in `midterm/`; rerun them to rebuild.

| File | Contents | Built by | Source and license |
|---|---|---|---|
| `satp_incidents.csv` | One row per incident (9,921): every coded column except the two free-text ones (the summary and the coders' description of property damage), plus 2011 district IDs (`pc11_state_id`, `pc11_district_id`; 99 incidents unmatched) from `code-satp/location-labeling/data/district_crosswalk.csv` | `prep_data.py` | SATP coded data (Teitelbaum, Shaik and Sharma 2026), CC BY 4.0 |
| `term_counts.csv` | Word counts per state × year × perpetrator | `prep_data.py` | Derived from SATP summaries; no text stored |
| `satp_stopwords.txt` | Custom stop words used for the counts | `prep_data.py` | — |
| `districts_2011.geojson` | 641 simplified 2011 districts with population | `prep_boundaries.py` | SHRUG 2.2, CC BY-NC-SA 4.0 |
| `states_2011.geojson` | 35 simplified 2011 states | `prep_boundaries.py` | SHRUG 2.2, CC BY-NC-SA 4.0 |

**SATP text.** The incident summaries come from the South Asia Terrorism Portal and are covered by its terms of use (https://www.satp.org/disclaimer), so they are not stored here. `prep_data.py` reads them from the `code-satp` repository.

**SHRUG.** The boundaries and population are derived from SHRUG and carry its license: attribution, non-commercial, share-alike. Cite:

- Asher, Sam, Tobias Lunt, Ryu Matsuura, and Paul Novosad. 2021. "Development Research at High Geographic Resolution: An Analysis of Night-Lights, Firms, and Poverty in India Using the SHRUG Open Data Platform." *World Bank Economic Review* 35(4).
- Office of the Registrar General and Census Commissioner, India. 2011. Census of India. Accessed via SHRUG v2.2, December 2, 2026.

**Simplified boundaries are for drawing only.** Simplification moves borders by up to about 2 km. Spatial joins use the full-detail SHRUG polygons.
