# import libraries
from pathlib import Path
import pandas as pd
import networkx as nx
import streamlit as st
import streamlit.components.v1 as components
from networkx.algorithms.community import greedy_modularity_communities, modularity
from pyvis.network import Network
from switching_helpers import (
    FAMILY_COLORS, NET_COLORS, COMMUNITY_COLORS, COMMUNITY_OTHER, EDGE_COLOR,
    node_color, show_legend,
)

# import the data

## path to the data folder
DATA = Path(__file__).parent / "data" / "switching"

## loading function with caching
@st.cache_data
def load_data():
    switches = pd.read_csv(DATA / "switches.csv")
    parties = pd.read_csv(DATA / "parties.csv")
    return switches, parties

## load the data
switches, parties = load_data()
parties["name"] = parties["name"].fillna(parties["abbrev"]) # fill missing parties with party abbreviation

# app layout and titles
st.set_page_config(page_title="Party Switching", layout="wide")
st.title("Where Do the Defectors Go? Party Switching in India")
st.caption("Arrows show candidates moving from one party to another between elections, 1963-2023.")

# sidebar controls

state_options = ["All states"] + sorted(switches["state"].unique())

house = st.sidebar.radio(
    "Filter by house", 
    ["Both", "Lok Sabha", "Vidhan Sabha"])
state = st.sidebar.selectbox(
    "State", state_options,
    format_func=lambda s: s.replace("_", " "),  # show "Uttar Pradesh", keep "Uttar_Pradesh" as the value
)
year_min, year_max = st.sidebar.slider(
    "Years",
    min_value=int(switches["year"].min()),
    max_value=int(switches["year"].max()),
    value=(2010, 2023),
)
independents = st.sidebar.checkbox("Include independents")
color_by = st.sidebar.radio(
    "Color parties by",
    ["Party family", "Net gain", "Community"],
)
# different default threshold for all of India and for a single state, which has far
# fewer switchers; a separate key for each keeps two independent sliders
national = state == "All states"
min_n = st.sidebar.slider(
    "Minimum switchers per arrow", 1, 20,
    value=5 if national else 2,
    key="min_n_national" if national else "min_n_state",
)

## motivation text in sidebar
st.sidebar.markdown(
    """
Indian politicians change parties often. Between 1963 and 2023,
a little over one in four candidates who ran for Vidhan Sabha (state assembly) and 
Lok Sabha (national parliament) elections more than once ran for a different party 
than the last time. 

This app allows you to explore this phenomenon with an interactive network graph. Use the 
radio buttons to see which parties attract defectors and which lose them (net gain) and
which parties trade candidates with each other (communities). You can also pick a state from the dropdown
to see its party system up close, explore a different time period, or change the minimum number of 
defectors. On the chart itself you can hover a party or an arrow for its numbers, and **drag** a party to 
pull its connections apart.

The data come from the Lok Dhaba election data and the Political Parties of India dataset, 
Trivedi Centre for Political Data (TCPD), Ashoka University.  
"""
)

# filter the data
f = switches[switches["year"].between(year_min, year_max)]

if house != "Both":
    f = f[f["house"] == house]

if state != "All states":
    f = f[f["state"] == state]

if not independents: 
    f = f[~f["involves_ind"]]

# building the edges
edges = (f.groupby(["from_id", "to_id"])
    .size()
    .reset_index(name="n"))

edges = edges[edges["n"] >= min_n]

# node measures
out_flow = edges.groupby("from_id")["n"].sum() # candidates lost by party
in_flow = edges.groupby("to_id")["n"].sum() # candidates gained by party

nodes = pd.DataFrame({"out": out_flow, "in": in_flow}).fillna(0).astype(int)
nodes["net"] = nodes["in"] - nodes["out"]
nodes["total"] = nodes["in"] + nodes["out"]

# create lookup dictionaires
abbrev = dict(zip(parties["party_id"], parties["abbrev"]))
name = dict(zip(parties["party_id"], parties["name"]))
family = dict(zip(parties["party_id"], parties["family"]))
total = nodes["total"].to_dict()
gained = nodes["in"].to_dict()
lost = nodes["out"].to_dict()
net_gain = nodes["net"].to_dict()

# build the graph
G = nx.DiGraph() # build a directed graph
for u, v, n in zip(edges["from_id"], edges["to_id"], edges["n"]):
    G.add_edge(u, v, weight=n)

# stop if there are zero arrows
if G.number_of_nodes() == 0:
    st.warning("No arrows at these settings. Lower the minimum number of switchers or widen the years.")
    st.stop()

# detect communities (without independents bc the link to every party)
IND_ID = 10809
G_comm = G.subgraph([p for p in G.nodes() if p != IND_ID])
comms = greedy_modularity_communities(G_comm, weight="weight")
Q = modularity(G_comm, comms, weight="weight")

# lookup: party -> community number
community = {}
for i, c in enumerate(comms):
    for p in c:
        community[p] = i

# legend labels: the six largest communities, named after their two busiest parties
community_legend = {}
for i, c in enumerate(comms[:6]):                                   # the six largest communities
    top = sorted(c, key=lambda p: total[p], reverse=True)[:2]       # the two busiest parties
    label = ", ".join(abbrev[p] for p in top)                       # for example "INC, BJP"
    community_legend[label] = COMMUNITY_COLORS[i]
if len(comms) > 6:
    community_legend["Smaller communities"] = COMMUNITY_OTHER

# draw the graph with PyVis
net = Network(height="550px", width="100%", directed=True,
              bgcolor="#ffffff", font_color="#222222",
              cdn_resources="in_line", notebook=False)

for p in G.nodes():
    net.add_node(
        p,
        label=abbrev[p],
        size=10 + 1.5 * total[p] ** 0.5,
        color=node_color(p, color_by, net_gain, family, community),
        title=(f"{name[p]}\n"
               f"Family: {family[p]}\n"
               f"In: {gained[p]}   Out: {lost[p]}   Net: {net_gain[p]:+}"),
    )

for u, v, d in G.edges(data=True):
    net.add_edge(u, v, value=d["weight"], color=EDGE_COLOR,
                 title=f"{abbrev[u]} → {abbrev[v]}: {d['weight']} switchers")

# adjust settings to load faster and stop jiggling
net.set_options("""
{
  "physics": {
    "solver": "forceAtlas2Based",
    "forceAtlas2Based": {
      "gravitationalConstant": -80,
      "centralGravity": 0.01,
      "springLength": 120,
      "damping": 0.6,
      "avoidOverlap": 0.3
    },
    "minVelocity": 2,
    "stabilization": {"iterations": 300}
  },
  "edges": {"smooth": {"type": "curvedCW", "roundness": 0.15},
            "scaling": {"min": 1, "max": 8}}
}
""")

# send the graph to the page
components.html(net.generate_html(notebook=False), height=570)

# legend
if color_by == "Net gain":
    show_legend("Net gain", NET_COLORS)
elif color_by == "Party family":
    show_legend("Party family", FAMILY_COLORS)
else:
    show_legend("Community", community_legend)

# summary numbers for the current selection
c1, c2, c3, c4 = st.columns(4)
c1.metric("Switches in this selection", f"{len(f):,}")
c2.metric("Parties shown", G.number_of_nodes())
c3.metric("Communities", len(comms))
c4.metric("Modularity Q", f"{Q:.2f}")

# notes on the data
st.caption(
    "Party families are the author's grouping, not TCPD's: Congress breakaways and "
    "Janata successors count as regional parties, and \"Small & local\" parties are "
    "those the Election Commission never recognized. Only candidates who run again "
    "are visible, and a renamed or merged party shows up as a switch. Communities "
    "are detected without independents and change with the filters."
)
