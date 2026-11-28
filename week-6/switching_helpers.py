# switching_helpers.py — colors and helper functions for switching_app.py
import streamlit as st


# ---- Color schemes ------------------------------------------------------------
# Party family and net gain use Okabe–Ito (color-blind safe). Communities use
# Paul Tol's "light" palette so their colors don't look like party families.

## color by party family
FAMILY_COLORS = {
    "BJP": "#E69F00",                    # orange (saffron)
    "Congress": "#0072B2",               # blue
    "Janata (historical)": "#009E73",    # bluish green
    "Left": "#D55E00",                   # vermillion
    "Regional parties": "#CC79A7",       # reddish purple
    "Small & local parties": "#CCCCCC",  # light grey
    "Independent": "#888888",            # darker grey
}

## color by net gain: green-purple (ColorBrewer PRGn ends, color-blind safe),
## chosen so gainers and losers aren't read as BJP saffron or Congress blue
NET_COLORS = {
    "Net gainer": "#1B7837",   # dark green
    "Even": "#CCCCCC",         # light grey
    "Net loser": "#762A83",    # dark purple
}

## color by community: the six largest get a color, the rest grey
COMMUNITY_COLORS = ["#77AADD", "#EE8866", "#44BB99", "#FFAABB", "#BBCC33", "#EEDD88"]
COMMUNITY_OTHER = "#DDDDDD"

## edges
EDGE_COLOR = "#B0B0B0"


# ---- Functions ----------------------------------------------------------------

def net_group(net):
    """Turn a party's net gain (in - out) into a category for NET_COLORS."""
    if net > 0:
        return "Net gainer"
    if net < 0:
        return "Net loser"
    return "Even"


def node_color(p, color_by, net_gain, family, community):
    """Hex color for party p, depending on the "Color parties by" radio button.

    p:         party ID
    color_by:  "Net gain", "Party family" or "Community"
    net_gain:  dictionary {party ID: in - out}
    family:    dictionary {party ID: party family}
    community: dictionary {party ID: community number, 0 = largest}
    """
    if color_by == "Net gain":
        return NET_COLORS[net_group(net_gain[p])]
    if color_by == "Party family":
        return FAMILY_COLORS[family[p]]
    # community: the six largest get a color; the rest, and independents
    # (left out of community detection), are grey
    i = community.get(p)
    if i is not None and i < len(COMMUNITY_COLORS):
        return COMMUNITY_COLORS[i]
    return COMMUNITY_OTHER


def show_legend(title, colors):
    """Draw a one-line color legend under the network.

    title:  text shown in bold before the entries, e.g. "Color: party family"
    colors: dictionary of {label: hex color}, e.g. {"BJP": "#E69F00", ...}

    PyVis networks have no legend of their own, so this draws one with Streamlit:
    a small colored dot followed by its label, for each entry.
    """
    items = "".join(
        f'<span style="display:inline-flex; align-items:center; margin-right:16px;">'
        f'<span style="width:12px; height:12px; border-radius:50%; background:{hex_};'
        f' border:1px solid #999; display:inline-block; margin-right:6px;"></span>'
        f"{label}</span>"
        for label, hex_ in colors.items()
    )
    st.markdown(f"**{title}:** {items}", unsafe_allow_html=True)
