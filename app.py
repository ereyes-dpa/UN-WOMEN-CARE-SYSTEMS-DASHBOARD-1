
import streamlit as st
import pandas as pd
import pydeck as pdk
import plotly.express as px

st.set_page_config(
    page_title="UN Women Care Systems Dashboard",
    page_icon="🌍",
    layout="wide"
)

# --------------------------------------------------
# STYLE
# --------------------------------------------------
st.markdown("""
<style>
.main {padding-top: 1rem;}
[data-testid="metric-container"]{
    background:#111827;
    border:1px solid #1f2937;
    border-radius:12px;
    padding:12px;
}
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# DATA
# --------------------------------------------------
@st.cache_data
def load_data():
    return (
        pd.read_parquet("processed/master.parquet"),
        pd.read_parquet("processed/hex_summary.parquet"),
        pd.read_parquet("processed/cluster_summary.parquet"),
        pd.read_parquet("processed/kpi_summary.parquet")
    )

master, hex_summary, cluster_summary, kpi = load_data()


hex_summary = hex_summary.copy()

max_score = hex_summary["accessibility_score"].max()

hex_summary["r"] = (
    255 *
    hex_summary["accessibility_score"]
    / max_score
).astype(int)

hex_summary["g"] = 120

hex_summary["b"] = (
    255 -
    (
        255 *
        hex_summary["accessibility_score"]
        / max_score
    )
).astype(int)

hex_summary["color"] = hex_summary.apply(
    lambda r: [
        int(r["r"]),
        int(r["g"]),
        int(r["b"]),
        180
    ],
    axis=1
)

# --------------------------------------------------
# COLORS
# --------------------------------------------------
COLOR_MAP = {
    "education": [33,150,243],
    "health": [244,67,54],
    "childcare": [255,193,7],
    "financial": [76,175,80],
    "commercial": [156,39,176],
    "other": [120,120,120]
}

master = master.copy()
master["color"] = master["care_type"].map(COLOR_MAP)
master["color"] = master["color"].apply(
    lambda x: x if isinstance(x, list) else [120,120,120]
)

# --------------------------------------------------
# HEADER
# --------------------------------------------------
st.title("🌍 UN Women Care Systems Dashboard")
st.caption("Spatial analysis of care-supporting infrastructure • Quezon City, Philippines")

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------
st.sidebar.title("Map Controls")

map_mode = st.sidebar.selectbox(
    "Visualization",
    [
        "Accessibility",
        "Density Heatmap",
        "Hotspots",
        "3D Density",
        "Points"
    ]
)

care_types = sorted(master["care_type"].dropna().unique())

selected = st.sidebar.multiselect(
    "Care Types",
    care_types,
    default=care_types
)

filtered = master[master["care_type"].isin(selected)]

st.sidebar.markdown("---")
st.sidebar.markdown("""
### Legend

🔵 Education

🔴 Health

🟡 Childcare

🟢 Financial

🟣 Commercial

⚪ Other
""")

# --------------------------------------------------
# KPI
# --------------------------------------------------
row = kpi.iloc[0]

c1,c2,c3,c4,c5,c6 = st.columns(6)

c1.metric("Facilities", f"{int(row['total_facilities']):,}")
c2.metric("Education", f"{int(row['education_facilities']):,}")
c3.metric("Health", f"{int(row['health_facilities']):,}")
c4.metric("Childcare", f"{int(row['childcare_facilities']):,}")
c5.metric("Clusters", f"{int(row['clusters_detected']):,}")
c6.metric("Hexagons", f"{int(row['hexagons']):,}")

# --------------------------------------------------
# MAP
# --------------------------------------------------
st.markdown("## Spatial Analysis")

view_state = pdk.ViewState(
    latitude=14.676,
    longitude=121.0437,
    zoom=11.8,
    pitch=35,
    bearing=15
)

layers = []

if map_mode == "Points":

    layers.append(
        pdk.Layer(
            "ScatterplotLayer",
            data=filtered,
            get_position='[lon, lat]',
            get_fill_color='color',
            get_radius=25,
            radius_min_pixels=2,
            radius_max_pixels=6,
            opacity=0.55,
            pickable=True,
            auto_highlight=True
        )
    )

elif map_mode == "Density Heatmap":

    layers.append(
        pdk.Layer(
            "HeatmapLayer",
            data=filtered,
            get_position='[lon, lat]',
            get_weight=1,
            opacity=0.9
        )
    )

elif map_mode == "Hotspots":

    hotspot = filtered[filtered["cluster"] >= 0]

    layers.append(
        pdk.Layer(
            "ScatterplotLayer",
            data=hotspot,
            get_position='[lon, lat]',
            get_radius=40,
            get_fill_color=[255,50,50,160],
            pickable=True
        )
    )

elif map_mode == "3D Density":

    layers.append(
        pdk.Layer(
            "HexagonLayer",
            data=filtered,
            get_position='[lon, lat]',
            radius=250,
            elevation_scale=8,
            extruded=True,
            coverage=1
        )
    )

else:

    layers.append(
        pdk.Layer(
            "ColumnLayer",
            data=hex_summary,
            get_position='[center_lon, center_lat]',
            get_elevation='accessibility_score',
            elevation_scale=12,
            radius=180,
            extruded=True,
            pickable=True,
            get_fill_color="color"
        )
    )

tooltip = {
    "html": """
    <div style="background:#111827;padding:10px;border-radius:8px;color:white;">
        <b>{name}</b><br/>
        Care Type: {care_type}<br/>
        Category: {category}
    </div>
    """
}

deck = pdk.Deck(
    map_style="road",
    initial_view_state=view_state,
    layers=layers,
    tooltip=tooltip
)

st.pydeck_chart(deck, use_container_width=True)

# --------------------------------------------------
# CHARTS
# --------------------------------------------------
col1, col2 = st.columns(2)

with col1:
    care_counts = filtered["care_type"].value_counts().reset_index()
    care_counts.columns = ["Care Type", "Count"]
    fig = px.pie(care_counts, names="Care Type", values="Count",
                 title="Facilities by Care Type")
    st.plotly_chart(fig, use_container_width=True)

with col2:
    top_cat = filtered["category"].value_counts().head(15).reset_index()
    top_cat.columns = ["Category", "Count"]
    fig = px.bar(top_cat, x="Category", y="Count",
                 title="Top Categories")
    st.plotly_chart(fig, use_container_width=True)

st.markdown("## Cluster Analysis")

top_clusters = cluster_summary.sort_values(
    "facilities", ascending=False
).head(15)

fig = px.bar(
    top_clusters,
    x="cluster",
    y="facilities",
    title="Largest Facility Clusters"
)

st.plotly_chart(fig, use_container_width=True)

st.markdown("## Accessibility Distribution")

fig = px.histogram(
    hex_summary,
    x="accessibility_score",
    nbins=25,
    title="Accessibility Score Distribution"
)

st.plotly_chart(fig, use_container_width=True)

st.markdown("## Downloads")

d1,d2,d3 = st.columns(3)

with d1:
    st.download_button(
        "Master Dataset",
        master.to_csv(index=False),
        "master.csv"
    )

with d2:
    st.download_button(
        "Hex Summary",
        hex_summary.to_csv(index=False),
        "hex_summary.csv"
    )

with d3:
    st.download_button(
        "Cluster Summary",
        cluster_summary.to_csv(index=False),
        "cluster_summary.csv"
    )

st.markdown("---")
st.caption("Built with Streamlit • PyDeck • H3")
