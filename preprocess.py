# ============================================================
# preprocess.py
# UN Women Care Systems Dashboard
# ============================================================

import pandas as pd
import geopandas as gpd
import h3
from pathlib import Path
from sklearn.cluster import DBSCAN

# ============================================================
# CONFIG
# ============================================================

DATA_DIR = Path("data")
OUTPUT_DIR = Path("processed")

OUTPUT_DIR.mkdir(exist_ok=True)

POI_FILE = DATA_DIR / "quezon_city_poi.geojson"
EDU_FILE = DATA_DIR / "quezon_city_education.geojson"

H3_RESOLUTION = 8

# ============================================================
# LOAD DATA
# ============================================================

print("Loading data...")

poi = gpd.read_file(POI_FILE)
education = gpd.read_file(EDU_FILE)

print(f"POI records: {len(poi):,}")
print(f"Education records: {len(education):,}")

# ============================================================
# STANDARDIZE CATEGORY
# ============================================================

def create_category(row):

    if pd.notna(row.get("amenity")):
        return str(row["amenity"]).lower()

    if pd.notna(row.get("shop")):
        return f"shop:{row['shop']}".lower()

    if pd.notna(row.get("tourism")):
        return f"tourism:{row['tourism']}".lower()

    if pd.notna(row.get("man_made")):
        return f"manmade:{row['man_made']}".lower()

    return "other"


poi["category"] = poi.apply(
    create_category,
    axis=1
)

education["category"] = (
    education["amenity"]
    .fillna("education")
    .astype(str)
    .str.lower()
)

# ============================================================
# CARE TYPES
# ============================================================

CARE_MAP = {

    # Education
    "school": "education",
    "kindergarten": "education",
    "college": "education",
    "university": "education",

    # Health
    "hospital": "health",
    "clinic": "health",
    "pharmacy": "health",
    "doctors": "health",

    # Childcare
    "childcare": "childcare",

    # Social
    "social_facility": "social",

    # Commercial
    "restaurant": "commercial",
    "cafe": "commercial",
    "fast_food": "commercial",
    "marketplace": "commercial",

    # Financial
    "bank": "financial",
    "atm": "financial"
}

poi["care_type"] = (
    poi["category"]
    .map(CARE_MAP)
    .fillna("other")
)

education["care_type"] = "education"

# ============================================================
# DATASET SOURCE
# ============================================================

poi["dataset"] = "poi"
education["dataset"] = "education"

# ============================================================
# ACCESSIBILITY WEIGHTS
# ============================================================

WEIGHTS = {

    "kindergarten": 5,
    "school": 4,
    "college": 3,
    "university": 3,

    "hospital": 5,
    "clinic": 4,
    "pharmacy": 2,
    "doctors": 3,

    "childcare": 5,

    "restaurant": 1,
    "cafe": 1,

    "bank": 1,
    "atm": 1
}

poi["accessibility_weight"] = (
    poi["category"]
    .map(WEIGHTS)
    .fillna(0)
)

education["accessibility_weight"] = (
    education["category"]
    .map(WEIGHTS)
    .fillna(4)
)

# ============================================================
# MERGE
# ============================================================

print("Merging datasets...")

master = pd.concat(
    [poi, education],
    ignore_index=True
)

# ============================================================
# CLEANING
# ============================================================

print("Cleaning records...")

master = master.drop_duplicates(
    subset=[
        "name",
        "lat",
        "lon"
    ]
)

master = master[
    master["lat"].between(14.50, 14.90)
]

master = master[
    master["lon"].between(120.90, 121.20)
]

master = master.reset_index(drop=True)

print(f"Final records: {len(master):,}")

# ============================================================
# H3 INDEXING
# ============================================================

print("Generating H3 cells...")

master["h3_8"] = master.apply(
    lambda row: h3.latlng_to_cell(
        row["lat"],
        row["lon"],
        H3_RESOLUTION
    ),
    axis=1
)

# ============================================================
# HEX SUMMARY
# ============================================================

print("Creating hex summaries...")

hex_summary = (
    master.groupby("h3_8")
    .agg(
        facility_count=("name", "count"),
        accessibility_score=(
            "accessibility_weight",
            "sum"
        )
    )
    .reset_index()
)

hex_summary["care_density"] = (
    hex_summary["accessibility_score"]
    /
    hex_summary["facility_count"]
)

# polygon boundary

hex_summary["boundary"] = (
    hex_summary["h3_8"]
    .apply(
        lambda h: [
            [lng, lat]
            for lat, lng
            in h3.cell_to_boundary(h)
        ]
    )
)

# centroid

hex_summary["center"] = (
    hex_summary["h3_8"]
    .apply(h3.cell_to_latlng)
)

hex_summary["center_lat"] = (
    hex_summary["center"]
    .apply(lambda x: x[0])
)

hex_summary["center_lon"] = (
    hex_summary["center"]
    .apply(lambda x: x[1])
)

hex_summary.drop(
    columns=["center"],
    inplace=True
)

# ============================================================
# HOTSPOT DETECTION
# ============================================================

print("Running DBSCAN clustering...")

coords = master[
    ["lat", "lon"]
].values

dbscan = DBSCAN(
    eps=0.002,
    min_samples=10
)

master["cluster"] = (
    dbscan.fit_predict(coords)
)

# ============================================================
# CLUSTER SUMMARY
# ============================================================

cluster_summary = (
    master[
        master["cluster"] >= 0
    ]
    .groupby("cluster")
    .agg(
        facilities=("name", "count"),
        mean_lat=("lat", "mean"),
        mean_lon=("lon", "mean")
    )
    .reset_index()
)

# ============================================================
# KPI SUMMARY
# ============================================================

kpi_summary = pd.DataFrame([{

    "total_facilities":
        len(master),

    "education_facilities":
        (
            master["care_type"]
            == "education"
        ).sum(),

    "health_facilities":
        (
            master["care_type"]
            == "health"
        ).sum(),

    "childcare_facilities":
        (
            master["care_type"]
            == "childcare"
        ).sum(),

    "commercial_facilities":
        (
            master["care_type"]
            == "commercial"
        ).sum(),

    "clusters_detected":
        cluster_summary.shape[0],

    "hexagons":
        len(hex_summary)
}])

# ============================================================
# EXPORT
# ============================================================

print("Saving outputs...")

master.to_parquet(
    OUTPUT_DIR / "master.parquet",
    index=False
)

hex_summary.to_parquet(
    OUTPUT_DIR / "hex_summary.parquet",
    index=False
)

master.to_parquet(
    OUTPUT_DIR / "hotspots.parquet",
    index=False
)

cluster_summary.to_parquet(
    OUTPUT_DIR / "cluster_summary.parquet",
    index=False
)

kpi_summary.to_parquet(
    OUTPUT_DIR / "kpi_summary.parquet",
    index=False
)

# ============================================================
# SUMMARY
# ============================================================

print("\nDone.")
print("\nGenerated files:")

print(" - master.parquet")
print(" - hex_summary.parquet")
print(" - hotspots.parquet")
print(" - cluster_summary.parquet")
print(" - kpi_summary.parquet")

print(f"\nTotal facilities: {len(master):,}")
print(f"Clusters detected: {cluster_summary.shape[0]}")
print(f"Hexagons generated: {len(hex_summary):,}")