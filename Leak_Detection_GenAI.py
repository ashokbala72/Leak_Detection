# Leak_Detection_GenAI_AZURE.py
# Streamlit app for UK Water Leak Detection (SIMULATED DATA) with Azure OpenAI

import io
import zipfile
import os
import json
import time
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

load_dotenv(override=True)

# -----------------------------
# Azure OpenAI client
# -----------------------------
from openai import AzureOpenAI

client = AzureOpenAI(
    api_key=os.getenv("AZURE_OPENAI_API_KEY"),
    api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-12-01-preview"),
    azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
)
DEPLOYMENT_NAME = os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME", "gpt-4o-raj")

# Optional auto-refresh helper
try:
    from streamlit_autorefresh import st_autorefresh  # type: ignore
except Exception:
    st_autorefresh = None

# -----------------------------
# Page Config & CSS
# -----------------------------
st.set_page_config(page_title="UK Water – Leak Detection", page_icon="💧", layout="wide")

PRIMARY = "#0a84ff"
ACCENT = "#00c2a8"
MUTED = "#6b7280"

st.markdown(
    f"""
    <style>
    .kpi-card {{ border-radius: 16px; padding: 16px; background: #0b1220; color: #d1e9ff; border: 1px solid #19223a; }}
    .hero {{ border-radius: 20px; padding: 18px; background: linear-gradient(135deg, {PRIMARY} 0%, {ACCENT} 100%); color: white; }}
    .hero h1 {{ margin:0; font-size: 28px; }}
    .hero p {{ margin:6px 0 0 0; opacity:0.95; }}
    .footer-note {{ color: {MUTED}; font-size: 12px; margin-top: 8px; }}
    .stTabs [data-baseweb="tab"] {{ font-size: 15px; }}
    .big-number {{ font-size: 36px; font-weight: bold; }}
    .pill-ok {{ background:#34d399; padding:2px 6px; border-radius:6px; color:white; }}
    .pill-alert {{ background:#f87171; padding:2px 6px; border-radius:6px; color:white; }}
    </style>
    """,
    unsafe_allow_html=True,
)

# -----------------------------
# Simulation helpers
# -----------------------------
@st.cache_data(show_spinner=False)
def _seasonal_expected(n_points: int, base: float, swing: float, noise: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 2*np.pi, n_points)
    seasonal = base + swing*np.sin(t)
    return np.maximum(seasonal + rng.normal(0, noise, size=n_points), 0.01)

@st.cache_data(show_spinner=False)
def simulate_inputs(
    now_iso: str,
    n_segments: int = 150,
    hours: int = 24,
    freq_min: int = 15,
    leak_fraction: float = 0.08,
    leak_drop_pct: float = 15.0,
    leak_flow_inc_pct: float = 18.0,
    seed: int = 42,
) -> dict:
    """Returns telemetry, metadata, leaks_hist, weather, techs, gis."""
    rng = np.random.default_rng(seed)

    # --- pipe metadata ---
    pipe_materials = ["PVC","Ductile Iron","AC","HDPE"]
    terrain = ["flat","hilly","mixed"]
    demand = ["residential","mixed","commercial"]

    meta_rows = []
    for i in range(n_segments):
        meta_rows.append({
            "segment_id": f"SEG-{i:04d}",
            "pipe_diameter_mm": rng.choice([90,110,160,225,315]),
            "pipe_material": rng.choice(pipe_materials),
            "pipe_age_years": int(rng.uniform(2, 65)),
            "elevation_m": int(rng.normal(80, 35)),
            "terrain_type": rng.choice(terrain),
            "demand_class": rng.choice(demand),
            "zone": f"DMA-{rng.integers(1, 12):02d}",
        })
    meta_df = pd.DataFrame(meta_rows)

    # --- historical leaks ---
    hist_rows = []
    for i in range(n_segments):
        n_leaks = rng.poisson(0.25)
        for _ in range(n_leaks):
            hist_rows.append({
                "segment_id": f"SEG-{i:04d}",
                "leak_date": (pd.Timestamp(now_iso) - pd.Timedelta(days=int(rng.uniform(30, 900)))).date().isoformat(),
                "type": rng.choice(["burst","weeping","joint"]),
            })
    leaks_df = pd.DataFrame(hist_rows)

    # --- weather ---
    periods = int((hours*60)//freq_min)
    base_ts = pd.to_datetime(now_iso) - pd.Timedelta(minutes=freq_min*(periods-1))
    w_rows = []
    for i in range(periods):
        ts = base_ts + pd.Timedelta(minutes=i*freq_min)
        w_rows.append({
            "timestamp": ts,
            "temperature_c": rng.normal(12, 4),
            "rainfall_mm": max(0.0, float(rng.gamma(1.2, 0.7) - 0.4)),
            "flood_warning": rng.choice([0,0,0,1]),
        })
    weather_df = pd.DataFrame(w_rows)

    # --- technicians ---
    tech_rows = []
    skills_pool = ["Leak Repair","Acoustic Logger","PRS","Valve Ops","Chlorination","Traffic Mgmt"]
    certs_pool = ["Water Hygiene","Street Works","Confined Space"]
    bases = ["North","South","East","West","Central"]
    for i in range(22):
        tech_rows.append({
            "technician_id": f"TECH-{i:03d}",
            "name": f"Technician {i:02d}",
            "skills": ", ".join(np.sort(rng.choice(skills_pool, size=rng.integers(2,4), replace=False))),
            "base_location": rng.choice(bases),
            "certifications": ", ".join(np.sort(rng.choice(certs_pool, size=rng.integers(1,3), replace=False))),
        })
    techs_df = pd.DataFrame(tech_rows)

    # --- GIS mapping ---
    gis_rows = []
    for i in range(n_segments):
        gis_rows.append({
            "segment_id": f"SEG-{i:04d}",
            "lat": 51.4 + rng.normal(0, 0.15),
            "lon": -0.2 + rng.normal(0, 0.25),
        })
    gis_df = pd.DataFrame(gis_rows)

    # --- telemetry with leak injection ---
    t_rows = []
    leak_indices = set(rng.choice(range(n_segments), size=max(1, int(leak_fraction*n_segments)), replace=False))
    periods = int((hours*60)//freq_min)
    base_ts = pd.to_datetime(now_iso) - pd.Timedelta(minutes=freq_min*(periods-1))

    for i in range(n_segments):
        seg = f"SEG-{i:04d}"
        base_p = rng.normal(3.3, 0.25)
        base_q = rng.normal(9, 2)
        expected_p = _seasonal_expected(periods, base_p, 0.15, 0.05, int(seed+i))
        expected_q = _seasonal_expected(periods, base_q, 1.8, 0.9, int(seed+i*2))
        for k in range(periods):
            ts = base_ts + pd.Timedelta(minutes=k*freq_min)
            p = expected_p[k]
            q = expected_q[k]
            if i in leak_indices and k > periods//3:
                p = p * (1.0 - leak_drop_pct/100.0)
                q = q * (1.0 + leak_flow_inc_pct/100.0)
            t_rows.append({
                "timestamp": ts,
                "segment_id": seg,
                "pressure_bar": round(float(abs(p + rng.normal(0, 0.03))), 3),
                "expected_pressure_bar": round(float(abs(expected_p[k])), 3),
                "flow_lps": round(float(abs(q + rng.normal(0, 0.25))), 3),
                "expected_flow_lps": round(float(abs(expected_q[k])), 3),
            })
    telemetry_df = pd.DataFrame(t_rows)

    return {
        "telemetry": telemetry_df,
        "metadata": meta_df,
        "leaks_hist": leaks_df,
        "weather": weather_df,
        "techs": techs_df,
        "gis": gis_df,
    }

# -----------------------------
# Analytics helpers
# -----------------------------
@st.cache_data(show_spinner=False)
def compute_deviation(telemetry: pd.DataFrame) -> pd.DataFrame:
    if telemetry.empty:
        return pd.DataFrame()
    df = telemetry.copy().sort_values(["segment_id","timestamp"])  
    df["pressure_dev_pct"] = 100.0 * (
        (df["pressure_bar"] - df["expected_pressure_bar"]) / df["expected_pressure_bar"].clip(lower=0.01)
    )
    df["flow_dev_pct"] = 100.0 * (
        (df["flow_lps"] - df["expected_flow_lps"]) / df["expected_flow_lps"].clip(lower=0.01)
    )
    df["leak_score"] = df["flow_dev_pct"].clip(-50,50).fillna(0) - df["pressure_dev_pct"].clip(-50,50).fillna(0)
    rng = (df["leak_score"].max() - df["leak_score"].min()) or 1.0
    df["leak_probability"] = (df["leak_score"] - df["leak_score"].min()) / rng
    return df

@st.cache_data(show_spinner=False)
def daily_zone_risk(meta: pd.DataFrame, leaks_hist: pd.DataFrame) -> pd.DataFrame:
    if meta.empty:
        return pd.DataFrame()
    out = meta.copy()
    out["risk_index"] = 0.0
    out["risk_index"] += (out.get("pipe_age_years", 0) / 80.0).fillna(0)
    out["risk_index"] += (out.get("pipe_material").fillna("").eq("AC").astype(float) * 0.2)
    out["risk_index"] += (out.get("pipe_diameter_mm", 0) / 600.0).fillna(0) * 0.2
    if isinstance(leaks_hist, pd.DataFrame) and not leaks_hist.empty and "segment_id" in leaks_hist.columns:
        prior = leaks_hist.groupby("segment_id").size().rename("prior_leaks")
        out = out.merge(prior, on="segment_id", how="left")
        out["risk_index"] += (out["prior_leaks"].fillna(0) / 5.0).clip(0, 0.3)
    out["risk_index"] = out["risk_index"].clip(0, 1)
    out["risk_band"] = pd.cut(out["risk_index"], bins=[-0.01,0.33,0.66,1.01], labels=["Low","Medium","High"])
    cols = ["segment_id","risk_index","risk_band","pipe_age_years","pipe_material","pipe_diameter_mm"]
    return out[[c for c in cols if c in out.columns]]

@st.cache_data(show_spinner=False)
def join_with_gis(df: pd.DataFrame, gis: pd.DataFrame) -> pd.DataFrame:
    if df.empty or gis.empty:
        return df
    return df.merge(gis, on="segment_id", how="left")
# -----------------------------
# AI Technician Advisory (Azure OpenAI)
# -----------------------------
def ai_technician_advice(
    work_orders: pd.DataFrame,
    telemetry_scored: pd.DataFrame,
    meta_df: pd.DataFrame,
    weather_df: pd.DataFrame,
    techs_df: pd.DataFrame,
) -> dict:
    """Return JSON: {"work_orders": [{...}], "notes": "..."} using Azure OpenAI."""
    if work_orders is None or work_orders.empty:
        return {}

    # latest per segment
    try:
        latest = telemetry_scored.sort_values("timestamp").groupby("segment_id").tail(1)
    except Exception:
        latest = telemetry_scored.copy()

    latest_small = latest[[c for c in [
        "segment_id","leak_probability","pressure_bar","expected_pressure_bar",
        "flow_lps","expected_flow_lps","pressure_dev_pct","flow_dev_pct"
    ] if c in latest.columns]].copy()

    weather_snap = {}
    if isinstance(weather_df, pd.DataFrame) and not weather_df.empty:
        w = weather_df.tail(1).iloc[0].to_dict()
        for k in ["timestamp","temperature_c","rainfall_mm","flood_warning"]:
            if k in w:
                weather_snap[k] = w[k]

    meta_small = meta_df[[c for c in [
        "segment_id","pipe_diameter_mm","pipe_material","pipe_age_years","elevation_m","terrain_type","demand_class"
    ] if c in meta_df.columns]].copy() if isinstance(meta_df, pd.DataFrame) else pd.DataFrame()

    techs_small = techs_df[[c for c in [
        "technician_id","name","skills","base_location","certifications"
    ] if c in techs_df.columns]].copy() if isinstance(techs_df, pd.DataFrame) else pd.DataFrame()

    wo_small = work_orders[[c for c in [
        "work_order_id","segment_id","priority","leak_probability","status","assigned_to"
    ] if c in work_orders.columns]].copy()

    system_prompt = (
        "You are a UK water utility field operations advisor. "
        "Given live leak likelihoods, pipe context, weather, and technician roster, "
        "for EACH work order recommend precise on-site steps and the best available technician. "
        "Prefer techs with relevant skills (Leak Repair, Acoustic Logger), necessary certifications "
        "(Water Hygiene, Street Works), and reasonable proximity (base_location as a proxy). "
        "Return STRICT JSON matching the schema."
    )

    user_message = {
        "schema": {
            "type": "object",
            "properties": {
                "work_orders": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "work_order_id": {"type":"string"},
                            "segment_id": {"type":"string"},
                            "priority": {"type":"string"},
                            "advice": {"type":"string"},
                            "best_technician_id": {"type":"string"},
                            "why_this_tech": {"type":"string"},
                            "eta_minutes": {"type":"integer"}
                        },
                        "required": ["work_order_id","segment_id","advice","best_technician_id"]
                    }
                },
                "notes": {"type":"string"}
            },
            "required": ["work_orders"]
        },
        "context": {
            "work_orders": wo_small.to_dict(orient="records"),
            "latest_per_segment": latest_small.to_dict(orient="records"),
            "pipe_metadata": meta_small.to_dict(orient="records"),
            "weather_snapshot": weather_snap,
            "technicians": techs_small.to_dict(orient="records")
        },
        "instructions": "Return ONLY JSON (no markdown). One item per work_order_id. Pick best technician."
    }

    try:
    
        resp = client.chat.completions.create(
            model=DEPLOYMENT_NAME,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": json.dumps(user_message, default=str)}

            ],
            temperature=0.2,
            max_tokens=1000
        )
        content = resp.choices[0].message.content
        return json.loads(content) if content else {}
    except Exception as e:
        st.error(f"Azure OpenAI error: {e}")
        return {}

# -----------------------------
# Sidebar – controls
# -----------------------------
with st.sidebar:
    st.image("https://upload.wikimedia.org/wikipedia/commons/thumb/8/84/Water_drop_001.svg/120px-Water_drop_001.svg.png", width=60)
    st.markdown("### Simulation Controls")

    now = datetime.utcnow()
    now_iso = now.replace(second=0, microsecond=0).isoformat()
    n_segments = st.slider("Segments", 20, 500, 150, step=10)
    freq_min = st.select_slider("Cadence (min)", options=[1,5,10,15,30,60], value=15)
    leak_fraction = st.slider("Leak fraction", 0.0, 0.4, 0.08, step=0.01)
    leak_drop_pct = st.slider("Leak pressure drop %", 5.0, 40.0, 15.0, step=0.5)
    leak_flow_inc_pct = st.slider("Leak flow increase %", 5.0, 40.0, 18.0, step=0.5)
    seed = st.number_input("Random seed", min_value=1, max_value=9999, value=42, step=1)

    if st_autorefresh:
        auto = st.checkbox("Auto-refresh (30s)", value=False, help="Auto-refreshes to simulate fresh telemetry")
        if auto:
            st_autorefresh(interval=30*1000, key="auto_refresh_key")
    if st.button("🔄 Refresh Now"):
        st.session_state["_force_refresh"] = not st.session_state.get("_force_refresh", False)
        st.experimental_rerun()

# -----------------------------
# Run simulation
# -----------------------------
_data = simulate_inputs(
    now_iso=now_iso,
    n_segments=int(n_segments),
    hours=24,
    freq_min=int(freq_min),
    leak_fraction=float(leak_fraction),
    leak_drop_pct=float(leak_drop_pct),
    leak_flow_inc_pct=float(leak_flow_inc_pct),
    seed=int(seed),
)

telemetry_df = _data["telemetry"]
meta_df = _data["metadata"]
leaks_df = _data["leaks_hist"]
weather_df = _data["weather"]
techs_df = _data["techs"]
gis_df = _data["gis"]

# Analytics
telemetry_scored = compute_deviation(telemetry_df)
zone_risk = daily_zone_risk(meta_df, leaks_df)
scored_with_gis = join_with_gis(telemetry_scored, gis_df)

# -----------------------------
# Tabs
# -----------------------------
TABS = [
    "Overview",
    "Data",
    "Telemetry Dashboard",
    "Leak Detection",
    "GIS Map",
    "Zone Risk Scoring",
    "GenAI Summary",
    "Work Orders",
    "Technician Advisory",
    "Export",
]
selected = st.tabs(TABS)

# -----------------------------
# Overview Tab
# -----------------------------
with selected[0]:
    st.markdown(
        """
        <div class=\"hero\">
          <h1>UK Water – Leak Detection</h1>
          <p>SIMULATED 24-hour telemetry with live leak injection, risk scoring, GIS overlay, and field triage – built for UK utilities and Ofwat KPIs.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("## What each tab does")
    st.markdown("""
**Overview**  
Quick health snapshot of the simulated water network (latest telemetry + daily risk).  

**Data**  
Previews of telemetry, metadata, leaks, weather, technicians, GIS.  

**Telemetry Dashboard**  
Time-series of flow/pressure deviations and leak probability.  

**Leak Detection**  
Leak alerts from flow-pressure anomalies.  

**GIS Map**  
Spatial mapping of segments by probability.  

**Zone Risk Scoring**  
Daily scoring based on pipe age, material, diameter, and leak history.  

**GenAI Summary**  
Natural-language summary for a chosen segment.  

**Work Orders**  
Create/manage work orders from leak alerts.  

**Technician Advisory**  
Azure OpenAI-powered guidance with best tech assignment.  

**Export**  
Download telemetry, risk, and WOs.
""")

    st.markdown("---")
    colA, colB, colC = st.columns(3)
    total_segments = telemetry_df["segment_id"].nunique() if (not telemetry_df.empty and "segment_id" in telemetry_df.columns) else 0
    suspect_now = int((telemetry_scored.get("leak_probability", pd.Series())).gt(0.7).sum()) if not telemetry_scored.empty else 0
    high_risk = int((zone_risk.get("risk_band", pd.Series()) == "High").sum()) if (not zone_risk.empty and "risk_band" in zone_risk.columns) else 0

    with colA:
        st.markdown("Segments")
        st.markdown(f"<div class='big-number'>{total_segments}</div>", unsafe_allow_html=True)
        st.markdown("<span class='subtle'>from simulation</span>", unsafe_allow_html=True)
    with colB:
        st.markdown("Suspected leaks (now)")
        pill = "pill-alert" if suspect_now > 0 else "pill-ok"
        st.markdown(f"<div class='big-number'>{suspect_now}</div><span class='pill {pill}'>live</span>", unsafe_allow_html=True)
    with colC:
        st.markdown("High-risk segments (daily)")
        st.markdown(f"<div class='big-number'>{high_risk}</div>", unsafe_allow_html=True)

    note = "Auto-refresh is ON" if st_autorefresh else "Enable auto-refresh in the sidebar for live demos"
    st.markdown(f"<div class='footer-note'>{note}</div>", unsafe_allow_html=True)
# -----------------------------
# Data Tab
# -----------------------------
with selected[1]:
    st.markdown("### Data Inputs (Simulated)")
    for title, df in [
        ("Telemetry", telemetry_df),
        ("Pipe Metadata", meta_df),
        ("Historical Leaks", leaks_df),
        ("Weather", weather_df),
        ("Technicians", techs_df),
        ("GIS Mapping", gis_df),
    ]:
        with st.expander(title, expanded=False):
            st.dataframe(df.head(20), use_container_width=True)
            st.caption(f"Rows: {len(df)}  |  Cols: {len(df.columns)}")

# -----------------------------
# Telemetry Dashboard Tab
# -----------------------------
with selected[2]:
    st.markdown("### Telemetry Dashboard")
    if telemetry_scored.empty or "segment_id" not in telemetry_scored.columns:
        st.info("No telemetry available.")
    else:
        seg_sel = st.selectbox("Select segment", sorted(telemetry_scored["segment_id"].dropna().unique()))
        df_seg = telemetry_scored[telemetry_scored["segment_id"]==seg_sel].sort_values("timestamp")
        t1,t2 = st.columns(2)
        with t1:
            st.line_chart(df_seg.set_index("timestamp")[ ["pressure_bar","expected_pressure_bar","pressure_dev_pct"] ])
        with t2:
            st.line_chart(df_seg.set_index("timestamp")[ ["flow_lps","expected_flow_lps","flow_dev_pct"] ])
        st.area_chart(df_seg.set_index("timestamp")[ ["leak_score","leak_probability"] ])

# -----------------------------
# Leak Detection Tab
# -----------------------------
with selected[3]:
    st.markdown("### Leak Detection (Flow–Pressure Anomalies)")
    if telemetry_scored.empty or "segment_id" not in telemetry_scored.columns:
        st.info("Simulate telemetry first.")
    else:
        col1,col2,col3 = st.columns(3)
        with col1:
            thr_prob = st.slider("Alert threshold (probability)", 0.1, 0.95, 0.7, 0.05)
        with col2:
            min_points = st.slider("Min consecutive points", 1, 6, 2)
        with col3:
            window_min = st.slider("Window (minutes)", 15, 120, 30, 15)

        df = telemetry_scored.copy().sort_values(["segment_id","timestamp"]) if "timestamp" in telemetry_scored.columns else telemetry_scored.copy()
        df["alert"] = df["leak_probability"] >= thr_prob
        suspects = []
        for seg, g in df.groupby("segment_id"):
            g = g.reset_index(drop=True)
            streak = 0
            start_ts = None
            for i,row in g.iterrows():
                if row["alert"]:
                    streak += 1
                    if streak == 1:
                        start_ts = row.get("timestamp", None)
                else:
                    if streak >= min_points:
                        end_ts = g.loc[i-1, "timestamp"] if "timestamp" in g.columns else None
                        duration = (end_ts - start_ts) if (start_ts is not None and end_ts is not None) else None
                        if duration is None or duration >= timedelta(minutes=window_min):
                            block = g.loc[i-streak:i-1]
                            suspects.append({
                                "segment_id": seg,
                                "start": start_ts,
                                "end": end_ts,
                                "max_prob": float(block["leak_probability"].max()),
                                "avg_score": float(block["leak_score"].mean()),
                                "points": int(streak),
                            })
                    streak = 0
                    start_ts = None
            if streak >= min_points:
                end_ts = g.iloc[-1].get("timestamp", None)
                duration = (end_ts - start_ts) if (start_ts is not None and end_ts is not None) else None
                if duration is None or duration >= timedelta(minutes=window_min):
                    block = g.tail(streak)
                    suspects.append({
                        "segment_id": seg,
                        "start": start_ts,
                        "end": end_ts,
                        "max_prob": float(block["leak_probability"].max()),
                        "avg_score": float(block["leak_score"].mean()),
                        "points": int(streak),
                    })
        suspects_df = pd.DataFrame(suspects).sort_values(["max_prob","avg_score"], ascending=False)
        st.dataframe(suspects_df, use_container_width=True)
        st.caption("Low pressure + high flow sustained over time ⇒ likely leak. Adjust thresholds above.")

# -----------------------------
# GIS Map Tab
# -----------------------------
with selected[4]:
    st.markdown("### GIS Map – Segments & Leak Probability")
    if scored_with_gis.empty or set(["lat","lon"]).difference(scored_with_gis.columns):
        st.info("No GIS or telemetry to plot.")
    else:
        latest_geo = scored_with_gis.sort_values("timestamp").groupby("segment_id").tail(1)
        latest_geo = latest_geo.dropna(subset=["lat","lon"])  
        st.map(latest_geo[["lat","lon"]])
        st.dataframe(latest_geo[["segment_id","leak_probability","lat","lon"]].sort_values("leak_probability", ascending=False), use_container_width=True)

# -----------------------------
# Zone Risk Scoring Tab
# -----------------------------
with selected[5]:
    st.markdown("### Daily Zone Risk Scoring")
    if zone_risk.empty:
        st.info("No metadata to score.")
    else:
        st.dataframe(zone_risk.sort_values(["risk_band","risk_index"], ascending=[False, False]), use_container_width=True)
        bands = zone_risk["risk_band"].value_counts().to_dict()
        col1,col2,col3 = st.columns(3)
        col1.metric("High", bands.get("High",0))
        col2.metric("Medium", bands.get("Medium",0))
        col3.metric("Low", bands.get("Low",0))
# -----------------------------
# GenAI Summary Tab
# -----------------------------
with selected[6]:
    st.markdown("### GenAI Summary (demo narrative)")
    if telemetry_scored.empty or "segment_id" not in telemetry_scored.columns:
        st.info("Run the simulation to generate summaries.")
    else:
        seg = st.selectbox("Select segment", sorted(telemetry_scored["segment_id"].dropna().unique()), key="gseg")
        df_seg = telemetry_scored[telemetry_scored["segment_id"]==seg]
        latest_seg = df_seg.sort_values("timestamp").tail(1).iloc[0]
        rainfall = float(weather_df.tail(1)["rainfall_mm"].iloc[0]) if not weather_df.empty and "rainfall_mm" in weather_df.columns else 0.0
        hist_count = int(leaks_df[leaks_df["segment_id"]==seg].shape[0]) if (not leaks_df.empty and "segment_id" in leaks_df.columns) else 0
        material = "Unknown"
        if not meta_df.empty and "segment_id" in meta_df.columns:
            rowm = meta_df[meta_df["segment_id"]==seg]
            if not rowm.empty:
                material = rowm.iloc[0].get("pipe_material","Unknown")
        narrative = (
            f"Segment {seg} shows a leak probability of **{latest_seg['leak_probability']:.2f}** with "
            f"pressure deviation **{latest_seg.get('pressure_dev_pct',0):.1f}%** and flow deviation **{latest_seg.get('flow_dev_pct',0):.1f}%**. "
            f"Recent rainfall **{rainfall:.1f} mm** may be influencing demand/pressure. Historical incidents on this segment: **{hist_count}**. "
            f"Pipe material **{material}**. Recommended action: verify on-site and run acoustic correlation if available."
        )
        st.markdown(narrative)

# -----------------------------
# Work Orders Tab
# -----------------------------
with selected[7]:
    st.markdown("### Work Orders")
    if "work_orders" not in st.session_state:
        st.session_state["work_orders"] = pd.DataFrame(columns=["work_order_id","segment_id","priority","leak_probability","assigned_to","status"]) 

    latest = telemetry_scored.sort_values("timestamp").groupby("segment_id").tail(1) if not telemetry_scored.empty else pd.DataFrame()
    candidates = latest.sort_values("leak_probability", ascending=False).head(10) if not latest.empty else pd.DataFrame()
    st.write("Top candidates:")
    st.dataframe(candidates[[c for c in ["segment_id","leak_probability"] if c in candidates.columns]])

    seg = st.selectbox("Segment to create WO", options=["-"] + (candidates["segment_id"].tolist() if not candidates.empty else []))
    pr = st.selectbox("Priority", options=["Low","Medium","High","Critical"], index=2)
    if st.button("Create Work Order") and seg != "-":
        lp = float(candidates.set_index("segment_id").loc[seg, "leak_probability"]) if not candidates.empty else None
        new = {
            "work_order_id": f"WO-{int(time.time())}",
            "segment_id": seg,
            "priority": pr,
            "leak_probability": lp,
            "assigned_to": None,
            "status": "Open",
        }
        st.session_state["work_orders"] = pd.concat([st.session_state["work_orders"], pd.DataFrame([new])], ignore_index=True)
        st.success(f"Created {new['work_order_id']} for {seg}")

    st.markdown("#### Current WOs")
    st.dataframe(st.session_state["work_orders"], use_container_width=True)

# -----------------------------
# Technician Advisory Tab
# -----------------------------
with selected[8]:
    st.markdown("### Technician Advisory (Azure OpenAI)")
    wo_df = st.session_state.get("work_orders", pd.DataFrame())
    if wo_df.empty:
        st.info("No work orders available. Create one first.")
    else:
        with st.spinner("Getting AI advisory & best technician..."):
            ai_result = ai_technician_advice(
                work_orders=wo_df,
                telemetry_scored=telemetry_scored,
                meta_df=meta_df,
                weather_df=weather_df,
                techs_df=techs_df,
            )

        merged = wo_df.copy()
        ai_items = pd.DataFrame(ai_result.get("work_orders", [])) if isinstance(ai_result, dict) else pd.DataFrame()
        if not ai_items.empty and "work_order_id" in ai_items.columns:
            merged = merged.merge(
                ai_items[[c for c in ["work_order_id","advice","best_technician_id","why_this_tech","eta_minutes"] if c in ai_items.columns]],
                on="work_order_id",
                how="left"
            )
        for c in ["advice","best_technician_id","why_this_tech","eta_minutes"]:
            if c not in merged.columns:
                merged[c] = None

        # Technician name map
        tech_name_map = {}
        if isinstance(techs_df, pd.DataFrame) and not techs_df.empty and "technician_id" in techs_df.columns:
            tech_name_map = dict(zip(techs_df["technician_id"], techs_df.get("name", pd.Series([None]*len(techs_df)))))

        # Fill missing advice locally if AI skipped
        def _local_pick_best_tech():
            if not isinstance(techs_df, pd.DataFrame) or techs_df.empty:
                return None
            scores = []
            for _, t in techs_df.iterrows():
                skills = (t.get("skills") or "").lower()
                certs = (t.get("certifications") or "").lower()
                score = 0
                if "leak" in skills: score += 2
                if "acoustic" in skills: score += 2
                if "water hygiene" in certs: score += 1
                if "street works" in certs: score += 1
                scores.append((score, t.get("technician_id")))
            scores.sort(reverse=True)
            return scores[0][1] if scores else None

        def _local_advice_for_row(row):
            seg = row.get("segment_id")
            steps = ["Perform step test and acoustic sweep"]
            if row.get("priority") == "Critical":
                steps.insert(0, "Isolate nearest valves; prepare clamps and repair kit")
            return f"Segment {seg}: " + "; ".join(steps)

        for idx, row in merged.iterrows():
            if pd.isna(row.get("advice")) or not str(row.get("advice")).strip():
                merged.at[idx, "advice"] = _local_advice_for_row(row)
            if pd.isna(row.get("best_technician_id")) or not str(row.get("best_technician_id")).strip():
                merged.at[idx, "best_technician_id"] = _local_pick_best_tech()
            bid = merged.at[idx, "best_technician_id"]
            merged.at[idx, "technician_name"] = tech_name_map.get(bid, None)
            if pd.isna(row.get("eta_minutes")) or row.get("eta_minutes") is None:
                merged.at[idx, "eta_minutes"] = 45
        merged["why_this_tech"] = merged["why_this_tech"].apply(
            lambda x: x if isinstance(x, str) and str(x).strip() else "Selected based on leak-related skills/certs and base proximity."
        )
        merged["assigned_to"] = merged["best_technician_id"]

        st.success("Advisory generated (full coverage) and best technician selected.")
        st.dataframe(
            merged[[c for c in [
                "work_order_id","segment_id","priority","leak_probability","assigned_to",
                "best_technician_id","technician_name","advice","why_this_tech","eta_minutes","status"
            ] if c in merged.columns]].sort_values("priority", ascending=False),
            use_container_width=True
        )
        st.session_state["work_orders"] = merged

        if isinstance(ai_result, dict) and isinstance(ai_result.get("notes"), str) and ai_result["notes"].strip():
            st.caption(f"**AI notes:** {ai_result['notes']}")

# -----------------------------
# Export Tab
# -----------------------------
with selected[9]:
    st.markdown("### Export Results")
    leaks_out = telemetry_scored if not telemetry_scored.empty else pd.DataFrame()
    risk_out = zone_risk if not zone_risk.empty else pd.DataFrame()
    wo_out = st.session_state.get("work_orders", pd.DataFrame())

    col1,col2,col3 = st.columns(3)
    with col1:
        if not leaks_out.empty:
            st.download_button("Download Scored Telemetry (CSV)", leaks_out.to_csv(index=False).encode("utf-8"), "scored_telemetry.csv", mime="text/csv")
    with col2:
        if not risk_out.empty:
            st.download_button("Download Zone Risk (CSV)", risk_out.to_csv(index=False).encode("utf-8"), "zone_risk.csv", mime="text/csv")
    with col3:
        if not wo_out.empty:
            st.download_button("Download Work Orders (CSV)", wo_out.to_csv(index=False).encode("utf-8"), "work_orders.csv", mime="text/csv")

    if not any([df.empty for df in [telemetry_df, meta_df, leaks_df, weather_df, techs_df, gis_df]]):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, 'w', zipfile.ZIP_DEFLATED) as z:
            z.writestr('telemetry.csv', telemetry_df.to_csv(index=False))
            z.writestr('pipe_metadata.csv', meta_df.to_csv(index=False))
            z.writestr('historical_leaks.csv', leaks_df.to_csv(index=False))
            z.writestr('weather.csv', weather_df.to_csv(index=False))
            z.writestr('technicians.csv', techs_df.to_csv(index=False))
            z.writestr('gis_mapping.csv', gis_df.to_csv(index=False))
        st.download_button(
            label="Download Inputs ZIP",
            data=buf.getvalue(),
            file_name="uk_water_leak_inputs_SIMULATED.zip",
            mime="application/zip",
        )

st.markdown("<br><span class='footer-note'>© 2025 UK Water LLM – Demo build. Replace simulator with live SCADA, GIS, and WO systems in production.</span>", unsafe_allow_html=True)


