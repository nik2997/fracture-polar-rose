import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde

st.set_page_config(page_title="Polar Rose - Fracture Analysis", layout="wide")
st.title("Polar rose diagram - fracture data (sliding depth window)")

st.sidebar.header("1. Data")
uploaded = st.sidebar.file_uploader("Upload file (CSV or Excel)", type=["csv", "xlsx", "xls"])

if uploaded is None:
    st.info("Upload a data file in the sidebar to start.")
    st.stop()


@st.cache_data(show_spinner=False)
def load_file(file):
    name = file.name.lower()
    if name.endswith(".csv"):
        try:
            return pd.read_csv(file, encoding="utf-8-sig")
        except Exception:
            file.seek(0)
            return pd.read_csv(file, encoding="cp1251")
    return pd.read_excel(file)


try:
    df = load_file(uploaded)
except Exception as e:
    st.error(f"Failed to read file: {e}")
    st.stop()

if df.empty or len(df.columns) == 0:
    st.error("File is empty or has no columns.")
    st.stop()

cols = list(df.columns)


def guess(options, candidates):
    for c in candidates:
        if c in options:
            return c
    return options[0]


st.sidebar.header("2. Column mapping")
depth_guess = guess(cols, ["Distance", "Depth_m", "Depth"])
dipdir_guess = guess(cols, ["Dip Direction", "DipDir_deg", "DipDirection", "Azimuth"])
dip_guess = guess(cols, ["Dip", "Dip_deg"])

DEPTH_COL = st.sidebar.selectbox("Depth column", cols, index=cols.index(depth_guess))
DIPDIR_COL = st.sidebar.selectbox("Dip Direction column", cols, index=cols.index(dipdir_guess))
DIP_COL = st.sidebar.selectbox("Dip column", cols, index=cols.index(dip_guess))

data = df[[DEPTH_COL, DIPDIR_COL, DIP_COL]].copy()
for c in [DEPTH_COL, DIPDIR_COL, DIP_COL]:
    data[c] = pd.to_numeric(data[c], errors="coerce")
data = data.dropna()
data = data[(data[DEPTH_COL] >= 0) & data[DIPDIR_COL].between(0, 360) & data[DIP_COL].between(0, 90)]
data = data.reset_index(drop=True)

if data.empty:
    st.error("No rows left after cleaning. Check selected columns and value ranges (depth >= 0, azimuth 0-360, dip 0-90).")
    st.stop()

depth_data_min = float(data[DEPTH_COL].min())
depth_data_max = float(data[DEPTH_COL].max())
depth_min = int(np.floor(depth_data_min / 10) * 10)
depth_max = int(np.ceil(depth_data_max / 10) * 10)

st.sidebar.header("3. Window parameters")
WINDOW_M = st.sidebar.number_input("Window size, m", min_value=5, max_value=1000, value=50, step=5)
STEP_M = st.sidebar.number_input("Step, m", min_value=1, max_value=500, value=5, step=1)

max_start = max(depth_min, depth_max - WINDOW_M)
if max_start <= depth_min:
    max_start = depth_min + WINDOW_M

st.sidebar.header("4. Depth")
depth_val = st.sidebar.slider(
    "Window start depth, m",
    min_value=int(depth_min),
    max_value=int(max_start),
    value=int(depth_min),
    step=int(STEP_M),
)

col_a, col_b = st.sidebar.columns(2)
with col_a:
    if st.button("◀ Prev"):
        depth_val = max(depth_min, depth_val - STEP_M)
with col_b:
    if st.button("Next ▶"):
        depth_val = min(max_start, depth_val + STEP_M)

lo = int(depth_val)
hi = lo + int(WINDOW_M)
subset = data[data[DEPTH_COL].between(lo, hi, inclusive="left")]


def plot_polar_rose(ax, subset_df):
    ax.clear()
    az = np.radians((subset_df[DIPDIR_COL].to_numpy() + 180.0) % 360.0)
    r = subset_df[DIP_COL].to_numpy()

    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_ylim(0, 90)
    ax.set_yticklabels([])
    ax.set_xticks(np.radians([0, 90, 180, 270]))
    ax.set_xticklabels(["N", "E", "S", "W"])
    ax.grid(True, color="gray", alpha=0.4, linewidth=0.5)

    if len(subset_df) >= 3:
        try:
            xs = r * np.sin(az)
            ys = r * np.cos(az)
            kde = gaussian_kde(np.vstack([xs, ys]))
            grid_r = np.linspace(0, 90, 120)
            grid_t = np.linspace(0, 2 * np.pi, 240)
            R, T = np.meshgrid(grid_r, grid_t)
            X = R * np.sin(T)
            Y = R * np.cos(T)
            Z = kde(np.vstack([X.ravel(), Y.ravel()])).reshape(X.shape)
            levels = np.linspace(0, Z.max(), 12)
            ax.contourf(T, R, Z, levels=levels, cmap="turbo", alpha=0.85)
        except Exception as e:
            st.warning(f"KDE error: {e}")

    if len(subset_df) > 0:
        ax.scatter(az, r, marker="D", s=22, facecolor="white", edgecolor="black", linewidth=0.7, zorder=5)


def draw_depth_scale(ax, lo_v, hi_v, total_min, total_max):
    ax.clear()
    ax.set_xlim(total_min, total_max)
    ax.set_ylim(0, 1)
    ax.set_yticks([])
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    ax.hlines(0.5, total_min, total_max, color="gray", linewidth=2, zorder=1)
    ax.axvspan(lo_v, hi_v, ymin=0.15, ymax=0.85, color="orange", alpha=0.6, zorder=2)
    ax.plot([lo_v, hi_v], [0.5, 0.5], color="darkorange", linewidth=6, zorder=3, solid_capstyle="round")
    ax.text(total_min, -0.55, f"{total_min}", ha="left", va="top", fontsize=10)
    ax.text(total_max, -0.55, f"{total_max}", ha="right", va="top", fontsize=10)
    mid = (lo_v + hi_v) / 2
    ax.text(mid, 1.15, f"{lo_v}-{hi_v} m", ha="center", va="bottom", fontsize=11, fontweight="bold", color="darkorange")
    ax.set_xticks([])
    ax.set_title("Borehole depth, m", fontsize=10, pad=14)


fig = plt.figure(figsize=(6.5, 7.6))
ax_polar = fig.add_axes([0.06, 0.30, 0.88, 0.66], projection="polar")
ax_scale = fig.add_axes([0.08, 0.06, 0.84, 0.10])

plot_polar_rose(ax_polar, subset)

if len(subset) > 0:
    az_min_v, az_max_v = subset[DIPDIR_COL].min(), subset[DIPDIR_COL].max()
    dip_min_v, dip_max_v = subset[DIP_COL].min(), subset[DIP_COL].max()
    info = f"Azimuth: {az_min_v:.0f}-{az_max_v:.0f} deg   Dip: {dip_min_v:.0f}-{dip_max_v:.0f} deg"
else:
    info = "No data in this interval"

ax_polar.set_title(f"Interval {lo}-{hi} m;  n = {len(subset)}\n{info}", fontsize=12, pad=22)
draw_depth_scale(ax_scale, lo, hi, depth_min, depth_max)

col1, col2 = st.columns([2, 1])
with col1:
    st.pyplot(fig, use_container_width=True)
with col2:
    st.metric("Fractures in window", len(subset))
    st.metric("Total fractures in file", len(data))
    st.write("Data in current window:")
    st.dataframe(subset.reset_index(drop=True), height=300)

import io
buf = io.BytesIO()
fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
st.download_button(
    "Download current chart as PNG",
    data=buf.getvalue(),
    file_name=f"polar_rose_{lo}_{hi}m.png",
    mime="image/png",
)
