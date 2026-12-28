import logging
import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LogNorm
from matplotlib.patches import Rectangle
from scipy import stats
from sklearn.cluster import DBSCAN

# =========================
# 0. 全域設定、字型與資料讀取
# =========================
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

cjk_font = None
for f in font_manager.fontManager.ttflist:
    if any(k in f.name for k in ["Microsoft JhengHei", "Noto Sans CJK TC", "Droid Sans Fallback", "CJK"]):
        cjk_font = f.name
        break
if cjk_font:
    plt.rcParams["font.sans-serif"] = [cjk_font, "DejaVu Sans"]
else:
    plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

fname = "歷史地震_639317488889630876_no2025.csv"
df = pd.read_csv(
    fname,
    header=None,
    names=["地震時間", "經度", "緯度", "規模", "深度"],
    encoding="big5",
)
for col in ["經度", "緯度", "規模", "深度"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")
df["地震時間"] = pd.to_datetime(df["地震時間"], errors="coerce")
df = df.dropna(subset=["地震時間", "經度", "緯度", "規模", "深度"])

lon_min, lon_max = 119.0, 123.0
lat_min, lat_max = 21.0, 26.0
tw = df[
    df["經度"].between(lon_min, lon_max) & df["緯度"].between(lat_min, lat_max)
].copy()
tw["年份"] = tw["地震時間"].dt.year
tw["能量_J"] = 10.0 ** (4.8 + 1.5 * tw["規模"])
tw["能量_PJ"] = tw["能量_J"] / 1e15

# =========================
# 圖 1：規模分布與 Gutenberg-Richter b 值 (MLE)
# =========================
fig, ax = plt.subplots(figsize=(6.8, 4.8), dpi=160)
mags = tw["規模"].values
mag_bins = np.arange(0, np.ceil(mags.max() * 10) / 10 + 0.1, 0.1)
counts, edges = np.histogram(mags, bins=mag_bins)
centers = (edges[:-1] + edges[1:]) / 2
cum_counts = np.cumsum(counts[::-1])[::-1]

mc = 2.5
m_fit = mags[mags >= mc]
b_mle = (np.log10(np.e)) / (m_fit.mean() - (mc - 0.05))
a_mle = np.log10(len(m_fit)) + b_mle * mc

ax.bar(centers, counts, width=0.085, color="#38bdf8", alpha=0.65, label="單區間筆數")
ax.plot(centers, cum_counts, color="#f59e0b", linewidth=2.0, label="累積筆數 N(≥M)")
m_line = np.linspace(mc, mags.max(), 50)
ax.plot(
    m_line,
    10 ** (a_mle - b_mle * m_line),
    "--",
    color="#ef4444",
    linewidth=2.0,
    label=f"G-R 擬合 (Mc={mc}, b={b_mle:.3f})",
)
ax.axvline(mc, color="#94a3b8", linestyle=":", linewidth=1.2)
ax.set_yscale("log")
ax.set_xlabel("規模 (M)")
ax.set_ylabel("地震筆數（log scale）")
ax.set_title("圖 1：Gutenberg–Richter 規模頻率分布與 b 值")
ax.legend(fontsize=9)
ax.grid(True, linestyle="--", alpha=0.3)
plt.tight_layout()
plt.savefig("01_gutenberg_richter.png", dpi=160)
plt.close()

# =========================
# 圖 2：年度地震頻率與累積能量 (PJ)
# =========================
yearly = tw.groupby("年份").agg(筆數=("規模", "size"), 能量_PJ=("能量_PJ", "sum"))
fig, ax1 = plt.subplots(figsize=(7.2, 4.8), dpi=160)
ax1.bar(yearly.index, yearly["筆數"], color="#60a5fa", alpha=0.72, label="年度地震筆數")
ax1.set_xlabel("年份")
ax1.set_ylabel("年度筆數", color="#1d4ed8")
ax1.tick_params(axis="y", labelcolor="#1d4ed8")

ax2 = ax1.twinx()
ax2.plot(
    yearly.index,
    yearly["能量_PJ"],
    color="#dc2626",
    linewidth=2.0,
    marker="o",
    markersize=3.5,
    label="年度總能量 (PJ)",
)
ax2.set_ylabel("年度總能量 (PJ)", color="#dc2626")
ax2.tick_params(axis="y", labelcolor="#dc2626")
ax1.set_title("圖 2：1980–2024 台灣年度地震頻率與總輸出能量")
ax1.grid(True, linestyle="--", alpha=0.3)
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=9)
plt.tight_layout()
plt.savefig("02_yearly_freq_energy.png", dpi=160)
plt.close()

# =========================
# 圖 3：台灣地震頻率半透明熱圖 (0.03125°, 5:5, 無輪廓 + 100 km 比例尺)
# =========================
grid_step = 0.03125
lon_bins = np.arange(lon_min, lon_max + grid_step, grid_step)
lat_bins = np.arange(lat_min, lat_max + grid_step, grid_step)
H, _, _ = np.histogram2d(tw["經度"], tw["緯度"], bins=[lon_bins, lat_bins])

fig, ax = plt.subplots(figsize=(5, 5), dpi=180)
fig.patch.set_facecolor("#0f172a")
ax.set_facecolor("#0f172a")

xx, yy = np.meshgrid(np.linspace(lon_min, lon_max, 256), np.linspace(lat_min, lat_max, 320))
bg_relief = (
    0.55
    + 0.18 * np.sin((xx - 121.0) * 2.2) * np.cos((yy - 23.8) * 1.8)
    + 0.10 * np.cos((xx - 120.5) * 4.5 + (yy - 24.2) * 3.2)
)
ax.imshow(
    bg_relief,
    origin="lower",
    extent=[lon_min, lon_max, lat_min, lat_max],
    aspect="auto",
    cmap="bone",
    alpha=0.22,
    zorder=1,
)

H_plot = np.ma.masked_where(H.T <= 0, H.T)
im = ax.imshow(
    H_plot,
    origin="lower",
    extent=[lon_min, lon_max, lat_min, lat_max],
    aspect="auto",
    cmap="YlOrRd",
    norm=LogNorm(vmin=1, vmax=max(int(H.max()), 10)),
    alpha=0.62,
    zorder=2,
)
cbar = plt.colorbar(im, ax=ax, fraction=0.042, pad=0.03)
cbar.set_label(f"頻率（筆 / {grid_step}°）", fontsize=8.5, color="#e2e8f0")
cbar.ax.yaxis.set_tick_params(color="#e2e8f0", labelsize=7.5)
plt.setp(plt.getp(cbar.ax.axes, "yticklabels"), color="#e2e8f0")

lat_ref = 21.45
scale_km = 100.0
scale_deg_lon = scale_km / (111.32 * np.cos(np.radians(lat_ref)))
sb_x0, sb_y0, sb_h = 119.22, 21.35, 0.08
ax.add_patch(
    Rectangle(
        (sb_x0 - 0.10, sb_y0 - 0.14),
        scale_deg_lon + 0.20,
        0.52,
        facecolor="#0f172a",
        edgecolor="none",
        alpha=0.72,
        zorder=4,
    )
)
ax.add_patch(
    Rectangle(
        (sb_x0, sb_y0),
        scale_deg_lon,
        sb_h,
        facecolor="#f8fafc",
        edgecolor="none",
        zorder=5,
    )
)
ax.text(
    sb_x0 + scale_deg_lon / 2,
    sb_y0 + sb_h + 0.06,
    "100 km",
    ha="center",
    va="bottom",
    fontsize=8,
    fontweight="bold",
    color="#f8fafc",
    zorder=6,
)
ax.set_xlim(lon_min, lon_max)
ax.set_ylim(lat_min, lat_max)
ax.set_xlabel("經度 (°E)", fontsize=8.5, color="#e2e8f0")
ax.set_ylabel("緯度 (°N)", fontsize=8.5, color="#e2e8f0")
ax.tick_params(colors="#e2e8f0", labelsize=7.5)
ax.set_title(
    f"圖 3：台灣地震頻率熱圖（{grid_step}°，5:5）",
    fontsize=10,
    fontweight="bold",
    color="#f8fafc",
    pad=8,
)
ax.grid(True, linestyle="--", alpha=0.22, color="#94a3b8", zorder=3)
plt.tight_layout()
plt.savefig("03_spatial_freq_heatmap.png", dpi=180, facecolor=fig.get_facecolor())
plt.close()

# =========================
# 圖 4：深度分布直方圖 (分層界線)
# =========================
fig, ax = plt.subplots(figsize=(6.8, 4.6), dpi=160)
ax.hist(tw["深度"].clip(0, 320), bins=np.arange(0, 330, 5), color="#0ea5e9", edgecolor="#0f172a", linewidth=0.3)
ax.set_yscale("log")
ax.axvline(35, color="#f59e0b", linestyle="--", linewidth=1.5, label="35 km（淺/中層）")
ax.axvline(70, color="#ef4444", linestyle="--", linewidth=1.5, label="70 km（中/深層）")
ax.set_xlabel("深度 (km)")
ax.set_ylabel("地震筆數（log scale）")
ax.set_title("圖 4：地震深度分布直方圖（對數頻率）")
ax.legend(fontsize=9)
ax.grid(True, linestyle="--", alpha=0.3)
plt.tight_layout()
plt.savefig("04_depth_histogram.png", dpi=160)
plt.close()

# =========================
# 圖 5：緯度–深度剖面（隱沒帶 / 班尼奧夫帶）
# =========================
sample = tw.sample(min(len(tw), 120000), random_state=42)
fig, ax = plt.subplots(figsize=(6.8, 4.8), dpi=160)
hb = ax.hexbin(sample["緯度"], sample["深度"], gridsize=45, cmap="magma", mincnt=1, bins="log")
ax.invert_yaxis()
cbar = plt.colorbar(hb, ax=ax)
cbar.set_label("取樣密度（log10）")
ax.set_xlabel("緯度 (°N)")
ax.set_ylabel("深度 (km，向下遞增)")
ax.set_ylim(320, 0)
ax.set_title("圖 5：緯度–深度剖面（隱沒帶檢視）")
ax.grid(True, linestyle="--", alpha=0.3, color="#cbd5e1")
plt.tight_layout()
plt.savefig("05_depth_lat_profile.png", dpi=160)
plt.close()

# =========================
# 圖 6：3D DBSCAN 空間分群（規模 >= 4.0）
# =========================
sub = tw[tw["規模"] >= 4.0].copy()
lat_mean = sub["緯度"].mean()
x_km = (sub["經度"].to_numpy() - 121.0) * 111.32 * np.cos(np.radians(lat_mean))
y_km = (sub["緯度"].to_numpy() - 23.5) * 110.57
z_km = sub["深度"].to_numpy() * 0.7
labels_3d = DBSCAN(eps=12.0, min_samples=15).fit_predict(np.column_stack([x_km, y_km, z_km]))
sub["cluster"] = labels_3d

fig, ax = plt.subplots(figsize=(5.6, 5.2), dpi=160)
noise = sub[sub["cluster"] == -1]
clustered = sub[sub["cluster"] >= 0]
ax.scatter(noise["經度"], noise["緯度"], s=4, c="#cbd5e1", alpha=0.35, label="雜訊 (-1)")
ax.scatter(
    clustered["經度"],
    clustered["緯度"],
    s=8,
    c=clustered["cluster"] % 20,
    cmap="tab20",
    alpha=0.75,
    label="群聚點",
)
ax.set_xlim(lon_min, lon_max)
ax.set_ylim(lat_min, lat_max)
ax.set_xlabel("經度 (°E)")
ax.set_ylabel("緯度 (°N)")
ax.set_title(f"圖 6：3D DBSCAN 分群（M≥4.0，共 {clustered['cluster'].nunique()} 群）")
ax.legend(fontsize=8.5, loc="upper left")
ax.grid(True, linestyle="--", alpha=0.3)
plt.tight_layout()
plt.savefig("06_dbscan_3d_clusters.png", dpi=160)
plt.close()

# =========================
# 圖 7：主震後餘震衰減（Omori-Utsu 視窗示範）
# =========================
mainshock = tw.loc[tw["規模"].idxmax()]
t0 = mainshock["地震時間"]
after = tw[(tw["地震時間"] > t0) & (tw["地震時間"] <= t0 + pd.Timedelta(days=30))].copy()
dist_km = np.sqrt(
    ((after["經度"] - mainshock["經度"]) * 111.32 * np.cos(np.radians(mainshock["緯度"]))) ** 2
    + ((after["緯度"] - mainshock["緯度"]) * 110.57) ** 2
)
after = after[dist_km <= 80.0].copy()
after["days"] = (after["地震時間"] - t0).dt.total_seconds() / 86400.0

fig, ax = plt.subplots(figsize=(6.8, 4.6), dpi=160)
ax.hist(after["days"], bins=np.arange(0, 31, 1), color="#f97316", edgecolor="#0f172a", linewidth=0.4, alpha=0.85)
ax.set_xlabel("主震後經過天數")
ax.set_ylabel("每日餘震筆數（80 km 內）")
ax.set_title(f"圖 7：最大主震（M={mainshock['規模']:.2f}, {t0.strftime('%Y-%m-%d')}）後 30 天餘震衰減")
ax.grid(True, linestyle="--", alpha=0.3)
plt.tight_layout()
plt.savefig("07_omori_aftershock_decay.png", dpi=160)
plt.close()

# =========================
# 圖 8：兩時期空間分布差異（JS 散度視覺對照：2000–2011 vs 2012–2024）
# =========================
p1 = tw[tw["年份"].between(2000, 2011)]
p2 = tw[tw["年份"].between(2012, 2024)]
b_lon = np.arange(lon_min, lon_max + 0.125, 0.125)
b_lat = np.arange(lat_min, lat_max + 0.125, 0.125)
H1, _, _ = np.histogram2d(p1["經度"], p1["緯度"], bins=[b_lon, b_lat])
H2, _, _ = np.histogram2d(p2["經度"], p2["緯度"], bins=[b_lon, b_lat])
P = (H1 + 1e-9) / (H1.sum() + 1e-9 * H1.size)
Q = (H2 + 1e-9) / (H2.sum() + 1e-9 * H2.size)
M_pq = 0.5 * (P + Q)
js_div = 0.5 * (np.sum(P * np.log2(P / M_pq)) + np.sum(Q * np.log2(Q / M_pq)))
diff_pct = (Q - P) * 100.0

fig, ax = plt.subplots(figsize=(5.6, 5.2), dpi=160)
vmax = np.percentile(np.abs(diff_pct), 99)
im = ax.imshow(
    diff_pct.T,
    origin="lower",
    extent=[lon_min, lon_max, lat_min, lat_max],
    aspect="auto",
    cmap="coolwarm",
    vmin=-vmax,
    vmax=vmax,
)
cbar = plt.colorbar(im, ax=ax, fraction=0.042, pad=0.03)
cbar.set_label("空間機率差 (2012–2024 減 2000–2011, %)")
ax.set_xlabel("經度 (°E)")
ax.set_ylabel("緯度 (°N)")
ax.set_title(f"圖 8：空間分布偏移圖（JS 散度 = {js_div:.4f}）")
ax.grid(True, linestyle="--", alpha=0.25)
plt.tight_layout()
plt.savefig("08_spatial_shift_js.png", dpi=160)
plt.close()

# =========================
# 圖 9：深度與規模（M）二維密度與趨勢線
# =========================
r_pearson, _ = stats.pearsonr(tw["深度"], tw["規模"])
r_spearman, _ = stats.spearmanr(tw["深度"], tw["規模"])

fig, ax = plt.subplots(figsize=(7.2, 5.0), dpi=160)
sample_m = tw.sample(min(len(tw), 150000), random_state=42)
hb = ax.hexbin(sample_m["深度"], sample_m["規模"], gridsize=45, cmap="viridis", mincnt=1, bins="log")
cbar = plt.colorbar(hb, ax=ax)
cbar.set_label("取樣密度（log10）")

bin_centers = tw.groupby(
    pd.cut(tw["深度"], bins=np.arange(0, 200, 10), include_lowest=True),
    observed=True,
)["規模"].agg(["mean", "median", "count"])
valid_bins = bin_centers[bin_centers["count"] >= 100]
x_trend = [interval.mid for interval in valid_bins.index]

ax.plot(x_trend, valid_bins["mean"], color="#ef4444", linewidth=2.2, marker="o", markersize=4, label="各 10 km 區間平均規模")
ax.plot(x_trend, valid_bins["median"], color="#f59e0b", linewidth=2.0, linestyle="--", label="各 10 km 區間中位數規模")

ax.set_xlim(0, 220)
ax.set_xlabel("震源深度 (km)")
ax.set_ylabel("地震規模 (M)")
ax.set_title(f"圖 9：台灣地震深度與規模分布（r = {r_pearson:.3f}, ρ = {r_spearman:.3f}）")
ax.legend(loc="lower right", fontsize=9)
ax.grid(True, linestyle="--", alpha=0.3, color="#cbd5e1")
plt.tight_layout()
plt.savefig("09_depth_vs_magnitude.png", dpi=160)
plt.close()

# =========================
# 圖 10：各深度分層之規模分布比較（相容寫法）
# =========================
depth_bins = [0, 10, 20, 35, 70, 150, 350]
depth_labels = [
    "0–10 km\n(極淺層)",
    "10–20 km\n(淺層上)",
    "20–35 km\n(淺層下)",
    "35–70 km\n(中層)",
    "70–150 km\n(深層上)",
    ">150 km\n(深層下)",
]
tw["深度分層"] = pd.cut(tw["深度"], bins=depth_bins, labels=depth_labels, include_lowest=True)

fig, ax = plt.subplots(figsize=(7.5, 5.0), dpi=160)
data_to_plot = [tw[tw["深度分層"] == lbl]["規模"].dropna().values for lbl in depth_labels]

bp = ax.boxplot(
    data_to_plot,
    patch_artist=True,
    showfliers=False,
    medianprops=dict(color="#ef4444", linewidth=1.8),
)
colors = ["#bae6fd", "#7dd3fc", "#38bdf8", "#fbbf24", "#f97316", "#b91c1c"]
for patch, c in zip(bp["boxes"], colors):
    patch.set_facecolor(c)
    patch.set_alpha(0.78)

ax.set_xticks(range(1, len(depth_labels) + 1))
ax.set_xticklabels(depth_labels)

means = [np.mean(d) for d in data_to_plot]
ax.plot(
    range(1, len(depth_labels) + 1),
    means,
    color="#0f172a",
    marker="D",
    markersize=6,
    linewidth=1.5,
    linestyle=":",
    label="平均規模 (Mean)",
)

ax.set_ylabel("地震規模 (M)")
ax.set_title("圖 10：各深度分層之規模分布比較（不含離群點）")
ax.legend(loc="upper left", fontsize=9)
ax.grid(True, axis="y", linestyle="--", alpha=0.35)
plt.tight_layout()
plt.savefig("10_depth_layer_magnitude_boxplot.png", dpi=160)
plt.close()

print("All 10 charts generated successfully.")
for f in sorted([x for x in os.listdir(".") if x.startswith(tuple(f"{i:02d}_" for i in range(1, 11)))]):
    print(" -", f)
