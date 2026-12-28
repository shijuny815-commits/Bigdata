import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import rel_entr
from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score

# 1. 指定要讀取的 4 個檔案
CSV_FILES = [
    "1980-1995.csv",
    "1995-2005.csv",
    "2005-2014.csv",
    "2014-2024.csv",
]
FALLBACK_COLS = ["地震時間", "經度", "緯度", "規模", "深度"]


def load_single_csv(path: str) -> pd.DataFrame:
    """讀取單一 CSV，自動相容中英文標頭或無標頭 5 欄格式。"""
    df = None
    for enc in ("utf-8-sig", "utf-8", "big5", "cp950"):
        try:
            temp = pd.read_csv(path, encoding=enc)
            temp.columns = [str(c).strip() for c in temp.columns]
            if "time" in temp.columns and "mag" in temp.columns:
                rename_map = {
                    "time": "地震時間",
                    "longitude": "經度",
                    "latitude": "緯度",
                    "mag": "規模",
                    "depth": "深度",
                }
                df = temp.rename(columns={k: v for k, v in rename_map.items() if k in temp.columns})
                break
            if "地震時間" in temp.columns and "規模" in temp.columns:
                df = temp
                break

            # 無標頭列處理
            no_hdr = pd.read_csv(path, header=None, encoding=enc)
            if no_hdr.shape[1] >= 5:
                no_hdr = no_hdr.iloc[:, :5]
                no_hdr.columns = FALLBACK_COLS
                df = no_hdr
                break
        except UnicodeDecodeError:
            continue

    if df is None:
        raise ValueError(f"無法解析檔案：{path}")

    df["地震時間"] = pd.to_datetime(df["地震時間"], errors="coerce", utc=True)
    for col in ["經度", "緯度", "規模", "深度"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    return df.dropna(subset=["地震時間", "經度", "緯度", "規模", "深度"])


def haversine_km(lat1, lon1, lat2, lon2):
    """計算球面距離（公里）。"""
    r = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))


def gk_window(mag: float):
    """Gardner-Knopoff (1974) 主震餘震空間半徑 (km) 與時間窗 (days)。"""
    dist_km = 10 ** (0.1238 * mag + 0.983)
    time_days = 10 ** (0.032 * mag + 2.7389) if mag >= 6.5 else 10 ** (0.5409 * mag - 0.547)
    return dist_km, time_days


# ==========================================
# 步驟 1：合併 4 個檔案、去重與能量換算
# ==========================================
dfs = []
for f in CSV_FILES:
    if os.path.exists(f):
        dfs.append(load_single_csv(f))
        print(f"已載入：{f}")
    else:
        print(f"找不到檔案（略過）：{f}")

if not dfs:
    raise FileNotFoundError("找不到指定的 4 個 CSV 檔案，請確認程式與 CSV 在同一資料夾。")

df = (
    pd.concat(dfs, ignore_index=True)
    .drop_duplicates(subset=["地震時間", "經度", "緯度", "規模"])
    .sort_values("地震時間")
    .reset_index(drop=True)
)
df["能量_J"] = 10 ** (4.8 + 1.5 * df["規模"])
print(f"\n合併去重後總筆數：{len(df):,} | 時間範圍：{df['地震時間'].min()} ~ {df['地震時間'].max()}")

# ==========================================
# 步驟 2：檢驗群聚傾向（空間直方圖 vs. 均勻分布 KL Divergence）
# ==========================================
H_cnt, xedges, yedges = np.histogram2d(df["經度"], df["緯度"], bins=(15, 15))
p_emp = H_cnt.ravel() / H_cnt.sum()
q_uni = np.full_like(p_emp, 1.0 / len(p_emp))
kl_div = float(np.sum(rel_entr(np.clip(p_emp, 1e-12, 1.0), q_uni)))

print("\n【1. 空間群聚傾向檢驗】")
print(f"KL Divergence D_KL(P || Uniform)：{kl_div:.4f} nats")
print(f"單一網格最高筆數：{H_cnt.max():.0f} 筆（均勻隨機分布期望值：{len(df) / len(p_emp):.1f} 筆）")

# ==========================================
# 步驟 3：密度導向分群（DBSCAN）與網格統計（STING 概念）
# ==========================================
# 依資料量自動調整 min_samples，並使用 ball_tree 加速球面距離分群
min_pts = max(30, int(len(df) * 0.0002))
eps_km = 25.0
coords_rad = np.radians(df[["緯度", "經度"]].to_numpy())

db = DBSCAN(eps=eps_km / 6371.0, min_samples=min_pts, metric="haversine", algorithm="ball_tree").fit(coords_rad)
df["cluster"] = db.labels_

n_clusters = len(set(db.labels_)) - (1 if -1 in db.labels_ else 0)
n_noise = int((db.labels_ == -1).sum())
mask = df["cluster"] != -1

sil_score = (
    silhouette_score(
        coords_rad[mask],
        df.loc[mask, "cluster"],
        metric="haversine",
        sample_size=min(15000, int(mask.sum())),
        random_state=42,
    )
    if mask.sum() > 1 and df.loc[mask, "cluster"].nunique() > 1
    else np.nan
)

print("\n【2. DBSCAN 空間分群與品質評估】")
print(f"參數：eps={eps_km} km, min_samples={min_pts}")
print(f"群聚數量：{n_clusters} 群 | 離群/雜訊點：{n_noise:,} 筆（佔 {n_noise / len(df) * 100:.2f}%）")
print(f"Silhouette Coefficient（排除雜訊抽樣評估）：{sil_score:.4f}")

# 網格化統計（STING 概念）
df["lon_bin"] = pd.cut(df["經度"], bins=16)
df["lat_bin"] = pd.cut(df["緯度"], bins=16)
grid_stats = (
    df.groupby(["lat_bin", "lon_bin"], observed=False)
    .agg(
        筆數=("規模", "count"),
        平均深度_km=("深度", "mean"),
        總能量_PJ=("能量_J", lambda s: s.sum() / 1e15),
    )
    .reset_index()
)
print("\n能量釋放最高的前 5 個空間網格：")
print(grid_stats.sort_values("總能量_PJ", ascending=False).head(5).to_string(index=False))

# ==========================================
# 步驟 4：時空演化分析（依 4 個年代階段比較）
# ==========================================
df["階段"] = pd.cut(
    df["地震時間"].dt.year,
    bins=[1979, 1995, 2005, 2014, 2025],
    labels=["1980-1995", "1996-2005", "2006-2014", "2015-2024"],
)
stage_stats = (
    df.groupby("階段", observed=False)
    .agg(
        筆數=("規模", "count"),
        平均經度=("經度", "mean"),
        平均緯度=("緯度", "mean"),
        平均深度_km=("深度", "mean"),
        中位深度_km=("深度", "median"),
        最大規模=("規模", "max"),
        總能量_PJ=("能量_J", lambda s: s.sum() / 1e15),
    )
    .reset_index()
)
print("\n【3. 各時間階段演化與質心移動】")
print(stage_stats.to_string(index=False))

# ==========================================
# 步驟 5：判斷五大獨立主震與其餘震各項指標
# ==========================================
claimed = np.zeros(len(df), dtype=bool)
mainshock_records = []
top5_sequences = []

for idx in df["規模"].sort_values(ascending=False).index:
    if claimed[idx]:
        continue
    ms = df.loc[idx]
    d_win, t_win = gk_window(float(ms["規模"]))

    # 改用秒數差換算天數篩選時間窗，避免 searchsorted 時間單位轉換錯誤
    later = df.iloc[idx + 1 :].copy()
    dt_days = (later["地震時間"] - ms["地震時間"]).dt.total_seconds() / 86400.0
    in_time = later[dt_days <= t_win].copy()
    in_time["距主震_天"] = dt_days[dt_days <= t_win]

    if len(in_time) > 0:
        in_time["距主震_km"] = haversine_km(
            ms["緯度"], ms["經度"], in_time["緯度"].to_numpy(), in_time["經度"].to_numpy()
        )
        after = in_time[(in_time["距主震_km"] <= d_win) & (in_time["規模"] <= ms["規模"])].copy()
    else:
        after = in_time.assign(距主震_km=pd.Series(dtype=float))

    claimed[after.index] = True

    ms_energy_pj = ms["能量_J"] / 1e15
    af_energy_pj = after["能量_J"].sum() / 1e15
    total_seq_pj = ms_energy_pj + af_energy_pj

    mainshock_records.append(
        {
            "排名": len(mainshock_records) + 1,
            "主震時間": ms["地震時間"].strftime("%Y-%m-%d %H:%M:%S"),
            "震央位置": f"({ms['經度']:.2f}°E, {ms['緯度']:.2f}°N)",
            "深度_km": round(float(ms["深度"]), 1),
            "主震規模": round(float(ms["規模"]), 2),
            "主震能量_PJ": round(ms_energy_pj, 3),
            "GK搜尋半徑_km": round(d_win, 1),
            "GK時間窗_天": round(t_win, 1),
            "餘震數量": len(after),
            "最大餘震規模": round(float(after["規模"].max()), 2) if len(after) > 0 else np.nan,
            "餘震總能量_PJ": round(af_energy_pj, 3),
            "餘震能量佔比_%": round(af_energy_pj / total_seq_pj * 100, 2) if total_seq_pj > 0 else 0.0,
            "餘震平均距離_km": round(float(after["距主震_km"].mean()), 1) if len(after) > 0 else np.nan,
            "餘震中位時間_天": round(float(after["距主震_天"].median()), 2) if len(after) > 0 else np.nan,
        }
    )
    top5_sequences.append((ms, after))
    if len(mainshock_records) == 5:
        break

df_top5 = pd.DataFrame(mainshock_records)
print("\n【4. 五大主震與其餘震序列各項指標】")
print(df_top5.to_string(index=False))

# ==========================================
# 步驟 6：視覺化（左：DBSCAN 空間分群；右：網格能量 + 階段質心 + 五大主震）
# ==========================================
plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6.2))

# 若點數過多，繪圖時抽樣 60,000 點維持流暢與清晰度
plot_df = df.sample(n=min(60000, len(df)), random_state=42)
noise_sub = plot_df[plot_df["cluster"] == -1]
clust_sub = plot_df[plot_df["cluster"] != -1]

ax1.scatter(noise_sub["經度"], noise_sub["緯度"], c="#9ca3af", s=3, alpha=0.35, label=f"離群/雜訊 ({n_noise:,} 筆)")
ax1.scatter(
    clust_sub["經度"],
    clust_sub["緯度"],
    c=clust_sub["cluster"],
    cmap="tab20",
    s=4,
    alpha=0.6,
    label=f"主要群聚 ({n_clusters} 群)",
)
ax1.set_title("1980-2024 空間 DBSCAN 分群與離群事件", fontsize=12)
ax1.set_xlabel("經度 (°E)")
ax1.set_ylabel("緯度 (°N)")
ax1.grid(True, linestyle="--", alpha=0.35)
ax1.legend(loc="best", fontsize=9)

H_e, xe, ye = np.histogram2d(df["經度"], df["緯度"], bins=(16, 16), weights=df["能量_J"] / 1e15)
im = ax2.imshow(H_e.T, origin="lower", aspect="auto", extent=[xe[0], xe[-1], ye[0], ye[-1]], cmap="YlOrRd")
cbar = plt.colorbar(im, ax=ax2)
cbar.set_label("網格總能量 (PJ)")

# 畫出各年代質心移動軌跡
ax2.plot(stage_stats["平均經度"], stage_stats["平均緯度"], color="#111827", linestyle="--", marker="o", linewidth=1.6, label="年代質心軌跡")
for _, row in stage_stats.iterrows():
    ax2.annotate(str(row["階段"]), (row["平均經度"], row["平均緯度"]), fontsize=8, xytext=(4, 4), textcoords="offset points")

# 標出五大主震位置
for rank, (ms, _) in enumerate(top5_sequences, 1):
    ax2.scatter(ms["經度"], ms["緯度"], marker="*", s=180, color="#2563eb", edgecolor="white", linewidth=0.8, zorder=6)
    ax2.annotate(f"#{rank} M{ms['規模']:.1f}", (ms["經度"], ms["緯度"]), fontsize=8.5, color="#1e3a8a", xytext=(5, -8), textcoords="offset points")

ax2.set_title("網格化能量、年代質心遷移與五大主震位置", fontsize=12)
ax2.set_xlabel("經度 (°E)")
ax2.set_ylabel("緯度 (°N)")
ax2.grid(True, linestyle="--", alpha=0.35)
ax2.legend(loc="best", fontsize=9)

plt.tight_layout()
plt.savefig("four_files_spatial_and_top5_mainshocks.png", dpi=150)
plt.show()