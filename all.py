import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import rel_entr
from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score

MAIN_FILES = [
    "1980-1995.csv",
    "1995-2005.csv",
    "2005-2014.csv",
    "2014-2024.csv",
]
NO_311_FILE = "2005-2014(no 311).csv"
FALLBACK_COLS = ["地震時間", "經度", "緯度", "規模", "深度"]


def load_earthquake_csv(path: str) -> pd.DataFrame:
    """自動辨識編碼與欄位（支援 time/mag、地震時間/規模 或無標頭 5 欄）。"""
    df = None
    for enc in ("utf-8-sig", "utf-8", "big5", "cp950"):
        try:
            temp = pd.read_csv(path, encoding=enc)
            temp.columns = [str(c).strip() for c in temp.columns]
            if "time" in temp.columns and "mag" in temp.columns:
                rename_map = {"time": "地震時間", "mag": "規模"}
                for src, dst in [("latitude", "緯度"), ("longitude", "經度"), ("depth", "深度")]:
                    if src in temp.columns:
                        rename_map[src] = dst
                df = temp.rename(columns=rename_map)
                break
            if "地震時間" in temp.columns and "規模" in temp.columns:
                df = temp
                break

            no_hdr = pd.read_csv(path, header=None, encoding=enc)
            if no_hdr.shape[1] >= 5:
                no_hdr = no_hdr.iloc[:, :5]
                no_hdr.columns = FALLBACK_COLS
                df = no_hdr
                break
        except UnicodeDecodeError:
            continue

    if df is None:
        raise ValueError(f"無法讀取或辨識欄位：{path}")

    df["地震時間"] = pd.to_datetime(df["地震時間"], errors="coerce", utc=True)
    for col in ["經度", "緯度", "規模", "深度"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    req = [c for c in ["地震時間", "經度", "緯度", "規模"] if c in df.columns]
    df = df.dropna(subset=req).copy()
    if "深度" not in df.columns:
        df["深度"] = np.nan
    df["能量_J"] = 10 ** (4.8 + 1.5 * df["規模"])
    return df


def analyze_spatial_evolution(df: pd.DataFrame, tag: str = "全目錄"):
    df = df.sort_values("地震時間").drop_duplicates(subset=["地震時間", "經度", "緯度", "規模"]).reset_index(drop=True)

    # 1. 空間直方圖與均勻分布 KL Divergence
    H_cnt, _, _ = np.histogram2d(df["經度"], df["緯度"], bins=(15, 15))
    p_emp = H_cnt.ravel() / H_cnt.sum()
    q_uni = np.full_like(p_emp, 1.0 / len(p_emp))
    kl_div = float(np.sum(rel_entr(np.clip(p_emp, 1e-12, 1.0), q_uni)))

    # 2. Haversine DBSCAN 空間分群與輪廓係數
    coords_rad = np.radians(df[["緯度", "經度"]].to_numpy())
    db = DBSCAN(eps=60.0 / 6371.0, min_samples=30, metric="haversine").fit(coords_rad)
    df["cluster"] = db.labels_
    n_clusters = len(set(db.labels_)) - (1 if -1 in db.labels_ else 0)
    n_noise = int((db.labels_ == -1).sum())
    mask = df["cluster"] != -1
    sil_non_noise = (
        silhouette_score(coords_rad[mask], df.loc[mask, "cluster"], metric="haversine")
        if mask.sum() > 1 and df.loc[mask, "cluster"].nunique() > 1
        else np.nan
    )

    # 3. 網格化統計（STING 概念）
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

    # 4. 時空演化（依年代／重大事件階段切分）
    df["階段"] = pd.cut(
        df["地震時間"].dt.year,
        bins=[1979, 1994, 2004, 2014, 2025],
        labels=["1980-1994", "1995-2004", "2005-2014", "2015-2024"],
    )
    stage_stats = (
        df.groupby("階段", observed=False)
        .agg(
            筆數=("規模", "count"),
            平均經度=("經度", "mean"),
            平均緯度=("緯度", "mean"),
            中位深度_km=("深度", "median"),
            最大規模=("規模", "max"),
            總能量_PJ=("能量_J", lambda s: s.sum() / 1e15),
        )
        .reset_index()
    )

    print(f"\n=== [{tag}] 空間群聚與演化摘要（共 {len(df):,} 筆）===")
    print(f"KL Divergence D_KL(P || Uniform): {kl_div:.4f} nats")
    print(f"DBSCAN 群數: {n_clusters} | 離群/雜訊: {n_noise} ({n_noise / len(df) * 100:.2f}%) | Silhouette(非雜訊): {sil_non_noise:.4f}")
    print("\n各階段質心、深度與能量：")
    print(stage_stats.to_string(index=False))
    print("\n能量最高前 5 個網格：")
    print(grid_stats.sort_values("總能量_PJ", ascending=False).head(5).to_string(index=False))
    return df, stage_stats


# 讀取主 4 檔並分析
main_dfs = [load_earthquake_csv(f) for f in MAIN_FILES if os.path.exists(f)]
df_main, stage_main = analyze_spatial_evolution(pd.concat(main_dfs, ignore_index=True), "1980-2024 主目錄")

# 若存在 2005-2014(no 311).csv，另做剔除 311 對照
if os.path.exists(NO_311_FILE):
    df_no311 = load_earthquake_csv(NO_311_FILE)
    print(f"\n[對照] {NO_311_FILE} 筆數: {len(df_no311):,}，總能量: {df_no311['能量_J'].sum() / 1e15:.3f} PJ，平均質心: ({df_no311['經度'].mean():.2f}°E, {df_no311['緯度'].mean():.2f}°N)")