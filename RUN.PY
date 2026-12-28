import matplotlib.pyplot as plt
import pandas as pd

csv_path = "歷史地震_639317488889630876_no2025.csv"
col_names = ["地震時間", "經度", "緯度", "規模", "深度"]

# 1. 讀取 CSV（自動處理有無標頭列與 Big5 編碼）
df = pd.read_csv(csv_path, encoding="big5")
df.columns = [str(c).strip() for c in df.columns]

if "地震時間" not in df.columns:
    df = pd.read_csv(csv_path, header=None, names=col_names, encoding="big5")

# 2. 清理時間與規模欄位並依時間排序
df["地震時間"] = pd.to_datetime(df["地震時間"], errors="coerce")
df["規模"] = pd.to_numeric(df["規模"], errors="coerce")
df = df.dropna(subset=["地震時間", "規模"]).sort_values("地震時間").reset_index(drop=True)

# 3. 計算單次地震能量（焦耳 J），保留真實西元年排序並產生兩位數年份標籤
df["能量_J"] = 10 ** (4.8 + 1.5 * df["規模"])
df["西元年"] = df["地震時間"].dt.year
df["年份"] = df["西元年"].astype(str).str[2:]

# 4. 依「西元年」排序彙總每年總輸出能量（1 PJ = 10^15 J）
yearly_energy = (
    df.groupby(["西元年", "年份"], as_index=False)
    .agg(
        地震次數=("規模", "count"),
        最大規模=("規模", "max"),
        年總能量_J=("能量_J", "sum"),
    )
    .sort_values("西元年")
    .assign(年總能量_PJ=lambda x: x["年總能量_J"] / 1e15)
)

# 鎖定真實時間順序作為繪圖類別順序（確保 1999(99) -> 2000(00) -> ... -> 2020(20)）
yearly_energy["年份"] = pd.Categorical(
    yearly_energy["年份"],
    categories=yearly_energy["年份"].tolist(),
    ordered=True,
)

print(yearly_energy[["西元年", "年份", "地震次數", "最大規模", "年總能量_PJ"]].to_string(index=False))

# 5. 設定中文字型並繪製長條圖（數值標在長條頭上）
plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

fig, ax = plt.subplots(figsize=(10, 5))
bars = ax.bar(yearly_energy["年份"], yearly_energy["年總能量_PJ"], color="#1d4ed8", width=0.55)

max_val = yearly_energy["年總能量_PJ"].max()
for bar, val in zip(bars, yearly_energy["年總能量_PJ"]):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        val + max_val * 0.02,
        f"{val:.3f}",
        ha="center",
        va="bottom",
        fontsize=9,
    )

ax.set_ylim(0, max_val * 1.15)
ax.set_title("每年地震總輸出能量 (PJ)", fontsize=14, pad=12)
ax.set_xlabel("年份", fontsize=11)
ax.set_ylabel("能量 (PJ)", fontsize=11)
ax.grid(axis="y", linestyle="--", alpha=0.4)

plt.tight_layout()
plt.savefig("yearly_energy_sorted.png", dpi=150)
plt.show()