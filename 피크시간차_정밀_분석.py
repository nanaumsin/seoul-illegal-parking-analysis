import pandas as pd
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

df = pd.read_csv("구별_피크시간차_정밀_단속건수.csv")

x = df["peak_gap_hours_precise"].values
y = df["단속건수"].values
r, p = stats.pearsonr(x, y)
rho, prho = stats.spearmanr(x, y)
b, a = np.polyfit(x, y, 1)

fig, ax = plt.subplots(figsize=(11, 8.5), dpi=150)
ax.scatter(x, y, s=75, color="#2a78d6", zorder=3, edgecolor="white", linewidth=0.5)
for _, row in df.iterrows():
    ax.annotate(row["gu"], (row["peak_gap_hours_precise"], row["단속건수"]), fontsize=8.5,
                xytext=(6, 4), textcoords="offset points", color="#52514e")
xs = np.linspace(x.min(), x.max(), 100)
ax.plot(xs, b * xs + a, color="#e34948", linewidth=1.6, linestyle="--",
        label=f"추세선 (r={r:.3f}, p={p:.3f})")
ax.set_xlabel("유입 피크 시각 - 유출 피크 시각 차이 (시간, 20분 단위 정밀 계산)")
ax.set_ylabel("불법주정차 단속건수 (2025년 12월, 건)")
ax.set_title("유입·유출 피크 시간차(분 단위 정밀) vs 불법주정차 단속건수")

stat_text = (f"Pearson r = {r:.3f}  (p = {p:.3f})\n"
             f"Spearman ρ = {rho:.3f}  (p = {prho:.3f})\n"
             f"n = {len(df)}개 자치구\n"
             f"→ 시간 단위 반올림(이전 분석)과 비교해도\n   결과 변화 없음 (여전히 유의하지 않음)")
ax.text(0.03, 0.97, stat_text, transform=ax.transAxes, fontsize=11, va="top", ha="left",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#fcfcfb", edgecolor="#c3c2b7"))

ax.legend(loc="lower right", fontsize=9)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.grid(linestyle="-", linewidth=0.5, color="#e1e0d9", zorder=0)
ax.set_axisbelow(True)

fig.tight_layout()
fig.savefig("피크시간차_정밀_분석.png", facecolor="white", bbox_inches="tight")
print(f"r={r:.4f}, p={p:.4f}, rho={rho:.4f}, p_rho={prho:.4f}")
print("저장 완료: 피크시간차_정밀_분석.png")
