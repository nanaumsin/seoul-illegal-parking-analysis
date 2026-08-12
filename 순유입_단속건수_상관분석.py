import pandas as pd
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

df = pd.read_csv("자치구별_이동량_단속건수_병합.csv")

x = df["net_cnt"].values
y = df["단속건수"].values
r, p = stats.pearsonr(x, y)
b, a = np.polyfit(x, y, 1)

fig, ax = plt.subplots(figsize=(10, 8), dpi=150)

colors = ["#e34948" if v < 0 else "#2a78d6" for v in x]
ax.scatter(x, y, s=70, c=colors, zorder=3)
for _, row in df.iterrows():
    ax.annotate(row["gu"], (row["net_cnt"], row["단속건수"]), fontsize=9,
                xytext=(6, 5), textcoords="offset points", color="#52514e")

xs = np.linspace(x.min(), x.max(), 100)
ax.plot(xs, b * xs + a, color="#0b0b0b", linewidth=1.6, linestyle="--", zorder=2,
        label=f"추세선 (r = {r:.3f}, p = {p:.3f}, n = {len(df)})")

ax.axvline(0, color="#c3c2b7", linewidth=1)
ax.set_xlabel("순유입 (도착 - 출발, 건) · 왼쪽=순유출 / 오른쪽=순유입")
ax.set_ylabel("불법주정차 단속건수 (건)")
ax.set_title("서울 자치구 순유입(자차) vs 불법주정차 단속건수 (2025년 12월)")
ax.legend(loc="upper right")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.grid(linestyle="-", linewidth=0.5, color="#e1e0d9", zorder=0)
ax.set_axisbelow(True)

fig.text(0.5, -0.02,
          "주: 파란 점=순유입 구, 빨간 점=순유출 구 / p=0.045로 α=0.05는 통과하지만 4개 지표 동시검정 기준 본페로니 보정(0.0125)은 통과하지 못함 → 참고용",
          ha="center", fontsize=9, color="#898781")

fig.tight_layout()
fig.savefig("순유입_단속건수_상관분석.png", facecolor="white", bbox_inches="tight")
print(f"r={r:.3f}, p={p:.4f}")
print("저장 완료: 순유입_단속건수_상관분석.png")
