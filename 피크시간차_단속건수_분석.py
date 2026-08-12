import pandas as pd
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

df = pd.read_csv("구별_피크시간차_단속건수.csv")

fig, axes = plt.subplots(1, 2, figsize=(16, 7.5), dpi=150)

# 1. 유입/유출 피크 시간차 vs 단속건수
x1 = df["peak_gap_hours"].values
y = df["단속건수"].values
r1, p1 = stats.pearsonr(x1, y)
ax = axes[0]
ax.scatter(x1, y, s=70, color="#2a78d6", zorder=3)
for _, row in df.iterrows():
    ax.annotate(row["gu"], (row["peak_gap_hours"], row["단속건수"]), fontsize=8.5,
                xytext=(6, 4), textcoords="offset points", color="#52514e")
b, a = np.polyfit(x1, y, 1)
xs = np.linspace(x1.min(), x1.max(), 100)
ax.plot(xs, b * xs + a, color="#e34948", linewidth=1.6, linestyle="--", label=f"추세선 (r={r1:.3f}, p={p1:.3f})")
ax.set_xlabel("유입 피크 시각 - 유출 피크 시각 차이 (시간)")
ax.set_ylabel("불법주정차 단속건수 (2025년 12월, 건)")
ax.set_title("가설1: 유입·유출 피크 시간차가 클수록 단속이 많다?")
ax.legend(loc="upper right", fontsize=9)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.grid(linestyle="-", linewidth=0.5, color="#e1e0d9", zorder=0)
ax.set_axisbelow(True)

# 2. 순유입 부호 전환 횟수(회전율/혼합도) vs 단속건수
x2 = df["sign_changes"].values
r2, p2 = stats.pearsonr(x2, y)
ax2 = axes[1]
ax2.scatter(x2, y, s=70, color="#1baf7a", zorder=3)
for _, row in df.iterrows():
    ax2.annotate(row["gu"], (row["sign_changes"], row["단속건수"]), fontsize=8.5,
                 xytext=(6, 4), textcoords="offset points", color="#52514e")
b2, a2 = np.polyfit(x2, y, 1)
xs2 = np.linspace(x2.min(), x2.max(), 100)
ax2.plot(xs2, b2 * xs2 + a2, color="#e34948", linewidth=1.6, linestyle="--", label=f"추세선 (r={r2:.3f}, p={p2:.3f})")
ax2.set_xlabel("하루 중 순유입↔순유출 전환 횟수 (혼합/회전율 정도)")
ax2.set_ylabel("불법주정차 단속건수 (2025년 12월, 건)")
ax2.set_title("가설2: 유입·유출이 자주 뒤바뀔수록(회전율↑) 단속이 많다?")
ax2.legend(loc="upper right", fontsize=9)
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)
ax2.grid(linestyle="-", linewidth=0.5, color="#e1e0d9", zorder=0)
ax2.set_axisbelow(True)

fig.suptitle("서울 자치구 유출입 시간 패턴과 불법주정차 단속건수의 관계 (둘 다 유의하지 않음)", fontsize=13, y=1.03)
fig.tight_layout()
fig.savefig("피크시간차_단속건수_분석.png", facecolor="white", bbox_inches="tight")

print(f"가설1 (피크시간차): r={r1:.3f}, p={p1:.3f}")
print(f"가설2 (부호전환횟수): r={r2:.3f}, p={p2:.3f}")
print("저장 완료: 피크시간차_단속건수_분석.png")
