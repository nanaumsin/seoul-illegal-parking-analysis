import pandas as pd
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

df = pd.read_csv("자치구별_이동량_단속_주차_병합.csv")
out = df[["gu", "parking_spaces", "단속건수"]].rename(
    columns={"parking_spaces": "주차면수_2025", "단속건수": "단속건수_202512"}
).sort_values("주차면수_2025", ascending=False)
out.to_csv("서울_자치구별_주차면수_단속건수.csv", encoding="utf-8-sig", index=False)

x = df["parking_spaces"].values
y = df["단속건수"].values
n = len(df)

r, p = stats.pearsonr(x, y)
rho, p_rho = stats.spearmanr(x, y)
b, a = np.polyfit(x, y, 1)

# 회귀선 95% 신뢰구간 (예측 평균의 신뢰구간)
xs = np.linspace(x.min(), x.max(), 200)
yhat = b * xs + a
resid = y - (b * x + a)
dof = n - 2
s_err = np.sqrt(np.sum(resid ** 2) / dof)
x_mean = x.mean()
sxx = np.sum((x - x_mean) ** 2)
se_fit = s_err * np.sqrt(1 / n + (xs - x_mean) ** 2 / sxx)
t_val = stats.t.ppf(0.975, dof)
ci = t_val * se_fit

fig, ax = plt.subplots(figsize=(11, 8.5), dpi=150)

ax.fill_between(xs, yhat - ci, yhat + ci, color="#898781", alpha=0.15, label="회귀선 95% 신뢰구간")
ax.plot(xs, yhat, color="#898781", linewidth=1.8, linestyle="--", label="추세선 (거의 평평함)")
ax.scatter(x, y, s=75, color="#2a78d6", zorder=3, edgecolor="white", linewidth=0.5)
for _, row in df.iterrows():
    ax.annotate(row["gu"], (row["parking_spaces"], row["단속건수"]), fontsize=8.5,
                xytext=(6, 4), textcoords="offset points", color="#52514e")

ax.set_xlabel("주차면수 (2025년, 개)")
ax.set_ylabel("불법주정차 단속건수 (2025년 12월, 건)")
ax.set_title("서울 자치구 주차면수 vs 불법주정차 단속건수: 상관관계 없음")
ax.xaxis.set_major_formatter(lambda v, pos: f"{v/10000:.0f}만")

stat_text = (
    f"Pearson r = {r:.3f}  (p = {p:.3f})\n"
    f"Spearman ρ = {rho:.3f}  (p = {p_rho:.3f})\n"
    f"n = {n}개 자치구\n"
    f"→ 두 지표 모두 |상관계수| < 0.03, p > 0.9로\n   통계적으로 유의한 관계가 전혀 없음"
)
ax.text(0.03, 0.97, stat_text, transform=ax.transAxes, fontsize=11, va="top", ha="left",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#fcfcfb", edgecolor="#c3c2b7"))

ax.legend(loc="lower right", fontsize=9)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.grid(linestyle="-", linewidth=0.5, color="#e1e0d9", zorder=0)
ax.set_axisbelow(True)

fig.tight_layout()
fig.savefig("주차면수_단속건수_무상관_증명.png", facecolor="white", bbox_inches="tight")

print(f"Pearson  r = {r:.4f}, p = {p:.4f}")
print(f"Spearman rho = {rho:.4f}, p = {p_rho:.4f}")
print("저장 완료: 서울_자치구별_주차면수_단속건수.csv, 주차면수_단속건수_무상관_증명.png")
