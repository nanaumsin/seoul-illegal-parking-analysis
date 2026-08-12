import pandas as pd
import numpy as np
from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

density = pd.read_csv("⭐서울시_자치구별_자동차밀집도_불법주정차단속_전치.csv")
density.columns = ["gu", "density_2025", "enforcement"]
move = pd.read_csv("자치구별_이동량_단속_주차_병합.csv")[["gu", "total_cnt", "단속건수"]]
df = density.merge(move, on="gu")
y = df["단속건수"]

rA, pA = stats.pearsonr(df["density_2025"], y)
rB, pB = stats.pearsonr(df["total_cnt"], y)
X = sm.add_constant(df[["density_2025", "total_cnt"]])
model = sm.OLS(y, X).fit()
rC = np.sqrt(model.rsquared)
pC = model.f_pvalue
r_xx, _ = stats.pearsonr(df["density_2025"], df["total_cnt"])
vif = variance_inflation_factor(X.values, 1)

result = pd.DataFrame({
    "모델": ["A. 자동차밀집도 단독", "B. 유출입(총이동량) 단독", "C. 밀집도 + 유출입 결합(다중회귀)"],
    "R제곱": [rA**2, rB**2, model.rsquared],
    "p-value": [pA, pB, pC],
    "유의성(a=0.05)": ["유의하지 않음" if pA >= 0.05 else "유의함",
                    "유의하지 않음" if pB >= 0.05 else "유의함",
                    "유의하지 않음" if pC >= 0.05 else "유의함"],
})
result.to_csv("밀집도_유출입_결합_R제곱분석.csv", encoding="utf-8-sig", index=False)
print(result.to_string(index=False))
print(f"\n밀집도-유출입 상호상관 r={r_xx:.3f}, VIF={vif:.2f} (다중공선성 거의 없음)")

fig, ax = plt.subplots(figsize=(9, 7), dpi=150)
colors = ["#1baf7a", "#2a78d6", "#4a3aa7"]
bars = ax.bar(result["모델"], result["R제곱"], color=colors, width=0.55)

for bar, r2, p in zip(bars, result["R제곱"], result["p-value"]):
    sig_mark = "*" if p < 0.05 else "n.s."
    ax.annotate(f"R² = {r2:.3f}\n({r2*100:.1f}% 설명)\n(p = {p:.3f}, {sig_mark})",
                (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                textcoords="offset points", xytext=(0, 8), ha="center", fontsize=10)

ax.set_ylim(0, 0.35)
ax.set_ylabel("결정계수 (R²) - 단속건수 분산 설명 비율")
ax.set_title("단속건수 설명력(R²): 자동차밀집도 단독 vs 유출입 단독 vs 결합")
ax.set_xticks(range(len(result)))
ax.set_xticklabels(result["모델"], rotation=0, fontsize=9)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.grid(axis="y", linestyle="-", linewidth=0.5, color="#e1e0d9", zorder=0)
ax.set_axisbelow(True)

fig.text(0.5, -0.05,
          f"주: 자동차밀집도와 유출입(총이동량)의 상호상관 r={r_xx:.2f}, VIF={vif:.2f}로 다중공선성이 거의 없음\n"
          "(이전 주차면수+유출입 조합과 달리 두 변수가 서로 독립적이라 결합 결과를 더 신뢰할 수 있음).",
          ha="center", fontsize=9.5, color="#52514e")

fig.tight_layout()
fig.savefig("밀집도_유출입_결합_R제곱분석.png", facecolor="white", bbox_inches="tight")
print("\n저장 완료: 밀집도_유출입_결합_R제곱분석.csv, 밀집도_유출입_결합_R제곱분석.png")
