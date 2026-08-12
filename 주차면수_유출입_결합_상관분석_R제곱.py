import pandas as pd
import numpy as np
from scipy import stats
import statsmodels.api as sm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

df = pd.read_csv("자치구별_이동량_단속_주차_병합.csv")
y = df["단속건수"]

rA, pA = stats.pearsonr(df["parking_spaces"], y)
rB, pB = stats.pearsonr(df["total_cnt"], y)
X = sm.add_constant(df[["parking_spaces", "total_cnt"]])
model = sm.OLS(y, X).fit()
rC2 = model.rsquared
pC = model.f_pvalue

result = pd.DataFrame({
    "모델": ["A. 주차면수 단독", "B. 유출입(총이동량) 단독", "C. 주차면수 + 유출입 결합(다중회귀)"],
    "R제곱": [rA**2, rB**2, rC2],
    "p-value": [pA, pB, pC],
    "유의성(a=0.05)": ["유의하지 않음" if pA >= 0.05 else "유의함",
                    "유의하지 않음" if pB >= 0.05 else "유의함",
                    "유의하지 않음" if pC >= 0.05 else "유의함"],
})
result.to_csv("주차면수_유출입_결합_상관분석_R제곱.csv", encoding="utf-8-sig", index=False)
print(result.to_string(index=False))

fig, ax = plt.subplots(figsize=(9, 7), dpi=150)
colors = ["#898781", "#2a78d6", "#1baf7a"]
bars = ax.bar(result["모델"], result["R제곱"], color=colors, width=0.55)

for bar, r2, p in zip(bars, result["R제곱"], result["p-value"]):
    sig_mark = "*" if p < 0.05 else "n.s."
    ax.annotate(f"R² = {r2:.3f}\n({r2*100:.1f}% 설명)\n(p = {p:.3f}, {sig_mark})",
                (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                textcoords="offset points", xytext=(0, 8), ha="center", fontsize=10)

ax.set_ylim(0, 0.5)
ax.set_ylabel("결정계수 (R²) - 단속건수 분산 설명 비율")
ax.set_title("단속건수 설명력(R²): 주차면수 단독 vs 유출입 단독 vs 결합")
ax.set_xticks(range(len(result)))
ax.set_xticklabels(result["모델"], rotation=0, fontsize=9)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.grid(axis="y", linestyle="-", linewidth=0.5, color="#e1e0d9", zorder=0)
ax.set_axisbelow(True)

fig.text(0.5, -0.05,
          "주: R²(결정계수)는 \"단속건수 차이 중 몇 %가 이 변수(들)로 설명되는가\"를 뜻함.\n"
          "결합 모델의 R² 상승은 두 변수의 상호상관(r=0.91)에 따른 억제효과 성격이 강해 개별 계수 해석에는 주의 필요.",
          ha="center", fontsize=9.5, color="#52514e")

fig.tight_layout()
fig.savefig("주차면수_유출입_결합_상관분석_R제곱.png", facecolor="white", bbox_inches="tight")
print("\n저장 완료: 주차면수_유출입_결합_상관분석_R제곱.csv, 주차면수_유출입_결합_상관분석_R제곱.png")
