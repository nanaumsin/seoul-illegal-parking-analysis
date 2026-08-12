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
base = pd.read_csv("자치구별_이동량_단속_주차_병합.csv")[["gu", "total_cnt", "parking_spaces", "단속건수"]]
df = density.merge(base, on="gu")
y = df["단속건수"]

rA, pA = stats.pearsonr(df["density_2025"], y)
rB, pB = stats.pearsonr(df["total_cnt"], y)
rC, pC = stats.pearsonr(df["parking_spaces"], y)

X = sm.add_constant(df[["density_2025", "total_cnt", "parking_spaces"]])
model = sm.OLS(y, X).fit()
rD = np.sqrt(model.rsquared)
pD = model.f_pvalue
vif = [variance_inflation_factor(X.values, i) for i in range(1, X.shape[1])]

result = pd.DataFrame({
    "모델": ["A. 자동차밀집도 단독", "B. 유출입 단독", "C. 주차면수 단독", "D. 밀집도+유출입+주차면수 결합"],
    "R제곱": [rA**2, rB**2, rC**2, model.rsquared],
    "p-value": [pA, pB, pC, pD],
    "유의성(a=0.05)": ["유의하지 않음" if p >= 0.05 else "유의함" for p in [pA, pB, pC, pD]],
})
result.to_csv("밀집도_유출입_주차면수_3변수_결합분석.csv", encoding="utf-8-sig", index=False)
print(result.to_string(index=False))
print(f"\nVIF: 밀집도={vif[0]:.2f}, 유출입={vif[1]:.2f}, 주차면수={vif[2]:.2f}")

fig, ax = plt.subplots(figsize=(10, 7.5), dpi=150)
colors = ["#1baf7a", "#2a78d6", "#898781", "#4a3aa7"]
bars = ax.bar(result["모델"], result["R제곱"], color=colors, width=0.55)

for bar, r2, p in zip(bars, result["R제곱"], result["p-value"]):
    sig_mark = "*" if p < 0.05 else "n.s."
    ax.annotate(f"R²={r2:.3f}\n({r2*100:.1f}%)\n(p={p:.3f}, {sig_mark})",
                (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9.5)

ax.set_ylim(0, 0.48)
ax.set_ylabel("결정계수 (R²)")
ax.set_title("단속건수 설명력(R²): 밀집도·유출입·주차면수 단독 vs 3개 결합")
ax.set_xticks(range(len(result)))
ax.set_xticklabels(result["모델"], rotation=0, fontsize=8.8)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.grid(axis="y", linestyle="-", linewidth=0.5, color="#e1e0d9", zorder=0)
ax.set_axisbelow(True)

fig.text(0.5, -0.06,
          f"주: 3개 결합(D)의 VIF는 밀집도={vif[0]:.1f}, 유출입={vif[1]:.1f}, 주차면수={vif[2]:.1f}로\n"
          "유출입·주차면수는 다중공선성이 '심각' 수준(VIF>10)까지 악화됨. 밀집도를 추가해도 2변수 결합(R²=0.401)과\n"
          "거의 같은 R²=0.402에 그치고, 밀집도의 개별 유의성은 오히려 사라짐(p=0.878) — 밀집도가 주차면수와\n"
          "겹치는 정보(상호상관 r=-0.40)를 갖고 있어 추가 설명력이 거의 없다는 뜻.",
          ha="center", fontsize=9, color="#52514e")

fig.tight_layout()
fig.savefig("밀집도_유출입_주차면수_3변수_결합분석.png", facecolor="white", bbox_inches="tight")
print("\n저장 완료: 밀집도_유출입_주차면수_3변수_결합분석.csv, .png")
