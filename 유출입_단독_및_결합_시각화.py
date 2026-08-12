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
y = df["단속건수"].values


def ci_band(x, y):
    b, a = np.polyfit(x, y, 1)
    xs = np.linspace(x.min(), x.max(), 200)
    yhat = b * xs + a
    resid = y - (b * x + a)
    dof = len(x) - 2
    s_err = np.sqrt(np.sum(resid ** 2) / dof)
    x_mean = x.mean()
    sxx = np.sum((x - x_mean) ** 2)
    se_fit = s_err * np.sqrt(1 / len(x) + (xs - x_mean) ** 2 / sxx)
    t_val = stats.t.ppf(0.975, dof)
    return xs, yhat, t_val * se_fit


# ============ 그래프 1: 유출입(총이동량) 단독 vs 단속건수 ============
x1 = df["total_cnt"].values
r1, p1 = stats.pearsonr(x1, y)
rho1, prho1 = stats.spearmanr(x1, y)
xs1, yhat1, ci1 = ci_band(x1, y)

fig1, ax1 = plt.subplots(figsize=(11, 8.5), dpi=150)
ax1.fill_between(xs1, yhat1 - ci1, yhat1 + ci1, color="#898781", alpha=0.15, label="회귀선 95% 신뢰구간")
ax1.plot(xs1, yhat1, color="#898781", linewidth=1.8, linestyle="--", label="추세선")
ax1.scatter(x1, y, s=75, color="#eb6834", zorder=3, edgecolor="white", linewidth=0.5)
for _, row in df.iterrows():
    ax1.annotate(row["gu"], (row["total_cnt"], row["단속건수"]), fontsize=8.5,
                 xytext=(6, 4), textcoords="offset points", color="#52514e")
ax1.set_xlabel("유출입(총이동량, 유출+유입, 건)")
ax1.set_ylabel("불법주정차 단속건수 (2025년 12월, 건)")
sig1 = "유의하지 않음" if p1 >= 0.05 else "유의함"
ax1.set_title(f"서울 자치구 유출입(총이동량) vs 불법주정차 단속건수 ({sig1})")
ax1.xaxis.set_major_formatter(lambda v, pos: f"{v/1e6:.0f}M")
stat_text1 = (f"Pearson r = {r1:.3f}  (p = {p1:.3f})\n"
              f"Spearman ρ = {rho1:.3f}  (p = {prho1:.3f})\n"
              f"n = {len(df)}개 자치구")
ax1.text(0.03, 0.97, stat_text1, transform=ax1.transAxes, fontsize=11, va="top", ha="left",
          bbox=dict(boxstyle="round,pad=0.5", facecolor="#fcfcfb", edgecolor="#c3c2b7"))
ax1.legend(loc="lower right", fontsize=9)
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)
ax1.grid(linestyle="-", linewidth=0.5, color="#e1e0d9", zorder=0)
ax1.set_axisbelow(True)
fig1.tight_layout()
fig1.savefig("유출입_단속건수_무상관_비교.png", facecolor="white", bbox_inches="tight")
print(f"[유출입 단독] r={r1:.4f}, p={p1:.4f}")

# ============ 그래프 2: 결합 모델 (실제 vs 예측) ============
X = sm.add_constant(df[["parking_spaces", "total_cnt"]])
model = sm.OLS(y, X).fit()
pred = model.predict(X)
R = np.sqrt(model.rsquared)

xs2, yhat2, ci2 = ci_band(pred.values, y)

fig2, ax2 = plt.subplots(figsize=(11, 8.5), dpi=150)
lims = [min(y.min(), pred.min()) - 500, max(y.max(), pred.max()) + 500]
ax2.plot(lims, lims, color="#c3c2b7", linewidth=1.2, linestyle=":", label="완벽히 일치하는 기준선 (y = x)")
ax2.fill_between(xs2, yhat2 - ci2, yhat2 + ci2, color="#898781", alpha=0.15, label="회귀선 95% 신뢰구간")
ax2.plot(xs2, yhat2, color="#898781", linewidth=1.8, linestyle="--", label="추세선")
ax2.scatter(pred, y, s=75, color="#1baf7a", zorder=3, edgecolor="white", linewidth=0.5)
for _, row in df.iterrows():
    xp = pred.loc[row.name]
    ax2.annotate(row["gu"], (xp, row["단속건수"]), fontsize=8.5,
                 xytext=(6, 4), textcoords="offset points", color="#52514e")
ax2.set_xlabel("모델 예측값 (주차면수 + 유출입 결합 회귀)")
ax2.set_ylabel("실제 단속건수 (2025년 12월, 건)")
ax2.set_title(f"주차면수 + 유출입 결합 모델: 예측값 vs 실제값 (R = {R:.3f}, R² = {model.rsquared:.3f})")
stat_text2 = (f"다중 상관계수 R = {R:.3f}\n"
              f"R² = {model.rsquared:.3f}\n"
              f"F검정 p = {model.f_pvalue:.4f}\n"
              f"n = {len(df)}개 자치구")
ax2.text(0.03, 0.97, stat_text2, transform=ax2.transAxes, fontsize=11, va="top", ha="left",
          bbox=dict(boxstyle="round,pad=0.5", facecolor="#fcfcfb", edgecolor="#c3c2b7"))
ax2.legend(loc="lower right", fontsize=9)
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)
ax2.grid(linestyle="-", linewidth=0.5, color="#e1e0d9", zorder=0)
ax2.set_axisbelow(True)
fig2.tight_layout()
fig2.savefig("주차면수_유출입_결합모델_적합도.png", facecolor="white", bbox_inches="tight")
print(f"[결합 모델] R={R:.4f}, R^2={model.rsquared:.4f}, F p={model.f_pvalue:.4f}")

print("\n저장 완료: 유출입_단속건수_무상관_비교.png, 주차면수_유출입_결합모델_적합도.png")
