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

df = pd.read_csv("자치구별_이동량_단속_주차_병합.csv")

# 1. 주차밀집도(등록차량/주차면수) 단독 상관
x = df["car_to_space_ratio"].values
y = df["단속건수"].values
r, p = stats.pearsonr(x, y)
b, a = np.polyfit(x, y, 1)
print(f"[단독] 주차밀집도(car_to_space_ratio) vs 단속건수: r={r:.3f}, p={p:.4f}")

# 2. 영등포구 제외 민감도
df_no_out = df[df["gu"] != "영등포구"]
r2, p2 = stats.pearsonr(df_no_out["total_cnt"], df_no_out["단속건수"])
print(f"[영등포구 제외] 총이동량 vs 단속건수: r={r2:.3f}, p={p2:.4f} (원래 r=0.279)")

# 3. 다중회귀: 단속건수 ~ 총이동량 + 주차밀집도 (표준화 계수)
X = df[["total_cnt", "car_to_space_ratio"]].copy()
X_std = (X - X.mean()) / X.std()
X_std_const = sm.add_constant(X_std)
model = sm.OLS(df["단속건수"], X_std_const).fit()
print(model.summary())

vif = pd.DataFrame({"variable": X_std_const.columns,
                     "VIF": [variance_inflation_factor(X_std_const.values, i) for i in range(X_std_const.shape[1])]})
print(vif)

# ---------------- 시각화 ----------------
fig, axes = plt.subplots(1, 2, figsize=(16, 8), dpi=150)

ax = axes[0]
ax.scatter(x, y, s=70, color="#1baf7a", zorder=3)
for _, row in df.iterrows():
    ax.annotate(row["gu"], (row["car_to_space_ratio"], row["단속건수"]), fontsize=9,
                xytext=(6, 5), textcoords="offset points", color="#52514e")
xs = np.linspace(x.min(), x.max(), 100)
ax.plot(xs, b * xs + a, color="#e34948", linewidth=1.8, linestyle="--",
        label=f"추세선 (r = {r:.3f}, p = {p:.3f}, n = {len(df)})")
ax.set_xlabel("주차밀집도 (등록차량수 / 주차면수, 2025)")
ax.set_ylabel("불법주정차 단속건수 (건)")
ax.set_title("자치구별 주차밀집도 vs 불법주정차 단속건수")
ax.legend(loc="upper right")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.grid(linestyle="-", linewidth=0.5, color="#e1e0d9", zorder=0)
ax.set_axisbelow(True)

# 오른쪽: 다중회귀 표준화 계수 + 95% 신뢰구간
ax2 = axes[1]
params = model.params.drop("const")
conf = model.conf_int().drop("const")
labels = ["총 이동량\n(유출+유입)", "주차밀집도\n(차량/주차면)"]
y_pos = np.arange(len(params))
errors = [(params.iloc[i] - conf.iloc[i, 0], conf.iloc[i, 1] - params.iloc[i]) for i in range(len(params))]
err_lower = [e[0] for e in errors]
err_upper = [e[1] for e in errors]
colors = ["#2a78d6", "#1baf7a"]
ax2.barh(y_pos, params.values, xerr=[err_lower, err_upper], color=colors, height=0.5, capsize=6)
ax2.axvline(0, color="#898781", linewidth=1)
ax2.set_yticks(y_pos)
ax2.set_yticklabels(labels)
ax2.set_xlabel("표준화 회귀계수 (95% 신뢰구간)")
ax2.set_title(f"다중회귀 계수: 단속건수 ~ 총이동량 + 주차밀집도\n(R² = {model.rsquared:.3f}, n = {len(df)}, 신뢰구간이 0을 포함 = 유의하지 않음)")
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)
ax2.grid(axis="x", linestyle="-", linewidth=0.5, color="#e1e0d9", zorder=0)
ax2.set_axisbelow(True)

fig.tight_layout()
fig.savefig("주차밀집도_단속건수_회귀분석.png", facecolor="white", bbox_inches="tight")
print("\n저장 완료: 주차밀집도_단속건수_회귀분석.png")
