import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

flow = pd.read_csv("서울_자치구별_유출입.csv")
park = pd.read_csv("⭐서울시_자치구별_2025년12월_불법주정차단속건수.csv")

park.rename(columns={"자치구": "gu"}, inplace=True)
merged = flow.merge(park, on="gu", how="inner")
assert len(merged) == 25, f"25개 자치구가 모두 매칭되어야 하는데 {len(merged)}개만 매칭됨"

# 단속강도 지수: 이동 100만 건당 단속건수 (자차 이동량 대비 단속이 얼마나 촘촘한지)
merged["enforcement_per_million"] = merged["단속건수"] / merged["total_cnt"] * 1_000_000

merged.sort_values("total_cnt", ascending=False, inplace=True)
merged.to_csv("자치구별_이동량_단속건수_병합.csv", encoding="utf-8-sig", index=False)

# 상관계수 (절대량 기준)
corr_total = np.corrcoef(merged["total_cnt"], merged["단속건수"])[0, 1]
corr_out = np.corrcoef(merged["outbound_cnt"], merged["단속건수"])[0, 1]
corr_in = np.corrcoef(merged["inbound_cnt"], merged["단속건수"])[0, 1]
corr_net = np.corrcoef(merged["net_cnt"], merged["단속건수"])[0, 1]

print(f"상관계수 (총 이동량 vs 단속건수):   r = {corr_total:.3f}")
print(f"상관계수 (유출량 vs 단속건수):      r = {corr_out:.3f}")
print(f"상관계수 (유입량 vs 단속건수):      r = {corr_in:.3f}")
print(f"상관계수 (순유입 vs 단속건수):      r = {corr_net:.3f}")

print("\n=== 단속강도 지수 상위 5 (이동량 대비 단속이 촘촘한 구) ===")
print(merged.sort_values("enforcement_per_million", ascending=False)[["gu", "단속건수", "total_cnt", "enforcement_per_million"]].head(5).to_string(index=False))
print("\n=== 단속강도 지수 하위 5 (이동량 대비 단속이 느슨한 구) ===")
print(merged.sort_values("enforcement_per_million", ascending=True)[["gu", "단속건수", "total_cnt", "enforcement_per_million"]].head(5).to_string(index=False))

# ---------------- 시각화 ----------------
fig, axes = plt.subplots(1, 2, figsize=(17, 9), dpi=150)

# (1) 산점도: 총 이동량 vs 단속건수 + 회귀선
ax = axes[0]
x = merged["total_cnt"].values
yv = merged["단속건수"].values
ax.scatter(x, yv, s=60, color="#2a78d6", zorder=3)
for _, r in merged.iterrows():
    ax.annotate(r["gu"], (r["total_cnt"], r["단속건수"]), fontsize=8.5,
                xytext=(5, 4), textcoords="offset points", color="#52514e")
b, a = np.polyfit(x, yv, 1)
xs = np.linspace(x.min(), x.max(), 100)
ax.plot(xs, b * xs + a, color="#e34948", linewidth=1.8, linestyle="--", zorder=2,
        label=f"추세선 (r = {corr_total:.2f})")
ax.set_xlabel("자차 이동 총량 (유출+유입, 건)")
ax.set_ylabel("불법주정차 단속건수 (건)")
ax.set_title("자치구별 자차 이동량 vs 불법주정차 단속건수")
ax.xaxis.set_major_formatter(lambda v, pos: f"{v/1e6:.0f}M")
ax.legend(loc="upper left")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.grid(linestyle="-", linewidth=0.5, color="#e1e0d9", zorder=0)
ax.set_axisbelow(True)

# (2) 단속강도 지수 (이동 100만 건당 단속건수) 정렬 막대
ax2 = axes[1]
idx_df = merged.sort_values("enforcement_per_million", ascending=True)
colors = ["#e34948" if v >= idx_df["enforcement_per_million"].median() else "#2a78d6" for v in idx_df["enforcement_per_million"]]
ax2.barh(idx_df["gu"], idx_df["enforcement_per_million"], color=colors)
ax2.set_xlabel("이동 100만 건당 단속건수")
ax2.set_title("자치구별 단속강도 지수\n(자차 이동량 대비 단속 밀도, 값이 클수록 이동량 대비 단속이 촘촘함)")
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)
ax2.grid(axis="x", linestyle="-", linewidth=0.5, color="#e1e0d9", zorder=0)
ax2.set_axisbelow(True)

fig.suptitle("서울 자치구 자차 이동량과 불법주정차 단속건수의 관계 (2025년 12월)", fontsize=14, y=1.02)
fig.tight_layout()
fig.savefig("이동량_단속건수_상관분석.png", facecolor="white", bbox_inches="tight")
print("\n저장 완료: 자치구별_이동량_단속건수_병합.csv, 이동량_단속건수_상관분석.png")
