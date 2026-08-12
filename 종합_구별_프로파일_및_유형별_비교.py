import pandas as pd
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

# ---------- 1. 출퇴근유형 재계산 (시간대별 유출입 데이터 기반) ----------
hourly = pd.read_csv("서울_전체구_시간대별_유출입.csv", dtype={"time_code": str, "gu_cd": str})

am_mask = hourly["time_code"].isin(["0700", "0720", "0740", "0800", "0820", "0840", "0900", "0920", "0940"])
pm_mask = hourly["time_code"].isin(["1700", "1720", "1740", "1800", "1820", "1840", "1900", "1920", "1940"])
am_net = hourly[am_mask].groupby("gu")["net_rate"].mean().rename("am_net_avg")
pm_net = hourly[pm_mask].groupby("gu")["net_rate"].mean().rename("pm_net_avg")
profile = pd.concat([am_net, pm_net], axis=1).reset_index()


def classify(row):
    if row["am_net_avg"] > 0 and row["pm_net_avg"] < 0:
        return "출근형"
    if row["am_net_avg"] < 0 and row["pm_net_avg"] > 0:
        return "주거형"
    return "혼합형"


profile["type"] = profile.apply(classify, axis=1)

# ---------- 2. 주차공급 부족비율 재계산 ----------
park = pd.read_csv("⭐서울시_자치구별_주차면수_2025년12월단속건수 (1).csv")
park.columns = ["gu", "public_parking_spaces_2025", "enforcement_202512"]
cars_raw = pd.read_excel("자치구별 자동차 밀집도.xlsx", header=[0, 1])
cars_raw.columns = ["gu"] + [f"{y}_{c}" for y, c in cars_raw.columns[1:]]
cars = cars_raw[["gu", "2025_등록자동차대수"]].rename(columns={"2025_등록자동차대수": "registered_cars_2025"})
park = park.merge(cars, on="gu")
park["public_parking_ratio"] = park["public_parking_spaces_2025"] / park["registered_cars_2025"]
park["enforcement_per_10k_cars"] = park["enforcement_202512"] / park["registered_cars_2025"] * 10000

# ---------- 3. 이동량 데이터 결합 ----------
move = pd.read_csv("자치구별_이동량_단속_주차_병합.csv")[["gu", "outbound_cnt", "inbound_cnt", "net_cnt", "total_cnt"]]

master = profile.merge(park, on="gu").merge(move, on="gu")
master.sort_values("total_cnt", ascending=False, inplace=True)
master.to_csv("구별_종합_프로파일.csv", encoding="utf-8-sig", index=False)
print(f"저장 완료: 구별_종합_프로파일.csv ({len(master)}행)")
print(master[["gu", "type", "total_cnt", "public_parking_ratio", "enforcement_202512", "enforcement_per_10k_cars"]].to_string(index=False))

# ---------- 4. 새 분석: 출퇴근유형별 단속강도 비교 ----------
groups = {t: g["enforcement_per_10k_cars"].values for t, g in master.groupby("type")}
print("\n유형별 단속강도(차량 1만대당 단속건수) 평균:")
for t, vals in groups.items():
    print(f"  {t} (n={len(vals)}): 평균 {vals.mean():.2f}, 표준편차 {vals.std():.2f}")

if len(groups) >= 2 and all(len(v) >= 2 for v in groups.values()):
    h_stat, p_val = stats.kruskal(*groups.values())
    print(f"\nKruskal-Wallis 검정: H={h_stat:.3f}, p={p_val:.4f}")
else:
    h_stat, p_val = np.nan, np.nan
    print("\n일부 그룹 표본이 너무 작아 검정 생략")

# ---------- 시각화: 유형별 단속강도 분포 (strip + 평균선) ----------
fig, ax = plt.subplots(figsize=(9, 7.5), dpi=150)
type_order = ["출근형", "주거형", "혼합형"]
type_colors = {"출근형": "#eb6834", "주거형": "#2a78d6", "혼합형": "#898781"}

for i, t in enumerate(type_order):
    sub = master[master["type"] == t]
    if sub.empty:
        continue
    jitter = np.random.default_rng(0).uniform(-0.12, 0.12, size=len(sub))
    ax.scatter(np.full(len(sub), i) + jitter, sub["enforcement_per_10k_cars"],
               s=80, color=type_colors[t], zorder=3, edgecolor="white", linewidth=0.5)
    mean_v = sub["enforcement_per_10k_cars"].mean()
    ax.plot([i - 0.25, i + 0.25], [mean_v, mean_v], color="#0b0b0b", linewidth=2, zorder=4)
    for (idx, row), jx in zip(sub.iterrows(), jitter):
        ax.annotate(row["gu"], (i + jx, row["enforcement_per_10k_cars"]), fontsize=7.5,
                    xytext=(5, 0), textcoords="offset points", color="#52514e")

ax.set_xticks(range(len(type_order)))
ax.set_xticklabels([f"{t}\n(n={len(master[master['type']==t])})" for t in type_order])
ax.set_ylabel("차량 1만대당 단속건수 (단속강도)")
title_p = f"p = {p_val:.3f}" if not np.isnan(p_val) else "검정 생략(표본 부족)"
ax.set_title(f"출퇴근유형별 단속강도 비교 (Kruskal-Wallis {title_p})")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.grid(axis="y", linestyle="-", linewidth=0.5, color="#e1e0d9", zorder=0)
ax.set_axisbelow(True)

fig.text(0.5, -0.03, "검은 가로선 = 그룹 평균. 혼합형은 표본이 2개뿐이라 통계적으로 신뢰하기 어려움(참고용).",
          ha="center", fontsize=9.5, color="#52514e")

fig.tight_layout()
fig.savefig("출퇴근유형별_단속강도_비교.png", facecolor="white", bbox_inches="tight")
print("\n저장 완료: 출퇴근유형별_단속강도_비교.png")
