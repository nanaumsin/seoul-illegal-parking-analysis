import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

df = pd.read_csv("서울_전체구_시간대별_유출입.csv", dtype={"time_code": str, "gu_cd": str})


def to_minutes(code):
    return int(code) * 60 if len(code) <= 2 else int(code[:2]) * 60 + int(code[2:])


df["sort_key"] = df["time_code"].map(to_minutes)
df.sort_values(["gu_cd", "sort_key"], inplace=True)

out_dir = "구별_시간대_그래프"
os.makedirs(out_dir, exist_ok=True)

# 이동량(총량) 큰 순으로 정렬
vol = (df.groupby("gu")["outbound_cnt"].sum() + df.groupby("gu")["inbound_cnt"].sum()).sort_values(ascending=False)
gu_order = vol.index.tolist()

for rank, gu in enumerate(gu_order, start=1):
    g = df[df["gu"] == gu].reset_index(drop=True)
    x = np.arange(len(g))
    labels = g["time_label"].tolist()

    fig, axes = plt.subplots(2, 1, figsize=(13, 9.5), dpi=150, sharex=True,
                              gridspec_kw={"height_ratios": [2, 1]})

    ax = axes[0]
    ax.plot(x, g["outbound_rate"], color="#2a78d6", linewidth=2, marker="o", markersize=3, label="유출(출발) - 시간당 환산")
    ax.plot(x, g["inbound_rate"], color="#eb6834", linewidth=2, marker="o", markersize=3, label="유입(도착) - 시간당 환산")

    am_peak = [i for i, c in enumerate(g["time_code"]) if c.startswith(("07", "08", "09")) and len(c) == 4]
    pm_peak = [i for i, c in enumerate(g["time_code"]) if c.startswith(("17", "18", "19")) and len(c) == 4]
    if am_peak:
        ax.axvspan(min(am_peak) - 0.5, max(am_peak) + 0.5, color="#eda100", alpha=0.12, label="출근 피크(07~10시)")
    if pm_peak:
        ax.axvspan(min(pm_peak) - 0.5, max(pm_peak) + 0.5, color="#4a3aa7", alpha=0.10, label="퇴근 피크(17~20시)")

    ax.set_ylabel("자차 이동 (시간당 환산 건수)")
    ax.set_title(f"{gu} 시간대별 자차 유출입 (2025년 12월, 30일 합산 후 시간당 평균) — 이동량 순위 {rank}/25")
    ax.legend(loc="upper left", fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(linestyle="-", linewidth=0.5, color="#e1e0d9", zorder=0)
    ax.set_axisbelow(True)

    ax2 = axes[1]
    colors = ["#eb6834" if v >= 0 else "#2a78d6" for v in g["net_rate"]]
    ax2.bar(x, g["net_rate"], color=colors, width=0.8)
    ax2.axhline(0, color="#898781", linewidth=1)
    ax2.set_ylabel("순유입\n(유입-유출)")
    ax2.set_xlabel("시간대")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(axis="y", linestyle="-", linewidth=0.5, color="#e1e0d9", zorder=0)
    ax2.set_axisbelow(True)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=90, fontsize=7.5)

    fig.tight_layout()
    fname = f"{rank:02d}_{gu}_시간대별_유출입.png"
    fig.savefig(os.path.join(out_dir, fname), facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"[{rank}/25] {gu} -> {fname}")

print(f"\n저장 완료: {out_dir}/ 폴더에 25개 이미지")
