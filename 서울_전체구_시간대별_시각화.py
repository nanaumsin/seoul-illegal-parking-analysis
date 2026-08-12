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

am_mask = df["time_code"].isin(["0700", "0720", "0740", "0800", "0820", "0840", "0900", "0920", "0940"])
pm_mask = df["time_code"].isin(["1700", "1720", "1740", "1800", "1820", "1840", "1900", "1920", "1940"])

am_net = df[am_mask].groupby("gu")["net_rate"].mean().rename("am_net_avg")
pm_net = df[pm_mask].groupby("gu")["net_rate"].mean().rename("pm_net_avg")
total_vol = df.groupby("gu").apply(lambda g: (g["outbound_cnt"] + g["inbound_cnt"]).sum(), include_groups=False).rename("total_vol")

profile = pd.concat([am_net, pm_net, total_vol], axis=1).reset_index()


def classify(row):
    if row["am_net_avg"] > 0 and row["pm_net_avg"] < 0:
        return "출근형(업무·상업 중심)"
    if row["am_net_avg"] < 0 and row["pm_net_avg"] > 0:
        return "주거형(베드타운)"
    return "혼합형"


profile["type"] = profile.apply(classify, axis=1)
profile.sort_values("total_vol", ascending=False, inplace=True)
profile.to_csv("서울_전체구_출퇴근유형.csv", encoding="utf-8-sig", index=False)

print(profile.to_string(index=False))
print("\n유형별 개수:")
print(profile["type"].value_counts())

# ---------------- 시각화: 5x5 small multiples (net_rate 곡선) ----------------
gu_order = profile["gu"].tolist()  # 이동량 큰 순
type_color = {"출근형(업무·상업 중심)": "#eb6834", "주거형(베드타운)": "#2a78d6", "혼합형": "#898781"}

fig, axes = plt.subplots(5, 5, figsize=(22, 18), dpi=150, sharex=True)
x_labels_full = df[df["gu"] == gu_order[0]]["time_label"].tolist()
x = np.arange(len(x_labels_full))
tick_idx = [i for i, lab in enumerate(x_labels_full) if lab.endswith(":00") and int(lab[:2]) % 3 == 0]

for ax, gu in zip(axes.flat, gu_order):
    g = df[df["gu"] == gu].reset_index(drop=True)
    row = profile[profile["gu"] == gu].iloc[0]
    color = type_color[row["type"]]
    ax.plot(x, g["net_rate"], color=color, linewidth=1.8)
    ax.fill_between(x, g["net_rate"], 0, color=color, alpha=0.15)
    ax.axhline(0, color="#c3c2b7", linewidth=0.8)
    ax.set_title(gu, fontsize=11)
    ax.set_xticks(tick_idx)
    ax.set_xticklabels([x_labels_full[i][:2] for i in tick_idx], fontsize=7)
    ax.tick_params(axis="y", labelsize=7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

for ax in axes.flat[len(gu_order):]:
    ax.axis("off")

legend_handles = [plt.Line2D([0], [0], color=c, lw=3, label=t) for t, c in type_color.items()]
fig.legend(handles=legend_handles, loc="upper center", ncol=3, fontsize=12, bbox_to_anchor=(0.5, 1.02))
fig.suptitle("서울 25개 자치구 시간대별 순유입(유입-유출) 패턴 (2025년 12월, 자차)", fontsize=16, y=1.05)
fig.text(0.5, -0.01, "패널 내 주황=순유입(유입>유출) / 파랑=순유출(유출>유입) 구간, 자치구는 총 이동량 순 정렬", ha="center", fontsize=10, color="#52514e")

fig.tight_layout()
fig.savefig("서울_전체구_시간대별_유출입.png", facecolor="white", bbox_inches="tight")
print("\n저장 완료: 서울_전체구_시간대별_유출입.png, 서울_전체구_출퇴근유형.csv")
