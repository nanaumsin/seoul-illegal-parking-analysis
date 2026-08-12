import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

park = pd.read_csv("⭐서울시_자치구별_주차면수_2025년12월단속건수 (1).csv")
park.columns = ["gu", "public_parking_spaces_2025", "enforcement_202512"]

cars_raw = pd.read_excel("자치구별 자동차 밀집도.xlsx", header=[0, 1])
cars_raw.columns = ["gu"] + [f"{y}_{c}" for y, c in cars_raw.columns[1:]]
cars = cars_raw[["gu", "2025_등록자동차대수"]].rename(columns={"2025_등록자동차대수": "registered_cars_2025"})

df = park.merge(cars, on="gu")
df["ratio"] = df["public_parking_spaces_2025"] / df["registered_cars_2025"]
df["shortage_pct"] = (1 - df["ratio"]) * 100
df.sort_values("ratio", ascending=False, inplace=True)
df.to_csv("주차공급_부족_비율.csv", encoding="utf-8-sig", index=False)

fig, ax = plt.subplots(figsize=(10, 10), dpi=150)
y = range(len(df))
colors = ["#e34948" if r < 0.1 else "#eda100" for r in df["ratio"]]
ax.barh(list(y), df["ratio"], color=colors, height=0.65, zorder=3)
ax.axvline(1.0, color="#0b0b0b", linewidth=1.4, linestyle="-", zorder=4)
ax.text(1.0, len(df) - 0.3, " 비율 = 1 (공급=수요, 부족 없음)", fontsize=9.5, va="bottom", ha="left", color="#0b0b0b")

ax.set_yticks(list(y))
ax.set_yticklabels(df["gu"])
ax.invert_yaxis()
ax.set_xlim(0, 1.15)
ax.set_xlabel("공공주차면수(노상+노외) / 등록차량수 비율")
ax.set_title("서울 자치구별 공공 주차면 공급률 (2025)\n25개 구 전체가 1.0 미만 — 등록차량 대비 공공주차공간이 구조적으로 부족")

for i, (_, row) in enumerate(df.iterrows()):
    ax.annotate(f"{row['ratio']:.2f}  ({row['shortage_pct']:.0f}% 부족)",
                (row["ratio"], i), fontsize=8.5, va="center", ha="left", xytext=(5, 0),
                textcoords="offset points", color="#52514e")

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.grid(axis="x", linestyle="-", linewidth=0.5, color="#e1e0d9", zorder=0)
ax.set_axisbelow(True)

fig.text(0.5, -0.02,
          "주: 비율 = 노상+노외 공공주차면수 / 등록자동차대수(2025). 모든 구가 1.0을 크게 밑돌아(최대 0.19, 최소 0.03),\n"
          "등록차량 수만큼의 공공 주차공간은 어느 구에도 없다는 것을 보여줌 (사설/부설주차장 제외 기준).",
          ha="center", fontsize=9.5, color="#52514e")

fig.tight_layout()
fig.savefig("주차공급_부족_증명.png", facecolor="white", bbox_inches="tight")

print(df[["gu", "ratio", "shortage_pct"]].to_string(index=False))
print(f"\n1.0 이상인 구: {(df['ratio']>=1).sum()}개 / {len(df)}개")
print("저장 완료: 주차공급_부족_비율.csv, 주차공급_부족_증명.png")
