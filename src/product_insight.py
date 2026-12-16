#Amazon评论产品洞察力分析模块
from pathlib import Path 
import pandas as pd 

#1.项目路径配置
BASE_DIR=Path(__file__).resolve().parent.parent

DATA_PATH=BASE_DIR/"data"/"processed"/"pain_point_results.csv"
OUTPUT_PATH=BASE_DIR/"data"/"processed"/"product_insight_summary.csv"

#2.读取痛点数据
def load_data():
    print("正在读取痛点提取结果...")

    if not DATA_PATH.exists():
        raise FileNotFoundError(f"找不到数据文件:{DATA_PATH}")

    df=pd.read_csv(DATA_PATH)

    print("数据读取成功!")
    print(f"评论记录数量:{len(df)}")

    return df


# 3. 统计各类痛点
def analyze_pain_points(df):
    print("\n开始统计消费者核心需求...")

    # 保留全部负面评论，作为占比计算的基准
    df = df.copy()

    # 确保评论出现次数为数值
    df["count"] = pd.to_numeric(
        df["count"], errors="coerce"
    ).fillna(1).clip(lower=1)

    # 统计全部负面评论的记录数和累计次数
    total_reviews = len(df)
    total_frequency = df["count"].sum()

    # 去除没有识别出痛点的评论
    identified = df[
        df["pain_points"].notna()
        & (df["pain_points"] != "未识别")
    ].copy()

    # 将一条评论中的多个痛点拆分成独立标签
    identified["pain_points"] = (
        identified["pain_points"].str.split("、")
    )

    identified = identified.explode("pain_points")

    # 去除空标签和未识别标签
    identified["pain_points"] = (
        identified["pain_points"].str.strip()
    )

    identified = identified[
        identified["pain_points"].notna()
        & (identified["pain_points"] != "")
        & (identified["pain_points"] != "未识别")
    ]

    # 按单个痛点类别统计
    summary = (
        identified.groupby("pain_points")
        .agg(
            review_count=("id", "count"),
            total_count=("count", "sum")
        )
        .reset_index()
    )

    # 以全部负面评论作为分母计算占比
    summary["review_ratio"] = (
        summary["review_count"] / total_reviews * 100
    ).round(2)

    summary["frequency_ratio"] = (
        summary["total_count"] / total_frequency * 100
    ).round(2)

    # 按评论记录数从高到低排序
    summary = summary.sort_values(
        by="review_count",
        ascending=False
    )

    print("\n==========消费者核心需求统计==========")

    print(f"负面评论总数: {total_reviews}")
    print(f"负面评论累计次数: {int(total_frequency)}")

    for _, row in summary.iterrows():
        print(f"\n需求类别: {row['pain_points']}")
        print(f"评论记录数: {int(row['review_count'])}")
        print(f"记录占比: {row['review_ratio']}%")
        print(f"累计出现次数: {int(row['total_count'])}")
        print(f"累计次数占比: {row['frequency_ratio']}%")

    return summary

#4.保存统计结果
def save_results(summary):
    summary.to_csv(
        OUTPUT_PATH,
        index=False,
        encoding="utf-8-sig"
    )

    print("\n产品洞察统计结果保存成功!")
    print(f"文件位置:{OUTPUT_PATH}")

#5.主程序
def main():
    df=load_data()

    summary=analyze_pain_points(df)

    save_results(summary)

if __name__ =="__main__":
    main()