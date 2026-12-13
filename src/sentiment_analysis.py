
# Amazon评论情感分析模块

from pathlib import Path
import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer


# 1. 项目路径配置

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "processed" / "cleaned_with_count.csv"

OUTPUT_PATH = BASE_DIR / "data" / "processed" / "sentiment_results.csv"


# 2. 加载评论数据

def load_reviews():

    print("正在读取Amazon评论数据...")

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"找不到数据文件：{DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    if "text" not in df.columns:
        raise ValueError("数据中缺少text字段")

    if "count" not in df.columns:
        raise ValueError("数据中缺少count字段")

    df = df.dropna(subset=["text"]).copy()

    df["text"] = df["text"].astype(str).str.strip()

    df = df[df["text"] != ""]

    print("评论数据读取成功！")
    print("有效评论数量：", len(df))

    return df


# 3. 初始化情感分析器

def load_analyzer():

    print("\n正在初始化VADER情感分析器...")

    analyzer = SentimentIntensityAnalyzer()

    print("VADER情感分析器初始化成功！")

    return analyzer


# 4. 分析单条评论情感

def analyze_sentiment(text, analyzer):

    scores = analyzer.polarity_scores(text)

    compound = scores["compound"]

    if compound >= 0.05:
        sentiment = "正面"

    elif compound <= -0.05:
        sentiment = "负面"

    else:
        sentiment = "中性"

    return sentiment, compound


# 5. 批量分析评论

def process_reviews(df, analyzer):

    print("\n开始进行评论情感分析...")

    sentiments = []
    compound_scores = []

    for index, text in enumerate(df["text"]):

        sentiment, compound = analyze_sentiment(
            text,
            analyzer
        )

        sentiments.append(sentiment)
        compound_scores.append(compound)

        if (index + 1) % 10000 == 0:
            print(f"已完成：{index + 1} 条评论")

    df["sentiment"] = sentiments
    df["compound"] = compound_scores

    print("评论情感分析完成！")

    return df


# 6. 统计情感分析结果

def analyze_distribution(df):

    print("\n========== 情感分析统计 ==========")

    categories = ["正面", "中性", "负面"]

    total_records = len(df)

    total_reviews = pd.to_numeric(
        df["count"], errors="coerce"
    ).fillna(1).clip(lower=1).sum()

    for category in categories:

        selected = df[df["sentiment"] == category]

        record_num = len(selected)

        weighted_num = pd.to_numeric(
            selected["count"], errors="coerce"
        ).fillna(1).clip(lower=1).sum()

        record_ratio = (
            record_num / total_records * 100
            if total_records > 0 else 0
        )

        weighted_ratio = (
            weighted_num / total_reviews * 100
            if total_reviews > 0 else 0
        )

        print(f"\n{category}情感：")
        print(f"评论记录数：{record_num}")
        print(f"记录占比：{record_ratio:.2f}%")
        print(f"评论累计次数：{int(weighted_num)}")
        print(f"累计次数占比：{weighted_ratio:.2f}%")

    print("\n==================================")


# 7. 保存分析结果

def save_results(df):

    df.to_csv(
        OUTPUT_PATH,
        index=False,
        encoding="utf-8-sig"
    )

    print("\n情感分析结果保存成功！")
    print("保存路径：", OUTPUT_PATH)


# 8. 主程序

def main():

    df = load_reviews()

    analyzer = load_analyzer()

    df = process_reviews(df, analyzer)

    analyze_distribution(df)

    save_results(df)


if __name__ == "__main__":
    main()
