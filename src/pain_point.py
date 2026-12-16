#Amazon评论痛点提取模块
from  pathlib import Path
import re 
import pandas as pd 

#1.项目路径配置
BASE_DIR=Path(__file__).resolve().parent.parent
DATA_PATH=BASE_DIR/"data"/"processed"/"sentiment_results.csv"
OUTPUT_PATH=BASE_DIR/"data"/"processed"/"pain_point_results.csv"
SUMMARY_PATH=BASE_DIR/"data"/"processed"/"pain_point_summary.csv"

#2.定义痛点关键词
#根据实际评论补充表达，并减少容易误判得宽泛关键词

PAIN_KEYWORDS = {
    "舒适度": [
        "uncomfortable",
        "confortable",
        "not comfortable",
        "not a comfortable",
        "forefoot discomfort",        
        "not very comfortable",
        "not so comfortable",
        "hurt",
        "hurts",
        "pain",
        "painful",
        "blister",
        "sore feet",
        "arch support",
        "no arch support",
        "no arch",
        "too heavy",
        "heavy to walk",
        "feet hurt"
    ],

    "尺码问题": [
        "sized wrong",
        "to small",
        "too small",
        "too large",
        "too big",
        "too short",
        "too narrow",
        "too wide",
        "runs small",
        "runs large",
        "not true to size",
        "sized horribly",
        "wrong size",
        "size issue",
        "different size",
        "different sizes",
        "fit really large",
        "did not fit",
        "didn't fit",
        "does not fit",
        "doesn't fit",
        "not fit",
        "tight",
        "loose fit",
        "too loose",
        "too tight",
        "narrow",
        "wide",
        "hard to put on"
    ],

    "鞋底问题": [
        "sole",
        "outsole",
        "bottoms are slick",
        "slippery sole",
        "slippery soles",
        "slippery bottom",
        "no traction",
        "poor traction",
        "lack of traction",
        "no grip",
        "poor grip",
        "tread",
        "sole came off",
        "sole fell apart",
        "sole separated",
        "sole peeling",
        "sole cracked"
    ],

    "质量问题": [
        "cheap quality",
        "poor quality",
        "low quality",
        "bad quality",
        "cheaply made",
        "defective",
        "broken",
        "broke",
        "flawed",
        "falling apart",
        "flimsy",
        "poorly made",
        "fell apart",
        "fall apart",
        "came apart",
        "coming off",
        "zipper got stuck",
        "strap broke",
        "buckle broke"
    ],

    "耐用性": [
        "wear out",
        "worn out",
        "wore out",
        "fell apart",
        "fall apart",
        "tear",
        "torn",
        "worn away",
        "hole in the toe",
        "separating",
        "came apart",
        "after a few months",
        "broke easily",
        "broke in a week",
        "lasted for",
        "lasted only",
        "didn't last",
        "did not last",
        "does not last",
        "lasted a day",
        "only lasted",
        "after one use",
        "after first use",
        "after a few wears"
    ],

    "外观问题": [
        "ugly",
        "looks bad",
        "look bad",
        "color is wrong",
        "wrong color",
        "not as pictured",
        "different from picture",
        "not like the picture",
        "doesn't look like",
        "does not look like"
    ],

    "气味问题": [
        "smell",
        "smelled",
        "smelly",
        "odor",
        "odour",
        "stink",
        "stinks",
        "stinky",
        "chemical smell",
        "bad smell",
        "horrible odor",
        "strong odor"
    ]
}

#3.加载情感分析结果

def load_reviews():
    print("正在读取情感分析结果...")
    
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"找不到数据文件:{DATA_PATH}"
        )

    df=pd.read_csv(DATA_PATH)

    required_columns=[
        "text",
        "count",
        "sentiment"
    ]

    for column in required_columns:
        if column not in df.columns:
            raise ValueError(
                f"数据中缺少必要字段:{column}"
            )

    df=df.dropna(subset=["text"]).copy()

    df["text"]=df["text"].astype(str).str.strip()

    df=df[df["text"]!=""]

    print("数据读取成功!")
    print("有效评论数量:",len(df))

    return df

#4.筛选负面评论

def filter_negative_reviews(df):
    print("\n正在筛选负面评论...")

    negative_df=df[
        df["sentiment"]=="负面"
    ].copy()

    print("负面评论数量:",len(negative_df))

    return negative_df

#5.关键词匹配
#使用英文单词边界，避免sole错误匹配insole
def keyword_match(text,keyword):
    pattern=(
        r"(?<![a-z])"
        + re.escape(keyword)
        + r"(?![a-z])"
    )

    return re.search(
        pattern,
        text,
        flags=re.IGNORECASE
    ) is not None 

#6.根据关键词识别评论痛点
def extract_pain_points(text):
    text=str(text).lower()

    matched_categories=[]

    for category,keywords in PAIN_KEYWORDS.items():
        for keyword in keywords:
            if keyword_match(text,keyword):
                matched_categories.append(category)

                #一个类别只记录一次
                break

    return matched_categories

#7. 批量提取痛点
def process_reviews(df):
    print("\n开始提取评论痛点...")

    pain_points=[]

    for index,text in enumerate(df["text"]):
        matched=extract_pain_points(text)

        if matched:
            pain_points.append("、".join(matched))
        else:
            pain_points.append("未识别")

        if(index+1)%5000==0:
            print(f"已完成:{index+1}条评论")

    df["pain_points"]=pain_points

    print("痛点提取完成!")

    return df

#8.统计痛点分布
def analyze_pain_distribution(df):
    print("\n==========评论痛点统计==========")

    total_records=len(df)

    count_series=pd.to_numeric(
        df["count"],errors="coerce"
    ).fillna(1).clip(lower=1)

    total_reviews=count_series.sum()

    print("负面评论记录数:",total_records)
    print("负面评论累计次数:",int(total_reviews))

    print("\n各类痛点统计:")

    results=[]

    for category in PAIN_KEYWORDS:
        selected=df[
            df["pain_points"].apply(
                lambda x:category in x.split("、")
            )
        ]

        record_num=len(selected)

        weighted_num=pd.to_numeric(
            selected["count"],errors="coerce"
        ).fillna(1).clip(lower=1).sum()

        record_ratio=(
            record_num/total_records*100
            if total_records > 0 else 0
        )

        weighted_ratio=(
            weighted_num/total_reviews*100
            if total_reviews > 0 else 0
        )

        results.append({
            "痛点类别": category,
            "评论记录数": record_num,
            "记录占比": round(record_ratio, 2),
            "评论累计次数": int(weighted_num),
            "累计次数占比": round(weighted_ratio, 2)
        })

        print(f"\n{category}：")
        print(f"评论记录数：{record_num}")
        print(f"记录占比：{record_ratio:.2f}%")
        print(f"评论累计次数：{int(weighted_num)}")
        print(f"累计次数占比：{weighted_ratio:.2f}%")

    #统计未识别评论

    unrecognized=df[
        df["pain_points"]=="未识别"
    ]

    unrecognized_num=len(unrecognized)

    unrecognized_ratio=(
        unrecognized_num/total_records*100
        if total_records > 0 else 0
    )

    print("\n未识别痛点的评论数:",unrecognized_num)
    print(f"未识别评论占比:{unrecognized_ratio:.2f}%")

    identified_num=total_records - unrecognized_num

    identified_ratio=(
        identified_num/total_records*100
        if total_records > 0 else 0
    )

    print("已识别痛点的评论数:",identified_num)
    print(f"痛点识别覆盖率:{identified_ratio:.2f}%")

    print("\n==================================")

    return pd.DataFrame(results)

#9.保存结果
def save_results(df,summary):
    df.to_csv(
        OUTPUT_PATH,
        index=False,
        encoding="utf-8-sig"
    )

    summary.to_csv(
        SUMMARY_PATH,
        index=False,
        encoding="utf-8-sig"
    )

    print("\n痛点提取结果保存成功!")
    print("评论明细:",OUTPUT_PATH)
    print("痛点统计:",SUMMARY_PATH)

#10.主程序
def main():
    df=load_reviews()
    negative_df=filter_negative_reviews(df)
    result_df=process_reviews(negative_df)
    summary=analyze_pain_distribution(result_df)
    save_results(result_df,summary)

if __name__ =="__main__":
    main()