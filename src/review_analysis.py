# Amazon评论基础统计分析模块
from pathlib import Path
import pandas as pd 

#1.项目路径配置
BASE_DIR=Path(__file__).resolve().parent.parent
DATA_PATH=BASE_DIR/"data"/"processed"/"cleaned_with_count.csv"

#2.读取评论数据
def load_reviews():
    print("正在读取Amazon评论数据...")

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"找不到数据文件:{DATA_PATH}"
        )

    df=pd.read_csv(DATA_PATH)

    #检查必要字段
    required_columns=["text","labels","count"]

    for column in required_columns:
        if column not in df.columns:
            raise ValueError(
                f"数据中缺少必要字段:{column}"
            )

    print("评论数据读取成功！")
    print("数据行数:",len(df))

    return df

#3.数据预处理
def prepare_data(df):
    df=df.copy()

    #将评分和出现次数转换为数字
    df["labels"]=pd.to_numeric(
        df["labels"],
        errors="coerce"
    )

    df["count"]=pd.to_numeric(
        df["count"],
        errors="coerce"
    )

    #去除无效评分
    df=df.dropna(subset=["labels"])

    #只保留合法评分编码0~4
    df=df[df["labels"].isin([0,1,2,3,4])]

    #缺失或无效的出现次数按1次处理
    df["count"]=df["count"].fillna(1)
    df.loc[df["count"]<1,"count"]=1

    #转换成实际星级
    df["rating"]=df["labels"].astype(int)+1

    return df

#4.评论总量统计
def analyze_total(df):
    record_count=len(df)
    total_count=int(df["count"].sum())
    print("\n==========评论总量统计==========")
    print(f"评论记录数:{record_count}")
    print(f"评论累计次数:{total_count}")
    print("==================================")

#5.1~5星评分分布
def analyze_rating_distribution(df):
    print("\n==========评分分布统计==========")

    #按评论记录数统计
    record_distribution=(
        df["rating"]
        .value_counts()
        .reindex([1,2,3,4,5],fill_value=0)
    )

    #按评论出现次数统计
    weighted_distribution=(
        df.groupby("rating")["count"]
        .sum()
        .reindex([1,2,3,4,5],fill_value=0)
    )

    total_records=len(df)
    total_reviews=int(df["count"].sum())

    for rating in range(1,6):
        record_num=int(record_distribution[rating])
        weighted_num=int(weighted_distribution[rating])

        record_ratio=(
            record_num/total_records*100
            if total_records > 0 else 0
        )

        weighted_ratio=(
            weighted_num/total_reviews*100
            if total_reviews > 0 else 0
        )

        print(f"\n{rating}星评论:")
        print(f"记录数:{record_num}")
        print(f"记录占比:{record_ratio:.2f}%")
        print(f"累计次数:{weighted_num}")
        print(f"累计次数占比:{weighted_ratio:.2f}%")

    print("\n==================================")

#6.好评、中评、差评统计
def analyze_review_types(df):
    print("\n==========评论类型统计==========")

    #根据实际星级划分
    categories={
        "好评(4~5星)":[4,5],
        "中评(3星)":[3],
        "差评(1~2星)":[1,2]
    }

    total_records=len(df)
    total_reviews=int(df["count"].sum())

    for name,ratings in categories.items():
        selected=df[df["rating"].isin(ratings)]

        record_num=len(selected)
        weighted_num=int(selected["count"].sum())

        record_ratio=(
            record_num/total_records*100
            if total_records > 0 else 0
        )

        weighted_ratio=(
            weighted_num/total_reviews*100
            if total_reviews > 0 else 0
        )

        print(f"\n{name}")
        print(f"评论记录数:{record_num}")
        print(f"记录占比：{record_ratio:.2f}%")
        print(f"评论累计次数:{weighted_num}")
        print(f"累计次数占比:{weighted_ratio:.2f}%")

#7.主程序
def main():
    df=load_reviews()
    df=prepare_data(df)
    analyze_total(df)
    analyze_rating_distribution(df)
    analyze_review_types(df)

if __name__ =="__main__":
    main()