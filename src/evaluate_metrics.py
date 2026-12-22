#RAG检索质量评估：计算Precision@K 和 MRR
from pathlib import Path
import csv
from collections import defaultdict

#1.项目路径
BASE_DIR=Path(__file__).resolve().parent.parent

INPUT_PATH=BASE_DIR/"data"/"processed"/"retrieval_evaluation.csv"
OUTPUT_PATH=BASE_DIR/"data"/"processed"/"retrieval_metrics_summary.csv"

#2.计算单个问题的指标
def calculate_metrics(rows):
    rows=sorted(rows,key=lambda x: int(x["rank"]))
    relevant=[int(row["relevant"])for row in rows]

    #Precision@5
    p_at_5=sum(relevant[:5])/5

    #Precision@10
    p_at_10=sum(relevant[:10])/10

    #MRR:第一个相关结果排名的倒数
    reciprocal_rank=0

    for rank,value in enumerate(relevant,start=1):
        if value == 1:
            reciprocal_rank=1/rank
            break

    return{
        "候选评论数":len(rows),
        "相关评论数":sum(relevant),
        "Precision@5":p_at_5,
        "Precision@10":p_at_10,
        "MRR":reciprocal_rank
    }

#3.主程序
def main():
    print("正在读取人工标注数据...")
    
    if not INPUT_PATH.exists():
        print(f"找不到文件:{INPUT_PATH}")
        return

    grouped_rows=defaultdict(list)

    with open(
        INPUT_PATH,
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:
        reader = csv.DictReader(file)

        for row in reader:
            value=row["relevant"].strip()

            if value not in ("0","1"):
                raise ValueError(
                    f"评论ID{row['id']}的标注不是0或1"
                )

            grouped_rows[row["query"]].append(row)

    #4.逐个问题计算
    summary=[]

    for query,rows in grouped_rows.items():
        metrics=calculate_metrics(rows)

        result={
            "测试问题":query,
            **metrics
        }

        summary.append(result)

        print("\n" + "=" * 55)
        print(f"测试问题：{query}")
        print(f"候选评论数：{metrics['候选评论数']}")
        print(f"相关评论数：{metrics['相关评论数']}")
        print(f"Precision@5：{metrics['Precision@5']:.2%}")
        print(f"Precision@10：{metrics['Precision@10']:.2%}")
        print(f"MRR：{metrics['MRR']:.4f}")

    #5.计算所有问题的平均指标
    average_p5=sum(
        item["Precision@5"] for item in summary
    )/len(summary)

    average_p10=sum(
        item["Precision@10"] for item in summary
    )/len(summary)

    average_mrr=sum(
        item["MRR"] for item in summary
    )/len(summary)

    print("\n" + "=" * 55)
    print("========== 检索质量总体评估 ==========")
    print(f"测试问题数量：{len(summary)}")
    print(f"平均 Precision@5：{average_p5:.2%}")
    print(f"平均 Precision@10：{average_p10:.2%}")
    print(f"平均 MRR：{average_mrr:.4f}")

    #6.保存评估报告
    summary.append({
        "测试问题": "六个问题平均",
        "候选评论数": "",
        "相关评论数": "",
        "Precision@5": average_p5,
        "Precision@10": average_p10,
        "MRR": average_mrr
    })

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    fieldnames=[
        "测试问题",
        "候选评论数",
        "相关评论数",
        "Precision@5",
        "Precision@10",
        "MRR"
    ]

    with open(
        OUTPUT_PATH,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:
        writer=csv.DictWriter(
            file,
            fieldnames=fieldnames
        )
        writer.writeheader()
        writer.writerows(summary)

    print("\n评估报告保存成功！")
    print(f"保存位置：{OUTPUT_PATH}")


if __name__ == "__main__":
    main()