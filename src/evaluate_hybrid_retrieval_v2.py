#实验三修正版：混合检索质量评估：批量生成待人工批注的Top10结果

from pathlib import Path
import csv
import io
from contextlib import redirect_stdout

from retrieval import load_resources
from hybrid_retrieval_v2 import hybrid_search,TOP_K,FINAL_TOP_K

#1.项目路径
BASE_DIR=Path(__file__).resolve().parent.parent

OUTPUT_PATH=(
    BASE_DIR
    /"data"
    /"processed"
    /"hybrid_retrieval_evaluation_v2.csv"
)

#2.测试问题：与原始纯语义检索评估保持一致
TEST_CASES=[
    {
        "query":"消费者对鞋子的舒适度有那些不满",
        "mode":"negative"
    },
    {
        "query":"消费者对鞋码有哪些不满",
        "mode":"negative"
    },
    {
        "query":"消费者对鞋底质量有哪些不满",
        "mode":"negative"
    },
    {
        "query":"消费者认为鞋子有哪些优点",
        "mode":"positive"
    },
    {
        "query":"消费者对鞋子的耐用性有哪些评价",
        "mode":"all"
    },
    {
        "query":"消费者对鞋子的外观有哪些评价",
        "mode":"all"
    }
]

#3.星级转移
def convert_rating(label):
    if label is None:
        return "未知"

    return int(label) + 1

#4.主程序
def main():
    print("="*60)
    print("Amazon评论混合检索评估")
    print("="*60)

    #防止误覆盖已有评估数据
    if OUTPUT_PATH.exists():
        print("\n评估文件已经存在:")
        print(OUTPUT_PATH)
        print("为防止覆盖之前的人工标注，本次停止运行。")
        print("如需要重新生成，请先备份并移走旧文件。")
        return

    print("\n正在加载检索资源...")

    model,collection=load_resources()

    print("正在加载成功!")
    print(f"ChromaDB文档数量:{collection.count()}")
    print(f"语义候选数量TOP_K:{TOP_K}")
    print(f"最终返回数量FINAL_TOP_K:{FINAL_TOP_K}")

    rows=[]

    #5.依次执行六个测试问题
    for index,case in enumerate(TEST_CASES,start=1):
        query=case["query"]
        mode=case["mode"]

        print("\n"+"="*60)
        print(f"测试进度：{index}/{len(TEST_CASES)}")
        print(f"问题：{query}")
        print(f"评分范围：{mode}")

        #hybrid_search内部有调试打印，这里暂时收起
        #避免一次批量运行输出过多内容
        with redirect_stdout(io.StringIO()):
            results=hybrid_search(
                model=model,
                collection=collection,
                query=query,
                mode=mode
            )

        print(f"本题实际返回:{len(results)}条评论")

        if len(results) != FINAL_TOP_K:
            print(
                f"注意：本题返回数量不是{FINAL_TOP_K}条，"
                "请检查检索结果。"
            )

        #6.保存最终结果
        for rank,item in enumerate(results,start=1):
            metadata=item["metadata"]

            review_id=metadata.get("id","")
            label=metadata.get("labels")
            count=metadata.get("count",1)

            rating=convert_rating(label)

            rows.append({
                "query":query,
                "mode":mode,
                "rank":rank,
                "id":review_id,
                "rating":rating,
                "count":count,
                "distance":item["distance"],
                "keyword_score":item["keyword_score"],
                "matched_keywords":"|".join(
                    item["matched_keywords"]
                ),
                "semantic_score":item["semantic_score"],
                "final_score":item["final_score"],
                "text":item["text"],
                "relevant":""
            })

            print(
                f"排名{rank:2d}|"
                f"ID{review_id}"
                f"{rating}星|"
                f"关键词得分{item['keyword_score']}"
            )

    #7.保存CSV
    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    fieldnames=[
        "query",
        "mode",
        "rank",
        "id",
        "rating",
        "count",
        "distance",
        "keyword_score",
        "matched_keywords",
        "semantic_score",
        "final_score",
        "text",
        "relevant"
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
        writer.writerows(rows)

    #8.输出统计
    print("\n"+"="*60)
    print("输出检索结果生成完成!")
    print("="*60)

    print(f"测试问题数量：{len(TEST_CASES)}")
    print(f"最终评论总数：{len(rows)}")
    print(f"保存位置：{OUTPUT_PATH}")
    print("\n各问题返回数量：")

    for case in TEST_CASES:
        count=sum(
            1 for row in rows
            if row["query"] == case["query"]
        )

        print(f"{case['query']}:{count}条")

    print("\n下一步：打开CSV，对relevant列进行人工标注。")

if __name__ =="__main__":
    main()