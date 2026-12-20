#RAG检索质量评估：生成待人工标注的检索结果
from pathlib import Path 
import csv

from retrieval import load_resources,search_reviews

#1.项目路径
BASE_DIR=Path(__file__).resolve().parent.parent
OUTPUT_PATH=BASE_DIR/"data"/"processed"/"retrieval_evaluation.csv"

#2.测试问题
TEST_CASES=[
    {
        "query":"消费者对鞋子的舒适度有哪些不满?",
        "mode":"negative"
    },
    {
        "query":"消费者对鞋码有哪些不满?",
        "mode":"negative"
    },
    {
        "query":"消费者对鞋底质量有哪些不满?",
        "mode":"negative"
    },
    {
        "query":"消费者认为鞋子有哪些优点?",
        "mode":"positive"
    },
    {
        "query":"消费者对鞋子的耐用性有哪些评价?",
        "mode":"all"
    },
    {
        "query":"消费者对鞋子的外观有哪些评价?",
        "mode":"all"
    }
]

#3.星级转移
def convert_rating(label):
    if label is None:
        return "未知"
    return int(label)+1

#4.执行评估
def main():
    print("正在加载检索资源...")
    model,collection=load_resources()

    print("资源加载成功!")
    print(f"当前数据库文档数量:{collection.count()}")

    rows=[]

    for case in TEST_CASES:
        query=case["query"]
        mode=case["mode"]

        print("\n"+"="*55)
        print(f"测试问题:{query}")
        print(f"评分范围:{mode}")

        results=search_reviews(
            model=model,
            collection=collection,
            query=query,
            mode=mode,
            top_k=10
        )

        documents=results.get("documents",[[]])[0]
        metadatas=results.get("metadatas",[[]])[0]
        distances=results.get("distances",[[]])[0]

        for rank,(document,metadata,distance)in enumerate(
            zip(documents,metadatas,distances),
            start=1
        ):
            review_id=metadata.get("id","")
            label=metadata.get("labels")
            count=metadata.get("count",1)
            rating=convert_rating(label)

            print(
                f"\n排名:{rank}|ID:{review_id}"
                f"|星级:{rating}星|距离:{distance:.4f}"
            )

            print(f"评论:{document[:200]}")

            rows.append({
                "query": query,
                "mode": mode,
                "rank": rank,
                "id": review_id,
                "rating": rating,
                "distance": distance,
                "count": count,
                "text": document,
                "relevant": ""
            })

    #5.保存结果，留空relevant列供人工标注
    OUTPUT_PATH.parent.mkdir(parents=True,exist_ok=True)

    fieldnames=[
        "query","mode","rank","id",
        "rating","distance","count",
        "text","relevant"
    ]

    with open(
        OUTPUT_PATH,
        "w",
        newline="",
        encoding="utf-8-sig"
    )as file:
       writer=csv.DictWriter(file,fieldnames=fieldnames)
       writer.writeheader()
       writer.writerows(rows)

    print("\n"+"="*50)
    print("检索评估数据生成完成!")
    print(f"共生成候选评论:{len(rows)}条")
    print(f"文件保存位置:{OUTPUT_PATH}")

if __name__ =="__main__":
    main()