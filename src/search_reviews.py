from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

#1.项目路径

BASE_DIR=Path(__file__).resolve().parent.parent
DB_PATH=BASE_DIR/"chroma_db"

COLLECTION_NAME="amazon_reviews"

#2.加载Embedding模型

print("正在加载Embedding模型...")

model=SentenceTransformer(
    "paraphrase-multilingual-MiniLM-L12-v2",
    device="cpu"
)

print("Embedding模型加载成功!")

#3.连接ChromaDB

print("\n正在连接ChromaDB")

client=chromadb.PersistentClient(
    path=str(DB_PATH)
)

collection=client.get_collection(
    name=COLLECTION_NAME
)

total_count=collection.count()

print("数据库连接成功!")
print("当前文档数量:",total_count)

if total_count==0:
    print("数据库中没有文档,请先完成向量入库。")
    raise SystemExit

#4.用户输入查询问题

query=input(
    "\n请输入你想查询的问题:"
).strip()

if not query:
    print("查询内容不能为空!")
    raise SystemExit

#5.将问题转换为向量

print("\n正在生成查询向量...")

query_embedding=model.encode(
    query,
    normalize_embeddings=True
)

print("查询向量生成成功!")
print("向量维度:",len(query_embedding))

#6.执行向量检索

print("\n正在检索相关评论...")

results=collection.query(
    query_embeddings=[
        query_embedding.tolist()
    ],
    n_results=min(10,total_count),
    include=[
        "documents",
        "metadatas",
        "distances"
    ]
)

#7.展示检索成果

documents=results["documents"][0]
metadatas=results["metadatas"][0]
distances=results["distances"][0]
ids=results["ids"][0]

print("\n"+"="*60)
print("语义检索结果")
print("="*60)

for i,(doc,metadata,distance,doc_id)in enumerate(
    zip(documents,metadatas,distances,ids),
    start=1
):
    print(f"\n【第{i}条评论】")
    print("文档ID:",doc_id)
    print("距离分数:",round(distance,4))
    print("评论内容:",doc)

    if metadata:
        print("其他信息:",metadata)

print("\n"+"="*60)
print(f"检索完成!共找到{len(documents)}条相关评论。")
print("="*60)