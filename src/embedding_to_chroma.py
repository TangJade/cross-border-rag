import json
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

# 1.设置项目路径

BASE_DIR=Path(__file__).resolve().parent.parent

#RAG文档文件
INPUT_PATH=(BASE_DIR/"data"/"processed"/"rag_documents.jsonl")

#ChromaDB 数据库储存位置
DB_PATH=BASE_DIR/"chroma_db"

#2.设置模型和批次参数

MODEL_NAME="paraphrase-multilingual-MiniLM-L12-v2"

#每次从文件读取256条
CHUNK_SIZE=256

#模型每次计算16条
BATCH_SIZE=16

#3.检查输入文件

if not INPUT_PATH.exists():
    raise FileNotFoundError(f"找不到RAG文档文件:{INPUT_PATH}")
print("找到RAG文档文件!")

#4.加载Embedding模型

print("正在加载Embedding模型,请稍等...")

model=SentenceTransformer(MODEL_NAME,device="cpu")

print("Embedding模型加载成功!")

print("向量维度:",model.get_sentence_embedding_dimension())

#5.初始化ChromaDB

client=chromadb.PersistentClient(path=str(DB_PATH))

collection=client.get_or_create_collection(name="amazon_reviews",metadata={"hnsw:space":"cosine"})

print("ChromaDB 初始化成功！")
print("数据库已有文档：",collection.count())

#6.批量处理函数

def process_batch(batch):
    #整理当前批次的数据
    ids=[
        str(item["metadata"]["id"])
        for item in batch
    ]

    #查询哪些ID已经入库
    existing=collection.get(ids=ids)
    existing_ids=set(existing["ids"])

    #只处理尚未入库的记录
    new_items=[
        item for item in batch
        if str(item["metadata"]["id"]) not in existing_ids
    ]

    if not new_items:
        return 0

    documents=[]
    metadatas=[]
    new_ids=[]

    for item in new_items:

        new_ids.append(str(item["metadata"]["id"]))
        documents.append(item["page_content"])

        metadata=item["metadata"]

        metadatas.append({
            "id":int(metadata["id"]),
            "labels":int(metadata["labels"]),
            "count":int(metadata["count"])
        })

    #生成文本向量
    embeddings=model.encode(
        documents,
        batch_size=BATCH_SIZE,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    #写入ChromaDB
    collection.upsert(
        ids=new_ids,
        documents=documents,
        metadatas=metadatas,
        embeddings=embeddings.tolist()
    )

    return len(new_items)

#7.读取JSONL并分批入库

print("\n开始读取评论并进行向量化...")

total_count=0
new_count=0
batch=[]

with open(INPUT_PATH,"r",encoding="utf-8") as f:
    for line in f:

        if not line.strip():
            continue

        item=json.loads(line)

        batch.append(item)
        total_count+=1

        if len(batch)>=CHUNK_SIZE:

            new_count += process_batch(batch)

            batch=[]

            print(
                f"已读取:{total_count}条|"
                f"本次新增:{new_count}条|"
                f"数据库总数:{collection.count()}条"
            )

#处理最后一批不足256条的数据
if batch:
    new_count += process_batch(batch)

#8.输出最终结果
print("读取文档总数：",total_count)
print("本次新增文档：",new_count)
print("数据库总文档数：",collection.count())
print("向量维度：",model.get_sentence_embedding_dimension())

print("数据库保存位置：",DB_PATH)