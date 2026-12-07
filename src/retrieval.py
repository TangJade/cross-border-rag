#加载Embedding模型和ChromaDB，根据评分生成过滤条件，执行带评分筛选的语义检索。
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

#1.项目配置
BASE_DIR=Path(__file__).resolve().parent.parent
DB_PATH=BASE_DIR/"chroma_db"

COLLECTION_NAME="amazon_reviews"

MODEL_NAME="paraphrase-multilingual-MiniLM-L12-v2"

#2.加载模型和数据库
def load_resources():
    print("正在加载Embedding模型...")

    model=SentenceTransformer(
        MODEL_NAME,
        device="cpu"
    )

    print("Embedding模型加载成功!")

    print("\n正在连接Chromadb...")

    client=chromadb.PersistentClient(
        path=str(DB_PATH)
    )

    collection=client.get_collection(
        name=COLLECTION_NAME
    )

    print("数据库连接成功!")
    print("当前文档数量:",collection.count())

    return model,collection

#3.根据评分选择过滤条件
def get_rating_filter(mode):
    if mode=="all":
        return None

    elif mode=="negative":
        #1~2星差评
        return{
            "labels":{
                "$lte":1
            }
        }
    
    elif mode=="neutral":
        #3星中评
        return{
            "labels":2
        }

    elif mode=="positive":
        #4~5星好评
        return{
            "labels":{
                "$gte":3
            }
        }

    else:
        raise ValueError("不支持的评分筛选模式!")

#4.执行语义检索
def search_reviews(
    model,
    collection,
    query,
    mode="all",
    top_k=10
):
    if not query or not query.strip():
        raise ValueError("查询问题不能为空!")

    if top_k<1:
        raise ValueError("top_k必须大于0!")

    print("\n正在生成查询向量...")

    query_embedding=model.encode(
        query,
        normalize_embeddings=True
    )

    print("查询向量生成成功!")
    print("向量维度:",len(query_embedding))

    #获取评分过滤条件
    rating_filter=get_rating_filter(mode)

    print("\n正在检索相关评论...")

    query_args={
        "query_embeddings":[
            query_embedding.tolist()
        ],
        "n_results":top_k,
        "include":[
            "documents",
            "metadatas",
            "distances"
        ]
    }

    #只有选择评分模式时才添加过滤条件
    if rating_filter is not None:
        query_args["where"]=rating_filter

    results=collection.query(**query_args)

    return results
