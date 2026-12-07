
from retrieval import load_resources, search_reviews


# 1. 加载模型和数据库

model, collection = load_resources()


# 2. 选择评分范围

print("请选择评论评分范围：")
print("1. 全部评论")
print("2. 只看差评（1~2星）")
print("3. 只看中评（3星）")
print("4. 只看好评（4~5星）")

choice = input("\n请输入选项（1-4）：").strip()

mode_map = {
    "1": "all",
    "2": "negative",
    "3": "neutral",
    "4": "positive"
}

if choice not in mode_map:
    print("输入错误，请输入1、2、3或4。")
    raise SystemExit

mode = mode_map[choice]


# 3. 输入检索问题


query = input("\n请输入你想查询的问题：").strip()

if not query:
    print("查询问题不能为空。")
    raise SystemExit


# 4. 执行检索

results = search_reviews(
    model=model,
    collection=collection,
    query=query,
    mode=mode,
    top_k=30
)


# 5. 提取检索结果

documents = results.get("documents") or []
metadatas = results.get("metadatas") or []
distances = results.get("distances") or []
ids = results.get("ids") or []

# 当前只有一个查询，因此取第一组结果
documents = documents[0] if len(documents) > 0 else []
metadatas = metadatas[0] if len(metadatas) > 0 else []
distances = distances[0] if len(distances) > 0 else []
ids = ids[0] if len(ids) > 0 else []

# 调试：检查ChromaDB返回的元数据结构
print("\n========== 元数据结构检查 ==========")
print("matadatas整体类型:",type(results.get("metadatas")))
print("matadatas整体内容:",repr(results.get("metadatas"))[:1000])

if metadatas:
    print("第一条metadata类型:",type(metadatas[0]))
    print("第一条metadata内容:",repr(metadatas[0]))

print("====================================\n")


#6.过滤短评论

MIN_LENGTH=20

filtered_results=[]

for doc,metadata,distance,doc_id in zip(
    documents,metadatas,distances,ids
):
    if isinstance(metadata,list):
        if len(metadata)==1 and isinstance(metadata[0],dict):
            metadata=metadata[0]
        else:
            metadata={}
    if not isinstance(metadata,dict):
        metadata={}

    if not isinstance(doc,str):
        continue

    doc=doc.strip()

    if len(doc)<MIN_LENGTH:
        continue

    filtered_results.append(
        (doc,metadata,distance,doc_id)
    )


# 7. 展示结果

mode_names = {
    "all": "全部评论",
    "negative": "差评（1~2星）",
    "neutral": "中评（3星）",
    "positive": "好评（4~5星）"
}

print("\n" + "=" * 60)
print("Amazon评论语义检索结果")
print(f"评论范围：{mode_names[mode]}")
print(f"短评论过滤标准：不少于{MIN_LENGTH}个字符")
print("=" * 60)

# 最多展示10条
display_results=filtered_results[:10]

if not display_results:
    print("过滤后没有找到符合条件的评论。")

else:
    for i,(doc,metadata,distance,doc_id)in enumerate(
        display_results,start=1
    ):

        labels = metadata.get("labels")
        count = metadata.get("count", "未知")

        # labels 从0开始，对应1~5星
        if labels is not None:
            try:
                rating = int(labels) + 1
            except (ValueError, TypeError):
                rating = "未知"
        else:
            rating = "未知"

        print(f"\n【第{i}条评论】")
        print(f"文档ID：{doc_id}")
        print(f"距离分数：{distance:.4f}")
        print(f"评分：{rating}星")
        print(f"出现次数：{count}")
        print(f"评论长度：{len(doc)}个字符")
        print(f"评论内容：{doc}")

print("\n" + "=" * 60)
print(f"原始检索候选数量：{len(documents)}")
print(f"过滤后评论数量：{len(filtered_results)}")
print(f"最终展示数量：{len(display_results)}")
print("=" * 60)