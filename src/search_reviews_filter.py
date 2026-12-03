
from retrieval import load_resources, search_reviews


# ==============================
# 1. 加载模型和数据库
# ==============================

model, collection = load_resources()


# ==============================
# 2. 选择评分范围
# ==============================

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


# ==============================
# 3. 输入检索问题
# ==============================

query = input("\n请输入你想查询的问题：").strip()

if not query:
    print("查询问题不能为空。")
    raise SystemExit


# ==============================
# 4. 执行检索
# ==============================

results = search_reviews(
    model=model,
    collection=collection,
    query=query,
    mode=mode,
    top_k=10
)


# ==============================
# 5. 提取检索结果
# ==============================

documents = results.get("documents") or []
metadatas = results.get("metadatas") or []
distances = results.get("distances") or []
ids = results.get("ids") or []

# 当前只有一个查询，因此取第一组结果
documents = documents[0] if len(documents) > 0 else []
metadatas = metadatas[0] if len(metadatas) > 0 else []
distances = distances[0] if len(distances) > 0 else []
ids = ids[0] if len(ids) > 0 else []


# ==============================
# 6. 展示结果
# ==============================

mode_names = {
    "all": "全部评论",
    "negative": "差评（1~2星）",
    "neutral": "中评（3星）",
    "positive": "好评（4~5星）"
}

print("\n" + "=" * 60)
print("Amazon评论语义检索结果")
print(f"评论范围：{mode_names[mode]}")
print("=" * 60)

if not documents:
    print("没有找到符合条件的评论。")

else:
    result_count = min(
        len(documents),
        len(metadatas),
        len(distances),
        len(ids)
    )

    for i in range(result_count):

        doc = documents[i]
        metadata = metadatas[i]
        distance = distances[i]
        doc_id = ids[i]

        # 兼容 metadata 意外出现列表的情况
        if isinstance(metadata, list):
            if len(metadata) == 1 and isinstance(metadata[0], dict):
                metadata = metadata[0]
            else:
                metadata = {}

        if not isinstance(metadata, dict):
            metadata = {}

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

        print(f"\n【第{i + 1}条评论】")
        print(f"文档ID：{doc_id}")
        print(f"距离分数：{distance:.4f}")
        print(f"评分：{rating}星")
        print(f"出现次数：{count}")
        print(f"评论内容：{doc}")

print("\n" + "=" * 60)
print(f"本次共检索到 {len(documents)} 条评论")
print("=" * 60)
