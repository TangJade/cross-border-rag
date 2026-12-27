#实验二评估脚本：Amazon评论混合检索实验模块
#语义检索+关键词检索+综合排序

from pathlib import Path 
import re

from retrieval import load_resources,search_reviews

#1.项目配置
BASE_DIR=Path(__file__).resolve().parent.parent

TOP_K=300
FINAL_TOP_K=10

#2.不同问题对应的关键词、
KEYWORD_MAP={
    "鞋码":[
        "size", "sizing", "fit", "fits",
        "small", "large", "tight", "loose",
        "narrow", "wide", "too big", "too small",
        "true to size"
    ],

    "耐用性": [
        "durable","durability","wear and tear",
        "worn out","fall apart","falling apart",
        "came apart","coming apart","broke down",
        "broke apart","broke through",
        "broken","cracked","cracking","peeling",
        "ripped","torn","wore through",
        "wear through","lasted for","lasted me",
        "months of wear","years of wear"
    ],

    "鞋底质量": [
        # 鞋底结构
        "sole",
        "outsole",
        "midsole",
        "rubber sole",
        "shoe sole",

        # 鞋底脱落、开裂
        "sole separated",
        "sole detached",
        "sole came off",
        "sole falling off",
        "sole cracked",
        "sole split",

        # 鞋底磨损
        "sole wore out",
        "sole worn out",
        "sole wear",
        "worn sole",
        "worn outsole",
        "tread wore through",
        "treads wore through",

        # 抓地和防滑性能
        "traction",
        "grip",
        "slippery sole",
        "slippery",
        "non-slip",
        "slip resistant"
    ],

    "舒适度": [
        "comfortable", "uncomfortable",
        "comfort", "pain", "hurt",
        "cushion", "support"
    ],

    "外观": [
        "look", "looks", "appearance",
        "attractive", "cute", "beautiful",
        "stylish", "design"
    ]
}

#3.判断用户问题属于哪个主题
def detect_topic(query):
    topic_map={
        "鞋码": ["鞋码", "尺码", "合脚", "大小"],
        "耐用性": ["耐用", "磨损", "寿命", "损坏"],
        "鞋底质量": ["鞋底", "外底", "鞋跟"],
        "舒适度": ["舒适", "舒服", "脚痛"],
        "外观": ["外观", "好看", "款式"]
    }

    for topic,words in topic_map.items():
        if any(word in query for word in words):
            return topic

    return None

#4.关键词匹配评分
def calculate_keyword_score(text, keywords, debug=False):
    text = text.lower()

    # 排除容易产生误匹配的表达
    score_text = re.sub(r"\bsole product\b", " ", text)
    score_text = re.sub(r"\binside sole\b", " ", score_text)

    score = 0
    matched_keywords = []

    for keyword in keywords:
        if " " in keyword:
            if keyword in score_text:
                score += 2
                matched_keywords.append(keyword)
        else:
            pattern = r"\b" + re.escape(keyword) + r"\b"

            if re.search(pattern, score_text):
                score += 1
                matched_keywords.append(keyword)

    if debug:
        return score, matched_keywords

    return score

#5.混合检索
def hybrid_search(model,collection,query,mode="all"):
    print("\n正在执行语义检索...")

    results=search_reviews(
        model,
        collection,
        query,
        mode=mode,
        top_k=TOP_K
    )

    documents=results["documents"][0]
    metadatas=results["metadatas"][0]
    distances=results["distances"][0]

    print("语义检索实际返回数量:",len(documents))

    topic=detect_topic(query)

    keywords=KEYWORD_MAP.get(topic,[])

    print("识别到的问题主题:",topic)
    print("当前使用的关键词:",keywords)

    candidates=[]

    print("正在计算关键词匹配分数...")

    for document,metadata,distance in zip(
        documents,
        metadatas,
        distances
    ):

        keyword_score,matched_keywords=calculate_keyword_score(
            document,
            keywords,debug=True
        )

        #距离越小，语义分数越高
        semantic_score=1/(1+distance)

        #归一化关键词分数
        normalized_keyword_score=min(
            keyword_score/5,
            1
        )

        #混合评分
        final_score=(
            0.7*semantic_score
            +0.3*normalized_keyword_score
        )

        candidates.append({
            "text":document,
            "metadata":metadata,
            "distance":distance,
            "keyword_score":keyword_score,
            "matched_keywords":matched_keywords,
            "semantic_score":semantic_score,
            "final_score":final_score
        })

    print("\n==========关键词匹配调试==========")

    matched_count = sum(
        1 for item in candidates
        if item["keyword_score"] > 0
    )

    print("候选评论总数:", len(candidates))
    print("关键词命中数量:", matched_count)

    for item in candidates:
        if item["keyword_score"] > 0:
            print(
                "评论ID:", item["metadata"].get("id"),
                "关键词得分:", item["keyword_score"],
                "命中词:", item["matched_keywords"],
                "评论:", item["text"][:150]
            )

    #==========检查之前出现过的目标评论==========

    print("\n==========目标评论检查==========")

    for item in candidates:
        if str(item["metadata"].get("id")) in [
            "20296", "74609", "47365"
        ]:
            print(
                "目标ID:", item["metadata"].get("id"),
                "关键词得分:", item["keyword_score"],
                "命中词:", item["matched_keywords"]
            )

    #根据混合分数排序
    candidates.sort(
        key=lambda x:(
            x["keyword_score"]>0,
            x["final_score"]
        ),
        reverse=True
    )

    return candidates[:FINAL_TOP_K]

#6.展示检索结果
def display_results(results):
    print("\n==========混合检索结果==========")

    for rank,item in enumerate(results,start=1):
        metadata=item["metadata"]

        label=metadata.get("labels","未知")
        count=metadata.get("count",1)
        doc_id=metadata.get("id","未知")

        #labels:0→1星，1→2星......
        rating=int(label)+1 if str(label).isdigit() else "未知"

        print("\n"+"="*55)
        print(f"排名：{rank}")
        print(f"评论ID：{doc_id}")
        print(f"评分：{rating}星")
        print(f"出现次数：{count}")
        print(f"语义距离：{item['distance']:.4f}")
        print(f"关键词得分：{item['keyword_score']}")
        print(f"命中关键词: {item['matched_keywords']}")
        print(f"综合得分：{item['final_score']:.4f}")
        print(f"评论内容：{item['text']}")

#7.主程序
def main():
    print("正在加载检索资源...")
    model,collection=load_resources()
    print("资源加载成功!")
    print("\n请输入你的分析问题:")
    query=input("问题:").strip()

    if not query:
        print("问题不能为空!")
        return

    print("\n请选择评分范围:")
    print("1.全部评论")
    print("2.只看差评(1-2星)")
    print("3.只看中评(3星)")
    print("4.只看好评(4-5星)")

    choice = input("请选择:").strip()

    mode_map={
        "1":"all",
        "2":"negative",
        "3":"neutral",
        "4":"positive"
    }

    mode=mode_map.get(choice,"all")

    results=hybrid_search(
        model,
        collection,
        query,
        mode=mode
    )

    display_results(results)

if __name__ == "__main__":
    main()