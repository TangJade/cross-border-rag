#Amazon评论RAG生成模块
from pathlib import Path
import os

from dotenv import load_dotenv
from anthropic import Anthropic

from retrieval import load_resources,search_reviews

# 1. 项目路径和API配置
BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(BASE_DIR / ".env")

API_KEY = os.getenv("ZHIPU_API_KEY")
BASE_URL = os.getenv("ZHIPU_BASE_URL")
MODEL = os.getenv("ZHIPU_MODEL")

if not API_KEY:
    raise ValueError("没有读取到智谱API Key，请检查项目根目录下的.env文件")

if not BASE_URL:
    raise ValueError("没有读取到ZHIPU_BASE_URL，请检查.env文件")

if not MODEL:
    raise ValueError("没有读取到ZHIPU_MODEL，请检查.env文件")

#2.初始化GLM客户端
client=Anthropic(
    auth_token=API_KEY,
    base_url=BASE_URL
)

#3.将评分编码转换成星级
def convert_rating(label):
    rating_map={
        0:1,
        1:2,
        2:3,
        3:4,
        4:5
    }

    return rating_map.get(label,"未知")

#4.整理ChromaDB检索结果
def format_retrieval_results(results):
    documents=results.get("documents")or[]
    metadatas=results.get("metadatas")or[]
    distances=results.get("distances")or[]

    #ChromaDB返回的是二维列表，取本次查询的第一组结果
    documents=documents[0] if documents else []
    metadatas=metadatas[0] if metadatas else []
    distances=distances[0] if distances else []

    evidence_list=[]

    for index,document in enumerate(documents):
        metadata=(
            metadatas[index]
            if index < len(metadatas) and metadatas[index] 
            else {}
        )

        distance=(
            distances[index]
            if index < len(distances)
            else None
        )

        review_id=metadata.get("id","未知")
        label=metadata.get("labels")
        count=metadata.get("count",1)

        rating=convert_rating(label) if label is not None else "未知"

        evidence={
            "id":review_id,
            "rating":rating,
            "count":count,
            "distance":distance,
            "text":document
        }

        evidence_list.append(evidence)

    return evidence_list

# 5. 构建发给GLM的提示词
def build_prompt(query, evidence_list, mode):
    mode_names = {
        "all": "全部评论",
        "negative": "差评（1~2星）",
        "neutral": "中评（3星）",
        "positive": "好评（4~5星）"
    }

    evidence_text = ""

    for item in evidence_list:
        evidence_text += (
            f"\n评论ID：{item['id']}\n"
            f"评分：{item['rating']}星\n"
            f"出现次数：{item['count']}\n"
            f"向量距离：{item['distance']}\n"
            f"评论内容：{item['text']}\n"
            "------------------------------\n"
        )

    prompt = f"""
你是一名专业的跨境电商Amazon商品评论分析助手。

请根据下面检索到的Amazon商品评论，回答用户的问题。

【用户问题】
{query}

【本次评论筛选范围】
{mode_names.get(mode, mode)}

【检索到的评论证据】
{evidence_text}

请遵守以下要求：

1. 只能根据提供的评论证据进行分析，不得编造评论内容或数据。
2. 使用中文回答。
3. 总结消费者的主要观点、具体问题或产品优点。
4. 如果不同评论表达了相似观点，可以归纳为一个主题。
5. 重要结论后标注对应的评论ID，例如：[评论ID：12345]。
6. 如果证据不足以支持某个结论，请明确说明证据不足。
7. 不要把本次检索到的评论数量当成整个Amazon数据集的统计结果。
8. 不要把向量距离解释为概率或准确率。
9. 最后给出简洁的产品改进建议，但要区分评论事实和你的建议。

请按照以下结构回答：

一、核心结论

二、消费者具体反馈

三、评论证据

四、产品改进建议

五、分析局限性
"""

    return prompt

#6.调用GLM生成分析结果
def generate_analysis(query,evidence_list,mode):
    if not evidence_list:
        return "\n没有检索相关评论，暂时无法生成分析结果"

    prompt=build_prompt(query,evidence_list,mode)

    print("\n正在调用GLM-5.3生成分析结果...")

    response=client.messages.create(
        model=MODEL,
        max_tokens=4096,
        messages=[
            {
                "role":"user",
                "content":prompt
            }
        ]
    )

    answer=""

    for block in response.content:
        if block.type == "text":
            answer += block.text

    return answer

#7.主程序
def main():
    print("="*50)
    print("Amazon商品评论RAG分析助手")
    print("="*50)

    #加载Embedding模型和ChromaDB
    model,collection=load_resources()

    print("\n请选择评论评分范围:")
    print("1.全部评论")
    print("2.只看差评(1~2星)")
    print("3.只看中评(3星)")
    print("4.只看好评(4~5星)")

    choice=input("\n请输入选项:").strip()

    mode_map={
        "1":"all",
        "2":"negative",
        "3":"neutral",
        "4":"positive"
    }

    mode=mode_map.get(choice)

    if mode is None:
        print("无效选项，程序结束。")
        return

    query=input("\n请输入你想分析的问题:").strip()

    if not query:
        print("问题不能为空!")
        return

    #语义检索
    results=search_reviews(
        model=model,
        collection=collection,
        query=query,
        mode=mode,
        top_k=8
    )

    #整理检索证据
    evidence_list=format_retrieval_results(results)

    print(f"\n本次检索到{len(evidence_list)}条评论。")

    if not evidence_list:
        print("没有检索到相关评论，无法继续分析。")
        return

    #输出检索证据，方便核对
    print("\n==========检索到的评论证据==========")

    for item in evidence_list:
        print(f"\n评论ID:{item['id']}")
        print(f"评分:{item['rating']}星")
        print(f"出现次数:{item['count']}")
        print(f"评论内容:{item['text']}")

    #调用GLM生成分析
    try:
        answer=generate_analysis(
            query=query,
            evidence_list=evidence_list,
            mode=mode
        )

        print("\n==========GLM分析结果==========")
        print(answer)

    except Exception as e:
        print("\nGLM调用失败:",e)

if __name__ == "__main__":
    main()