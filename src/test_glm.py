import os
from pathlib import Path
from dotenv import load_dotenv
from anthropic import Anthropic 

#1.加载环境变量
BASE_DIR=Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR/".env")

API_KEY=os.getenv("ZHIPU_API_KEY")
BASE_URL=os.getenv("ZHIPU_BASE_URL")
MODEL=os.getenv("ZHIPU_MODEL")

if not API_KEY:
    raise ValueError("没有读取到质谱API Key")

#2. 创建客户端
client=Anthropic(
    auth_token=API_KEY,
    base_url=BASE_URL
)

#3.测试模型
print("正在连接质谱GLM-5.3...")

response=client.messages.create(
    model=MODEL,
    max_tokens=8192,
    messages=[
        {
            "role":"user",
            "content":"请介绍你如何帮助跨境电商卖家分析Amazon商品评论。"
        }
    ]
)

#4.输出结果
print("\n===========GLM测试结果==========")

print("模型名称:", response.model)
print("结束原因:", response.stop_reason)
print("返回内容块数量:", len(response.content))

for item in response.content:
    print("内容类型:", item.type)

    if item.type == "text":
        print("实际返回内容:", repr(item.text))
        print("回答内容:")
        print(item.text)

print("\n测试完成!")