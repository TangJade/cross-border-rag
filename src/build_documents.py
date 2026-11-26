import pandas as pd
import json
from pathlib import Path

#项目根目录
BASE_DIR=Path(__file__).resolve().parent.parent

#读取清洗后的数据
input_path=BASE_DIR/"data"/"processed"/"cleaned_with_count.csv"

#输出RAG文档
output_path=BASE_DIR/"data"/"processed"/"rag_docouments.jsonl"

#读取CSV
df=pd.read_csv(input_path)
documents=[]
for index,row in df.iterrows():

    #评论正文
    content=str(row["text"]).strip()
    if not content or content=="nan":
        continue

    #构建RAG文档
    document={
        "page_content":content,
        "metadata":{
            "id":int(row["id"])if pd.notna(row["id"])else index+1,
            "labels":int(row["labels"]),
            "count":int(row["count"])
        }
    }
    documents.append(document)

#保存为JSONL文件
with open(output_path,"w",encoding="utf-8")as f:
    for doc in documents:
        f.write(json.dumps(doc,ensure_ascii=False)+"\n")
print("RAG文档构建完成！")
print("文档数量：",len(documents))
print("保存位置：",output_path)