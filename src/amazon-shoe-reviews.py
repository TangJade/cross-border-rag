from datasets import load_dataset
import pandas as pd

# 加载这个鞋子评论数据集
ds = load_dataset("juliansimon/amazon-shoe-reviews")

# 转成pandas dataframe（取train部分）
df = ds["train"].to_pandas()

# 保存成csv，utf-8-sig防止乱码
df.to_csv("amazon_shoe_reviews.csv", index=False, encoding="utf-8-sig")