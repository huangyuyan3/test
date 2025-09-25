from transformers import AutoModel, AutoTokenizer

# 定义CodeBERT模型名称（官方版本）
model_name = "microsoft/codebert-base"

# 下载并加载分词器
tokenizer = AutoTokenizer.from_pretrained(model_name)

# 下载并加载模型
model = AutoModel.from_pretrained(model_name)

# 验证是否成功加载
print("CodeBERT模型加载成功！")
print(f"模型名称：{model_name}")
print(f"分词器词汇表大小：{len(tokenizer)}")