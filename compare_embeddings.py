# 导入 OpenAI 兼容的嵌入模型，用于生成文本的向量表示
from langchain_openai import OpenAIEmbeddings
# 导入评估器加载工具，用于计算文本之间的相似度或距离
from langchain.evaluation import load_evaluator
# 导入环境变量加载工具，用于读取 .env 文件中的配置信息
from dotenv import load_dotenv
# 导入操作系统接口模块，用于访问系统环境变量
import os

# 加载项目根目录下的 .env 文件，读取 API 密钥等敏感配置
load_dotenv()


def get_embedding_function():
    """
    获取嵌入模型函数
    
    Returns:
        OpenAIEmbeddings: 配置好的嵌入模型实例
        
    Raises:
        RuntimeError: 当未设置 DEEPSEEK_API_KEY 时抛出异常
    """
    # 从环境变量中获取 DeepSeek API 密钥
    deepseek_api_key = os.getenv("DEEPSEEK_API_KEY")
    # 验证 API 密钥是否存在
    if not deepseek_api_key:
        raise RuntimeError("请在环境变量或 .env 中设置 DEEPSEEK_API_KEY")

    # 获取 DeepSeek API 基础 URL，默认使用官方地址
    base_url = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
    # 获取嵌入模型名称，默认使用 deepseek-embedding-v2
    model = os.getenv("DEEPSEEK_EMBEDDING_MODEL", "deepseek-embedding-v2")
    
    # 创建并返回 OpenAI 兼容的嵌入模型实例（使用 DeepSeek API）
    return OpenAIEmbeddings(
        openai_api_key=deepseek_api_key,  # 设置 API 密钥
        openai_api_base=base_url,         # 设置 API 基础 URL
        model=model,                      # 指定嵌入模型
    )


def main():
    """主函数：演示嵌入向量的生成和比较"""
    
    # ========== 第一部分：生成单个词的嵌入向量 ==========
    # 获取嵌入模型实例
    embedding_function = get_embedding_function()
    # 为单词 "apple" 生成嵌入向量（将文本转换为高维空间中的向量表示）
    vector = embedding_function.embed_query("apple")
    # 打印生成的向量（通常是一个包含数千个浮点数的列表）
    print(f"Vector for 'apple': {vector}")
    # 打印向量的维度长度
    print(f"Vector length: {len(vector)}")

    # ========== 第二部分：比较两个词之间的语义距离 ==========
    # 加载成对嵌入距离评估器，用于计算两个文本之间的相似度
    evaluator = load_evaluator("pairwise_embedding_distance", embeddings=embedding_function)
    # 定义要比较的两个词
    words = ("apple", "iphone")
    # 评估两个词之间的语义距离（返回值越接近 0 表示语义越相似）
    x = evaluator.evaluate_string_pairs(prediction=words[0], prediction_b=words[1])
    # 打印比较结果
    print(f"Comparing ({words[0]}, {words[1]}): {x}")


if __name__ == "__main__":
    main()
