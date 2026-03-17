# 导入命令行参数解析工具，用于处理用户输入的查询文本
import argparse
# from dataclasses import dataclass
# 导入 Chroma 向量数据库类，用于存储和检索文档向量
from langchain_community.vectorstores import Chroma
# 导入本地 HuggingFace 嵌入模型（用于本地生成向量）
from langchain_community.embeddings import HuggingFaceEmbeddings
# 导入 OpenAI 兼容的嵌入模型，用于生成查询文本的向量表示
from langchain_openai import OpenAIEmbeddings
# 导入 OpenAI 聊天模型，用于根据上下文生成回答
from langchain_openai import ChatOpenAI
# 导入聊天提示模板类，用于构建结构化的提示语
from langchain.prompts import ChatPromptTemplate
# 导入环境变量加载工具，用于读取 .env 文件中的配置信息
from dotenv import load_dotenv
# 导入操作系统接口模块，用于访问系统环境变量
import os

# Chroma 向量数据库的持久化存储路径（与 create_database.py 中保持一致）
CHROMA_PATH = "chroma"

# RAG 提示词模板：指示模型仅基于提供的上下文回答问题
PROMPT_TEMPLATE = """
Answer the question based only on the following context:

{context}

---

Answer the question based on the above context: {question}
"""

# 加载项目根目录下的 .env 文件，读取 API 密钥等敏感配置
load_dotenv()

os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")


def get_embedding_function():
    """
    获取嵌入模型函数
    
    Returns:
        OpenAIEmbeddings: 配置好的嵌入模型实例
        
    Raises:
        RuntimeError: 当未设置 DEEPSEEK_API_KEY 时抛出异常
    """
    use_deepseek_embeddings = os.getenv("USE_DEEPSEEK_EMBEDDINGS", "").lower() in (
        "1",
        "true",
        "yes",
    )

    if use_deepseek_embeddings:
        deepseek_api_key = os.getenv("DEEPSEEK_API_KEY")
        if not deepseek_api_key:
            raise RuntimeError("请在环境变量或 .env 中设置 DEEPSEEK_API_KEY")

        base_url = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
        model = os.getenv("DEEPSEEK_EMBEDDING_MODEL", "deepseek-embedding-v2")
        return OpenAIEmbeddings(
            openai_api_key=deepseek_api_key,
            openai_api_base=base_url,
            model=model,
        )

    model_name = os.getenv("HF_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    return HuggingFaceEmbeddings(model_name=model_name)


def get_llm():
    """
    获取大语言模型函数
    
    Returns:
        ChatOpenAI: 配置好的聊天模型实例
        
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
    # 获取聊天模型名称，默认使用 deepseek-chat
    model = os.getenv("DEEPSEEK_CHAT_MODEL", "deepseek-chat")
    
    # 创建并返回 OpenAI 兼容的聊天模型实例（使用 DeepSeek API）
    return ChatOpenAI(
        openai_api_key=deepseek_api_key,  # 设置 API 密钥
        openai_api_base=base_url,         # 设置 API 基础 URL
        model=model                       # 指定聊天模型
    )


def main():
    """主函数：执行 RAG 查询流程"""
    
    # ========== 第一步：解析命令行参数 ==========
    # 创建命令行参数解析器
    parser = argparse.ArgumentParser()
    # 添加位置参数：查询文本
    parser.add_argument("query_text", type=str, help="The query text.")
    # 解析参数
    args = parser.parse_args()
    query_text = args.query_text

    # ========== 第二步：初始化向量数据库 ==========
    if not os.path.exists(CHROMA_PATH):
        print(f"未找到向量库目录：{CHROMA_PATH}。请先运行：python create_database.py")
        return

    # 获取嵌入模型实例
    embedding_function = get_embedding_function()
    # 加载已存在的 Chroma 数据库（包含之前创建的文档向量）
    db = Chroma(persist_directory=CHROMA_PATH, embedding_function=embedding_function)

    # ========== 第三步：在数据库中搜索相关文档 ==========
    # top_k：召回的候选 chunk 数量（类似数据库查询 limit）
    # relevance_threshold：相关性阈值，太高会导致“明明检索到了但被过滤掉”
    # 经验：本地 sentence-transformers 的分数一般不会像 OpenAI embeddings 那样高，0.2~0.6 很常见
    top_k = int(os.getenv("TOP_K", "5"))
    relevance_threshold = float(os.getenv("RELEVANCE_THRESHOLD", "0.3"))

    results = db.similarity_search_with_relevance_scores(query_text, k=top_k)
    
    if len(results) == 0:
        print("未检索到任何结果。请确认已运行 create_database.py 且 data/books 目录下有文档。")
        return

    top_score = results[0][1]
    print("Top results (score, source):")
    for doc, score in results:
        print(f"- {score:.4f}\t{doc.metadata.get('source')}")

    if top_score < relevance_threshold:
        print(f"最高相关性分数 {top_score:.4f} 低于阈值 {relevance_threshold:.4f}。")
        print("你可以：1) 重新建库（确保 embeddings 配置一致）；2) 降低 RELEVANCE_THRESHOLD；3) 增大 TOP_K。")
        return

    # ========== 第四步：构建 RAG 提示词 ==========
    # 将所有匹配文档的内容用分隔符连接起来，形成上下文
    context_text = "\n\n---\n\n".join([doc.page_content for doc, _score in results])
    # 从模板创建聊天提示对象
    prompt_template = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
    # 格式化提示词，填入上下文和查询问题
    prompt = prompt_template.format(context=context_text, question=query_text)
    # 打印完整的提示词（用于调试）
    print(prompt)

    # ========== 第五步：调用大语言模型生成回答 ==========
    # 获取聊天模型实例
    model = get_llm()
    # 使用模型根据提示词生成回答
    response_text = model.predict(prompt)

    # ========== 第六步：整理并输出结果 ==========
    # 提取所有匹配文档的来源信息（通常是原始文件路径）
    sources = [doc.metadata.get("source", None) for doc, _score in results]
    # 格式化最终输出：包含回答内容和参考来源
    formatted_response = f"Response: {response_text}\nSources: {sources}"
    # 打印最终结果
    print(formatted_response)


if __name__ == "__main__":
    main()
