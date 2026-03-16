"""
create_database.py

作用：
1) 从 data/books 目录加载 Markdown 文档
2) 将文档切分成小块（chunk）
3) 为每个 chunk 生成向量（embeddings）
4) 写入 Chroma 向量数据库（默认持久化到 chroma/ 目录）

说明：
- embeddings 默认使用本地 sentence-transformers（首次会自动下载模型到本机缓存）。
- 如果你确认你的 DeepSeek 接入支持 OpenAI 兼容 embeddings 端点，可通过环境变量切换为 DeepSeek embeddings。
"""

# 导入文档加载器，用于从指定目录批量加载文档文件
from langchain_community.document_loaders import DirectoryLoader
from langchain_community.document_loaders import TextLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
# 导入递归字符文本分割器，用于将长文档切分成合适大小的文本块
from langchain.text_splitter import RecursiveCharacterTextSplitter
# 导入文档模式类，表示文档对象的结构
from langchain.schema import Document
# 导入 OpenAI 兼容的嵌入模型，支持通过 API 生成文本向量表示
from langchain_openai import OpenAIEmbeddings
# 导入 Chroma 向量数据库，用于存储和检索文本向量
from langchain_community.vectorstores import Chroma
# 导入环境变量加载工具，用于读取 .env 文件中的配置信息
from dotenv import load_dotenv
# 导入操作系统接口模块，用于访问系统环境和文件系统
import os
# 导入文件操作工具，用于删除已存在的数据库目录
import shutil

# 加载项目根目录下的 .env 文件，读取 API 密钥等敏感配置
load_dotenv()

# 关闭 Chroma 的匿名遥测（避免在控制台输出 telemetry 相关报错/提示）
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

# Chroma 向量数据库的持久化存储路径
CHROMA_PATH = "chroma"
# 原始数据源路径，存放待处理的 Markdown 格式书籍文件
DATA_PATH = "data/books"


def get_embedding_function():
    """
    获取嵌入模型函数
    
    Returns:
        OpenAIEmbeddings: 配置好的嵌入模型实例
        
    Raises:
        RuntimeError: 当未设置 DEEPSEEK_API_KEY 时抛出异常
    """
    # 是否强制走 DeepSeek embeddings（需要 DeepSeek 网关支持 /embeddings 端点）
    use_deepseek_embeddings = os.getenv("USE_DEEPSEEK_EMBEDDINGS", "").lower() in (
        "1",
        "true",
        "yes",
    )

    if use_deepseek_embeddings:
        # 走 DeepSeek embeddings：通过 OpenAIEmbeddings 适配 OpenAI 兼容接口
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

    # 默认走本地 sentence-transformers embeddings（不需要任何 Key）
    model_name = os.getenv("HF_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    return HuggingFaceEmbeddings(model_name=model_name)


def main():
    """主函数：执行数据处理流程的入口点"""
    generate_data_store()


def generate_data_store():
    """
    生成向量数据存储
    
    执行完整的 RAG 数据准备流程：
    1. 加载原始文档
    2. 分割文本为合适的块
    3. 生成向量并保存到 Chroma 数据库
    """
    documents = load_documents()      # 步骤 1：从磁盘加载所有文档
    chunks = split_text(documents)    # 步骤 2：将文档分割成文本块
    save_to_chroma(chunks)            # 步骤 3：将文本块向量化并存储到数据库


def load_documents():
    """
    加载文档数据
    
    Returns:
        list[Document]: 包含所有文档内容和元数据的列表
    """
    # 这里使用 TextLoader 直接读取 Markdown 原文本，避免 unstructured 在某些环境下引入额外 NLP 依赖（如 nltk）导致报错
    # glob="*.md" 表示仅加载 Markdown 文件；如需加载 txt/pdf 等，可在此处扩展 loader
    loader = DirectoryLoader(
        DATA_PATH,
        glob="*.md",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
    )
    # 执行加载操作，返回文档对象列表
    documents = loader.load()
    return documents


def split_text(documents: list[Document]):
    """
    分割文档文本
    
    Args:
        documents (list[Document]): 待分割的文档列表
        
    Returns:
        list[Document]: 分割后的文本块列表
        
    Note:
        使用递归字符分割法，确保每个文本块大小适中且保持语义完整性
    """
    # 配置递归字符文本分割器：按字符长度切分，并保留 overlap 以减少上下文断裂
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,       # 单个文本块的最大字符数限制
        chunk_overlap=100,    # 相邻文本块间的重叠字符数，避免语义断裂
        length_function=len,  # 计算文本长度的方法
        add_start_index=True, # 在元数据中记录文本块在原文档中的起始位置
    )
    # 执行分割操作，生成文本块列表
    chunks = text_splitter.split_documents(documents)
    
    # 输出分割统计信息
    print(f"Split {len(documents)} documents into {len(chunks)} chunks.")

    # 调试输出：打印其中一个文本块的内容和元数据（方便确认切分效果）
    document = chunks[10]
    print(document.page_content)
    print(document.metadata)

    return chunks


def save_to_chroma(chunks: list[Document]):
    """
    保存文本块到 Chroma 向量数据库
    
    Args:
        chunks (list[Document]): 已分割的文本块列表
        
    Note:
        每次执行前会清除旧的数据库，确保数据一致性
    """
    # 检查并删除已存在的数据库目录，避免数据冲突
    # 注意：如果你不想每次重建都清库，可以把这段删除逻辑去掉
    if os.path.exists(CHROMA_PATH):
        shutil.rmtree(CHROMA_PATH)

    # 从文本块创建 Chroma 向量数据库：
    # - get_embedding_function() 会决定使用 DeepSeek embeddings 还是本地 embeddings
    # - persist_directory 指定持久化目录，之后 query_data.py 会从同一目录加载
    db = Chroma.from_documents(
        chunks,                    # 传入文本块列表
        get_embedding_function(),  # 使用嵌入模型将文本转换为向量
        persist_directory=CHROMA_PATH  # 指定数据库持久化存储路径
    )
    
    # 调用 persist 方法确保数据写入磁盘
    db.persist()
    # 输出保存结果统计信息
    print(f"Saved {len(chunks)} chunks to {CHROMA_PATH}.")


if __name__ == "__main__":
    main()
