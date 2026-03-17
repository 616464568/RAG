"""
server.py

作用：
- 提供一个最小的 Web 服务：
  1) GET /          返回前端页面（web/index.html）
  2) POST /api/chat 接收用户输入，执行 RAG（检索 + 生成）并返回回答

页面结构（类豆包简化版）：
- 左侧：会话列表（浏览器本地 localStorage 保存）
- 中间：对话消息流
- 底部：输入框 + 发送按钮

环境变量（.env）常用项：
- DEEPSEEK_API_KEY / DEEPSEEK_BASE_URL / DEEPSEEK_CHAT_MODEL：控制生成模型
- HF_EMBEDDING_MODEL：控制本地 embeddings 模型（默认 sentence-transformers/all-MiniLM-L6-v2）
- USE_DEEPSEEK_EMBEDDINGS / DEEPSEEK_EMBEDDING_MODEL：可选切换到 DeepSeek embeddings（需网关支持）
- TOP_K：检索召回条数（默认 5）
- MEMORY_MAX_MESSAGES：多轮记忆携带的历史消息条数上限（默认 10）
"""

# ==================== 导入依赖模块 ====================
import os
import uuid
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from langchain_community.vectorstores import Chroma
from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_openai import OpenAIEmbeddings

# 导入 create_database 中的增量更新函数
from create_database import add_single_document

# 加载 .env 文件中的环境变量
load_dotenv()
# 关闭 Chroma 的匿名遥测（避免在控制台输出 telemetry 相关报错/提示）
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

# ==================== 目录与路径配置 ====================
BASE_DIR = Path(__file__).resolve().parent  # 获取当前文件所在目录的绝对路径
WEB_DIR = BASE_DIR / "web"                  # 前端静态资源目录
CHROMA_PATH = os.getenv("CHROMA_PATH", "chroma")  # 向量数据库存储路径，默认为 chroma
DATA_PATH = BASE_DIR / "data" / "books"     # 原始数据存储路径

# 确保数据目录存在
if not DATA_PATH.exists():
    DATA_PATH.mkdir(parents=True, exist_ok=True)

# ==================== RAG Prompt 模板 ====================
# 要求模型只根据检索到的上下文回答，避免"自由发挥"
PROMPT_TEMPLATE = """
You are a helpful assistant.

Conversation so far (use this to keep multi-turn continuity, e.g., user preferences, names, follow-up questions):
{history}

Retrieved context from the user's documents (use this for factual answers about the documents):
{context}

Rules:
1) Answer the user's latest question using the conversation so far and the retrieved context.
2) If the answer is not in either the conversation history or the retrieved context, say you don't know.

User question: {question}
"""

# ==================== 创建 FastAPI 应用 ====================
app = FastAPI(title="LangChain RAG Tutorial (Simple UI)")

# 将 web 目录作为静态资源目录挂载到 /static
# 这样前端可以通过 /static/xxx 访问 CSS、JS 等文件
if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR), html=False), name="static")


# ==================== 请求/响应数据模型 ====================
class ChatRequest(BaseModel):   #DTO
    """
    聊天请求体结构
    """
    message: str              # 用户输入的问题
    session_id: str | None = None  # 前端会话 id（用于区分会话；本示例不在服务端存储历史，仅透传给前端）
    history: list[dict] | None = None  # 可选：前端携带的历史对话（用于多轮记忆）


class ChatResponse(BaseModel):  #VO
    """
    聊天响应体结构
    """
    session_id: str           # 会话 id
    answer: str               # 模型最终回答
    sources: list[str]        # 去重后的来源列表（来自检索文档的 metadata）
    retrieved: list[dict]     # 检索命中明细（用于前端调试/展示：score、source、snippet 等）


# ==================== Embeddings 函数获取 ====================
def get_embedding_function():
    """
    获取文本向量化模型

    选择逻辑：
    - 默认使用本地 HuggingFace embeddings 模型
    - 可通过环境变量开关切换到 DeepSeek embeddings（需 DeepSeek 网关支持 OpenAI 兼容接口）

    Returns:
        embedding_function: 用于将文本转换为向量的模型实例
    """
    # 检查是否启用 DeepSeek embeddings
    use_deepseek_embeddings = os.getenv("USE_DEEPSEEK_EMBEDDINGS", "").lower() in (
        "1",
        "true",
        "yes",
    )

    if use_deepseek_embeddings:
        # 走 DeepSeek embeddings（需 DeepSeek 网关支持 OpenAI 兼容 embeddings 端点）
        deepseek_api_key = os.getenv("DEEPSEEK_API_KEY")
        if not deepseek_api_key:
            raise RuntimeError("请在环境变量或 .env 中设置 DEEPSEEK_API_KEY")

        base_url = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
        model = os.getenv("DEEPSEEK_EMBEDDING_MODEL", "deepseek-embedding-v2")
        return OpenAIEmbeddings(
            openai_api_key=deepseek_api_key,      # API 密钥
            openai_api_base=base_url,             # API 基础 URL
            model=model,                          # embeddings 模型名称
        )

    # 默认走本地 sentence-transformers embeddings（首次运行会自动下载模型到本机缓存）
    model_name = os.getenv("HF_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    return HuggingFaceEmbeddings(model_name=model_name)


# ==================== LLM 模型获取 ====================
def get_llm():
    """
    获取大语言模型（用于生成回答）

    固定使用 DeepSeek Chat 模型（通过 OpenAI 兼容接口调用）

    Returns:
        llm: 聊天模型实例
    """
    deepseek_api_key = os.getenv("DEEPSEEK_API_KEY")
    if not deepseek_api_key:
        raise RuntimeError("请在环境变量或 .env 中设置 DEEPSEEK_API_KEY")

    base_url = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
    model = os.getenv("DEEPSEEK_CHAT_MODEL", "deepseek-chat")
    return ChatOpenAI(
        openai_api_key=deepseek_api_key,  # API 密钥
        openai_api_base=base_url,         # API 基础 URL
        model=model                       # Chat 模型名称
    )


# ==================== 路由：首页 ====================
@app.get("/")
def index():
    """
    处理 GET 请求到根路径，返回前端入口页面

    Returns:
        FileResponse: 前端 HTML 文件
    """
    index_path = WEB_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=500, detail="前端资源不存在：web/index.html")
    return FileResponse(str(index_path))


# ==================== 路由：聊天接口 ====================
@app.post("/api/upload")
async def upload_file(file: UploadFile = File(...)):
    """
    处理文件上传并更新向量数据库
    
    Args:
        file (UploadFile): 上传的文件对象
    
    Returns:
        dict: 上传结果
    """
    # 1. 验证文件类型（仅支持 .md）
    filename = file.filename
    if not filename.endswith(".md"):
        raise HTTPException(status_code=400, detail="目前仅支持上传 .md 文件")
    
    # 2. 保存文件到 data/books
    # UploadFile 是 FastAPI 对上传文件的封装，file.read() 会读出 bytes
    # 这里用二进制方式写入（wb），等价于 Java 里使用 FileOutputStream 写文件
    save_path = DATA_PATH / filename
    try:
        content = await file.read()
        with open(save_path, "wb") as f:
            f.write(content)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"文件保存失败: {str(e)}")
        
    # 3. 触发增量更新（添加到向量库）
    # add_single_document 会做三件事：
    # 1) 读取这个 md 文件 -> 2) 切分成 chunk -> 3) 追加写入 chroma/
    # 这是同步函数，因此上传接口会等待入库完成后再返回（个人项目可接受；文件很大时才需要做异步队列）
    try:
        add_single_document(str(save_path))
    except Exception as e:
        # 如果更新失败，建议删除已保存的文件，避免数据不一致（这里暂不删除，方便排查）
        raise HTTPException(status_code=500, detail=f"更新知识库失败: {str(e)}")

    return {"filename": filename, "message": "上传成功并已加入知识库"}


@app.post("/api/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    """
    核心聊天接口：接收用户问题，执行 RAG 流程并返回答案

    RAG 流程：
    1. 校验用户输入
    2. 加载向量数据库
    3. 将用户问题向量化，检索相似文档片段
    4. 构建包含上下文的 prompt
    5. 调用 LLM 生成回答
    6. 整理来源信息并返回

    Args:
        req: ChatRequest 对象，包含用户问题和会话 id

    Returns:
        ChatResponse: 包含回答、来源和检索详情的响应对象
    """
    # ========== 步骤 1: 读取并校验用户输入 ==========
    message = (req.message or "").strip()  # 去除首尾空格
    if not message:
        raise HTTPException(status_code=400, detail="message 不能为空")

    # 如果没有传入 session_id，则生成一个新的 UUID
    session_id = req.session_id or str(uuid.uuid4())

    # ========== 步骤 2: 确保向量库存在 ==========
    # 需要先运行 create_database.py 生成 chroma/ 目录和向量数据
    if not Path(CHROMA_PATH).exists():
        raise HTTPException(status_code=400, detail="未找到向量库，请先运行 python create_database.py")

    # ========== 步骤 3: 检索相似文档 ==========
    # 获取 embeddings 模型
    embedding_function = get_embedding_function()

    # 加载 Chroma 向量数据库（persist_directory 指定数据持久化路径）
    db = Chroma(persist_directory=CHROMA_PATH, embedding_function=embedding_function)

    # 获取检索条数配置（默认 5 条）
    top_k = int(os.getenv("TOP_K", "5"))

    # 执行相似度搜索（带相关性评分）
    # results 是一个列表，每个元素是 (Document, score) 元组
    results = db.similarity_search_with_relevance_scores(message, k=top_k)

    # ========== 步骤 4: 整理检索结果 ==========
    retrieved_items: list[dict] = []  # 存储检索详情（用于返回给前端）
    context_text = ""                 # 存储拼接后的上下文文本（用于构建 prompt）

    if results:
        # 将每个检索结果转换为字典格式
        retrieved_items = [
            {
                "score": float(score),                    # 相关性分数
                "source": (doc.metadata.get("source") if doc.metadata else None),  # 文档来源
                "start_index": (doc.metadata.get("start_index") if doc.metadata else None),  # 起始位置
                "snippet": doc.page_content[:280],        # 内容片段（截取前 280 字符）
            }
            for doc, score in results
        ]
        # 将所有文档内容用分隔符拼接成完整的上下文
        context_text = "\n\n---\n\n".join([doc.page_content for doc, _score in results])

    # ========== 步骤 5: 生成回答 ==========
    history_items = req.history or []
    max_messages = int(os.getenv("MEMORY_MAX_MESSAGES", "10"))
    history_lines: list[str] = []
    for item in history_items[-max_messages:]:
        role = (item.get("role") or "").strip().lower()
        content = (item.get("content") or "").strip()
        if role not in ("user", "assistant"):
            continue
        if not content:
            continue
        prefix = "User" if role == "user" else "Assistant"
        history_lines.append(f"{prefix}: {content}")
    history_text = "\n".join(history_lines) if history_lines else "(empty)"

    # 创建 Prompt 模板
    prompt_template = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)

    # 格式化 prompt：将上下文和问题填入模板
    prompt = prompt_template.format(history=history_text, context=context_text, question=message)

    # 获取 LLM 模型实例
    model = get_llm()

    # 调用模型生成回答
    answer = model.predict(prompt)

    # ========== 步骤 6: 整理来源信息 ==========
    sources = []  # 去重后的来源列表
    for item in retrieved_items:
        src = item.get("source")
        if src and src not in sources:  # 避免重复
            sources.append(src)

    # 返回结构化响应
    return ChatResponse(
        session_id=session_id,      # 会话 id
        answer=answer,              # 模型回答
        sources=sources,            # 来源列表
        retrieved=retrieved_items   # 检索详情
    )
