# LangChain RAG 入门项目（文件功能整理版）

这是一个最小可运行的 RAG（Retrieval-Augmented Generation，检索增强生成）示例：把本地文档切分后做向量化，存入 Chroma 向量数据库；查询时先检索相关片段，再把片段作为上下文交给大模型生成回答（本仓库已改为默认使用 DeepSeek）。

## 项目结构

```
.
├─ data/
│  └─ books/
│     └─ alice_in_wonderland.md   # 示例文档（被索引的知识库）
├─ chroma/                        # 运行 create_database.py 后生成（向量库持久化目录，已被 .gitignore 忽略）
├─ compare_embeddings.py          # 小实验：生成 embedding 并比较两个词的向量距离
├─ create_database.py             # 读取文档→切分→生成 embedding→写入 Chroma
├─ query_data.py                  # 从 Chroma 检索→拼接上下文→调用 Chat 模型回答
├─ requirements.txt               # 依赖列表
└─ README.md
```

## 各文件功能说明

| 文件/目录 | 作用 | 你可能会改哪里 |
|---|---|---|
| `data/books/` | 存放要被检索的原始资料（当前仅示例 `alice_in_wonderland.md`） | 换成你的文档；保持后缀与加载器匹配（本项目默认 `*.md`） |
| `create_database.py` | 构建知识库：加载 `data/books` 下的 Markdown → 文本切分 → 生成 embedding → 持久化到 `chroma/` | `DATA_PATH`、切分参数（`chunk_size/chunk_overlap`）、embedding 选择、是否清空旧库（当前每次都会删 `chroma/` 重建） |
| `query_data.py` | 查询：把问题做 embedding → 从 Chroma 相似度检索（`k=3`）→ 拼 prompt → 调用 DeepSeek（OpenAI 兼容接口）生成回答并输出来源 | `k`、相关性阈值（当前 `0.3`）、Prompt 模板、`DEEPSEEK_CHAT_MODEL`、embedding 选择 |
| `compare_embeddings.py` | 对 embedding 的直观演示：打印单词向量、用 evaluator 比较两个词的 embedding 距离 | 用于学习/验证，不影响主流程 |
| `requirements.txt` | 固定版本依赖 | 新手建议先照版本装，跑通后再升级 |
| `.gitignore` | 忽略 `.env` 与本地向量库目录 `chroma/` | 一般无需修改 |

## 快速开始（Windows / macOS / Linux）

### 1）安装依赖

由于 `chromadb` 相关依赖（尤其是 `onnxruntime`）在不同平台上可能会遇到安装问题，建议按下面顺序：

1. （可选，主要为解决 `onnxruntime` 安装问题）
   - macOS：优先用 conda 安装 `onnxruntime`：
     ```bash
     conda install onnxruntime -c conda-forge
     ```
   - Windows：先安装 Microsoft C++ Build Tools，并完成环境变量配置（可参考该安装指南：<https://github.com/bycloudai/InstallVSBuildToolsWindows>）。
2. 安装 Python 依赖：
   ```bash
   pip install -r requirements.txt
   ```
3. （可选）如果你想用 `unstructured` 来解析 `.md`，再额外安装：
   ```bash
   pip install "unstructured[md]"
   ```

### 2）配置环境变量（DeepSeek Key）

在项目根目录创建 `.env`（该文件已被 `.gitignore` 忽略），内容示例：

```bash
DEEPSEEK_API_KEY=你的DeepSeekKey
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_CHAT_MODEL=deepseek-chat
HF_EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
```

如果你确认你的 DeepSeek 接入支持 OpenAI 兼容的 embeddings 端点，可以开启：

```bash
USE_DEEPSEEK_EMBEDDINGS=true
DEEPSEEK_EMBEDDING_MODEL=deepseek-embedding-v2
```

多轮对话记忆（简易版）默认由前端携带最近 N 条历史消息发给后端，你可以通过环境变量调整长度：

```bash
MEMORY_MAX_MESSAGES=10
```

### 3）创建向量数据库（首次/文档更新后需要）

```bash
python create_database.py
```

运行后会在项目目录生成 `chroma/`，里面是向量库持久化数据。

### 4）查询

```bash
python query_data.py "How does Alice meet the Mad Hatter?"
```

输出包含两部分：
- 发送给模型的完整 Prompt（包含检索到的上下文片段）
- 最终回答，以及对应的来源（`metadata["source"]`）

## 简易前端（网页）

启动服务（先确保已运行过 `python create_database.py` 生成 `chroma/`）：

```bash
pip install -r requirements.txt
uvicorn server:app --reload --port 8000
```

然后打开浏览器访问：

- http://127.0.0.1:8000/

## 主流程（发生了什么）

1. `create_database.py`
   - `DirectoryLoader(DATA_PATH, glob="*.md")` 读取文档
   - `RecursiveCharacterTextSplitter` 按字符数切成 chunk（带重叠）
   - `Chroma.from_documents(chunks, embedding_function, persist_directory="chroma")` 写入向量库（默认本地 embedding）
2. `query_data.py`
   - 用同一 embedding 方法对 query 向量化
   - `similarity_search_with_relevance_scores(query, k=3)` 检索最相关的片段
   - 把片段拼进 Prompt，再调用 DeepSeek（通过 `ChatOpenAI` 的 OpenAI 兼容接口）生成回答

## 常见调整点（新手友好）

- 想让回答“更依赖资料，少自由发挥”：收紧 `PROMPT_TEMPLATE`、提高相关性阈值（`0.7`）、减小 `k`
- 想让召回“更全”：增大 `k`、降低阈值、调整 `chunk_size/chunk_overlap`
- 想换自己的文档：把文件放到 `data/books/`（或改 `DATA_PATH`），然后重新运行 `create_database.py`

## 参考

- 原作者视频教程：<https://www.youtube.com/watch?v=tcqEUSNCn8I>
