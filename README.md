# Shopkeeper Brain

掌柜智库是一个面向产品文档和技术资料的 RAG 知识库项目。系统支持文档导入、图片摘要、文本切分、混合向量入库、多路召回、RRF 融合、Rerank 重排序、SSE 流式问答和历史会话管理。

## 功能概览

- 文档导入：支持 PDF / Markdown 导入，PDF 通过 MinerU 转 Markdown。
- 图片处理：提取 Markdown 图片，上传到 MinIO，并调用 VLM 生成图片摘要。
- 文档切分：按 Markdown 标题、代码块、表格和长度策略切分文档。
- 商品名识别：使用 LLM 提取商品/实体名，并写入 Milvus 商品名集合。
- 向量入库：使用 BGE-M3 生成稠密向量和稀疏向量，写入 Milvus。
- 查询流程：商品名确认、混合向量检索、HyDE 检索、MCP 网络搜索、RRF、Rerank 和最终答案生成。
- Web API：提供导入接口、查询接口、SSE 流式输出、任务状态和历史会话接口。
- 前端页面：`knowledge/front/import.html` 和 `knowledge/front/chat.html`。

## 项目结构

```text
knowledge/
  api/                  FastAPI 路由入口
  core/                 路径和依赖注入
  front/                静态前端页面
  processor/
    import_process/     文档导入 LangGraph 流程
    query_process/      查询问答 LangGraph 流程
  prompts/              LLM 提示词模板
  schema/               Pydantic 请求/响应模型
  services/             API 业务服务层
  utils/                AI、存储、向量、SSE、任务状态工具
```

## 核心流程

### 文档导入

```text
upload -> entry_node -> pdf_to_md_node -> md_img_node
       -> document_spliter_node -> item_name_recognition_node
       -> embedding_chunks_node -> milvus_import_node
```

### 查询问答

```text
query -> item_name_confirmed_node -> multi_search
      -> hybrid_vector_search_node
      -> hyde_vector_search_node
      -> web_mcp_search_node
      -> rrf_merge_node -> reranker_node -> answer_output_node
```

## 环境准备

建议使用 Python 3.12。

```powershell
cd <repo>
python -m venv knowledge/.venv
knowledge/.venv/Scripts/activate
pip install -r knowledge/requirements.txt
```

复制环境变量模板并填写自己的配置：

```powershell
Copy-Item knowledge/.env.example knowledge/.env
```

真实的 `knowledge/.env` 包含密钥、数据库地址和本地路径，已经被 `.gitignore` 排除，请不要提交。

## 依赖服务

项目运行需要以下服务或模型：

- OpenAI 兼容 LLM / VLM API，例如 DashScope 兼容模式。
- BGE-M3 Embedding 模型。
- BGE Reranker 模型。
- Milvus 向量数据库。
- MinIO 对象存储。
- MongoDB 历史会话存储。
- 可选：Neo4j 图数据库。
- 可选：DashScope MCP WebSearch。

## 启动导入服务

```powershell
cd <repo>
knowledge/.venv/Scripts/python.exe -m knowledge.api.import_router
```

打开页面：

```text
http://127.0.0.1:8001/front/import.html
```

## 启动查询服务

```powershell
cd <repo>
knowledge/.venv/Scripts/python.exe -m knowledge.api.query_router
```

打开页面：

```text
http://127.0.0.1:8001/chat/chat.html
```

## 主要接口

### 文档导入

- `POST /upload`
- `GET /status/{task_id}`

### 查询问答

- `POST /query`
- `GET /stream/{task_id}`
- `GET /status/{task_id}`
- `GET /history/{session_id}`
- `DELETE /history/{session_id}`

## 隐私与安全

仓库不会提交以下内容：

- `knowledge/.env` 真实环境变量。
- `.venv/` 虚拟环境。
- `.idea/` IDE 本地配置。
- `knowledge/temp_data/` 导入过程产生的文档内容。
- `knowledge/test/` 本地临时测试脚本。
- 本地上传文件、日志、缓存和 Playwright 运行产物。

公开仓库只保留源码、前端页面、配置模板和项目说明。
