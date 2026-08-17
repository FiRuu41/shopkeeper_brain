# Shopkeeper Brain

掌柜智库是一个面向产品说明书、设备手册和技术资料的 RAG 知识库项目。它把文档导入、图片理解、文本切分、混合向量检索、HyDE 检索、网络搜索、RRF 融合、Rerank 重排序和多轮问答串成了两条 LangGraph 流程，并通过 FastAPI 和静态 HTML 页面提供使用入口。

## 功能

- 导入 PDF 和 Markdown 文档。
- PDF 通过 MinerU 转换为 Markdown。
- 提取 Markdown 图片，将图片保存到 MinIO，并使用 VLM 生成图片摘要。
- 按标题、段落、代码块、表格和长度策略切分文档。
- 使用 LLM 识别文档中的商品名或主体名。
- 使用 BGE-M3 同时生成 1024 维稠密向量和稀疏向量，写入 Milvus。
- 查询时执行商品名确认、Milvus 混合检索、HyDE 检索和 DashScope MCP WebSearch。
- 使用 RRF 合并两路本地向量结果，再使用 BGE-Reranker 对本地结果和网络结果统一排序。
- 支持非流式问答、SSE 流式问答、任务进度和 MongoDB 多轮历史记录。

## 系统结构

### 文档导入流程

```text
entry_node
  -> pdf_to_md_node       # 仅 PDF 文件执行
  -> md_img_node
  -> document_spliter_node
  -> item_name_recognition_node
  -> embedding_chunks_node
  -> milvus_import_node
```

Markdown 文件从 `md_img_node` 开始处理；PDF 文件先经过 MinerU 转换为 Markdown。导入接口会立即返回 `task_id`，具体处理在后台任务中执行，前端通过状态接口轮询节点进度。

### 查询问答流程

```text
item_name_confirmed_node
  -> hybrid_vector_search_node  # 原始问题混合检索
  -> hyde_vector_search_node    # 假设性文档混合检索
  -> web_mcp_search_node        # DashScope MCP 网络搜索
  -> rrf_merge_node             # 合并两路本地 Milvus 结果
  -> reranker_node              # 本地结果 + 网络结果统一重排序
  -> answer_output_node
```

三路检索从 `multi_search` 分支并行执行，`join_node` 会等待三路结果汇聚后再继续。`session_id` 标识一次多轮会话，`task_id` 标识一次查询任务。

## 运行环境

建议使用以下环境：

- Python 3.12
- Docker Desktop，包含 Docker Compose v2
- 能访问 DashScope API 的网络环境
- 能运行本地 BGE-M3 和 BGE-Reranker 的 CPU 或 GPU 环境

项目的 Docker Compose 文件只负责基础设施容器。两个 FastAPI 服务默认在宿主机的 Python 虚拟环境中运行，因此不需要构建应用镜像。

## 基础设施容器

根目录的 `docker-compose.yml` 提供 Milvus 所需的基础服务、MongoDB 和可选管理工具。

| 服务 | 容器/镜像 | 宿主机端口 | 是否需要 | 用途 |
| --- | --- | ---: | --- | --- |
| Etcd | `milvus-etcd` / `quay.io/coreos/etcd:v3.5.25` | 未映射，容器内 `2379` | 必需 | Milvus 元数据和服务发现，应用不直接访问 |
| MinIO | `milvus-minio` / `minio/minio:RELEASE.2024-12-18T13-15-44Z` | `9000`, `9001` | 必需 | Milvus 对象存储，以及上传原文件和图片 |
| Milvus | `milvus-standalone` / `milvusdb/milvus:v2.5.5` | `19530`, `9091` | 必需 | 存储和检索稠密/稀疏向量 |
| MongoDB | `mongodb` / `mongo:7.0` | `27017` | 必需 | 保存查询历史会话 |
| Attu | `attu` / `zilliz/attu:v2.5.10` | `7000` | 可选 | Milvus 可视化管理界面 |
| Neo4j | `neo4j` / `neo4j:2025-community` | `7474`, `7687` | 可选 | 知识图谱预留服务，当前导入和查询主流程未使用 |

容器之间的依赖关系如下：

```text
Etcd + MinIO -> Milvus -> Attu
MongoDB 独立运行
Neo4j 独立运行，目前不参与主流程
```

端口说明：

- Milvus `19530` 是 Python SDK 连接端口，`9091` 用于健康检查。
- MinIO `9000` 是 S3 兼容 API，`9001` 是控制台。
- Etcd `2379` 只供 Milvus 在 Compose 内部网络访问，不需要在宿主机配置。
- Attu 访问地址为 `http://127.0.0.1:7000`。
- Neo4j 浏览器地址为 `http://127.0.0.1:7474`，Bolt 连接地址为 `bolt://127.0.0.1:7687`。

## 启动基础设施

在仓库根目录执行：

```powershell
docker compose up -d
docker compose ps
```

默认启动的服务是 Etcd、MinIO、Milvus 和 MongoDB。Milvus 第一次启动可能需要一段时间，可以查看日志：

```powershell
docker compose logs -f standalone
```

启动 Attu：

```powershell
docker compose --profile tools up -d
```

启动 Neo4j：

```powershell
docker compose --profile optional up -d
```

同时启动两个可选服务：

```powershell
docker compose --profile tools --profile optional up -d
```

默认 Compose 配置使用以下本地开发账号：

- MinIO：`minioadmin / minioadmin`
- Neo4j：`neo4j / neo4j123456`

修改 `knowledge/.env` 中的连接配置时，要与实际服务账号保持一致。应用首次连接 MinIO 时会自动创建 `MINIO_BUCKET_NAME` 指定的 Bucket。

停止基础设施：

```powershell
docker compose --profile tools --profile optional down
```

`down` 默认只停止并删除容器，Compose 数据卷仍然保留；再次执行 `up -d` 可以继续使用原数据。

## Python 环境

在仓库根目录执行：

```powershell
python -m venv knowledge/.venv
knowledge/.venv/Scripts/python.exe -m pip install --upgrade pip
knowledge/.venv/Scripts/python.exe -m pip install -r knowledge/requirements.txt
```

复制配置模板：

```powershell
Copy-Item knowledge/.env.example knowledge/.env
```

然后编辑 `knowledge/.env`，至少填写以下配置。

### LLM、VLM 和 DashScope

```dotenv
OPENAI_API_KEY=你的DashScope兼容模式API密钥
OPENAI_API_BASE=https://dashscope.aliyuncs.com/compatible-mode/v1
LLM_DEFAULT_MODEL=qwen-plus
MODEL=qwen-plus
ITEM_MODEL=qwen-plus
VL_MODEL=qwen-vl-plus
```

代码中 `AIClients` 使用 `LLM_DEFAULT_MODEL` 创建通用 LLM 客户端；导入和查询流程配置还会读取 `MODEL`、`ITEM_MODEL` 和 `VL_MODEL`。为了避免模型配置不一致，首次运行时建议先让 `LLM_DEFAULT_MODEL` 和 `MODEL` 使用同一个可用模型。

其中：

- LLM 用于商品名识别、查询改写和最终答案生成。
- VLM 用于带图片的 Markdown 文档图片摘要；没有图片的文档不会调用图片摘要接口。
- `OPENAI_API_BASE` 使用 OpenAI 兼容接口时填写兼容模式地址，不要把 MCP 地址填到这里。

### BGE-M3 和 BGE-Reranker

```dotenv
BGE_M3_PATH=BAAI/bge-m3
BGE_DEVICE=cpu
BGE_FP16=False
BGE_RERANKER_LARGE=BAAI/bge-reranker-large
EMBEDDING_DIM=1024
```

模型名称也可以替换为本地目录。第一次创建客户端时会加载模型，模型缓存目录和下载方式由以下配置控制：

```dotenv
MINERU_MODEL_SOURCE=modelscope
MODELSCOPE_OFFLINE=0
MODELSCOPE_CACHE=./models/modelscope
HF_HOME=./models/huggingface
```

`BGE_DEVICE` 和 `BGE_FP16` 同时用于当前代码中的 BGE-M3 和 BGE-Reranker。GPU 环境可以根据显存情况改为 `cuda:0` 并评估是否启用 FP16。

### Milvus、MinIO 和 MongoDB

宿主机运行 FastAPI 时使用 `localhost`：

```dotenv
MILVUS_URL=http://localhost:19530
CHUNKS_COLLECTION=knowledge_chunks
ITEM_NAME_COLLECTION=knowledge_item_names
ENTITY_NAME_COLLECTION=knowledge_entities

MINIO_ENDPOINT=localhost:9000
MINIO_ACCESS_KEY=minioadmin
MINIO_SECRET_KEY=minioadmin
MINIO_BUCKET_NAME=knowledge-base

MONGO_URL=mongodb://localhost:27017
MONGO_DB_NAME=knowledge
```

Milvus 集合名必须在导入和查询两边保持一致。MinIO 的 `9000` 是应用连接地址，不要填写控制台端口 `9001`。

### DashScope MCP WebSearch

当前查询图无条件执行 `web_mcp_search_node`，因此查询功能需要有效的 MCP 配置：

```dotenv
MCP_DASHSCOPE_BASE_URL=https://dashscope.aliyuncs.com/api/v1/mcps/WebSearch/mcp
MCP_DASHSCOPE_API_KEY=你的DashScopeAPI密钥
```

如果密钥缺失或无效，查询阶段会出现 `401 Unauthorized`，查询任务会失败。这个配置使用的 API 密钥和 OpenAI 兼容接口可以是同一个 DashScope 密钥，但必须分别填写到对应变量。

### MinerU 和 Neo4j

PDF 导入依赖 MinerU；Markdown 导入不需要执行 PDF 转换，但完整安装仍建议使用项目 requirements。Neo4j 的配置保留在模板中，当前代码没有把 Neo4j 接入导入或查询主链路，暂时不启动也不影响这两条主流程。

## 启动两个 API 服务

两个入口文件的 `__main__` 默认端口都写成了 `8001`，所以不能直接同时用 `python -m` 启动。请在两个 PowerShell 窗口分别执行 Uvicorn 命令指定不同端口。

### 文档导入服务

```powershell
knowledge/.venv/Scripts/python.exe -m uvicorn knowledge.api.import_router:app --host 0.0.0.0 --port 8000
```

导入页面：

```text
http://127.0.0.1:8000/front/import.html
```

### 查询服务

```powershell
knowledge/.venv/Scripts/python.exe -m uvicorn knowledge.api.query_router:app --host 0.0.0.0 --port 8001
```

查询页面：

```text
http://127.0.0.1:8001/chat/chat.html
```

两个服务的 Swagger 文档分别位于：

- `http://127.0.0.1:8000/docs`
- `http://127.0.0.1:8001/docs`

启动顺序建议为：

1. 启动 Docker 基础设施并确认 Milvus、MinIO、MongoDB 已正常运行。
2. 创建并填写 `knowledge/.env`。
3. 启动文档导入服务和查询服务。
4. 先上传至少一份 PDF 或 Markdown 文档，等待导入任务完成并写入 Milvus。
5. 再打开查询页面提问。

## API 接口

### 上传文档

`POST http://127.0.0.1:8000/upload`

请求类型是 `multipart/form-data`，文件字段名必须是 `file`：

```powershell
curl.exe -X POST "http://127.0.0.1:8000/upload" -F "file=@D:\docs\manual.pdf"
```

返回示例：

```json
{
  "message": "文件上传成功",
  "task_id": "e1af06b4"
}
```

### 查询导入进度

`GET http://127.0.0.1:8000/status/{task_id}`

返回字段：

- `status`：任务状态。
- `running_list`：正在执行的节点中文名。
- `done_list`：已经完成的节点中文名。
- `durations`：每个节点的耗时，单位为秒。

导入节点的展示名称包括：`检查文件`、`PDF转Markdown`、`Markdown图片处理`、`文档切分`、`主体名称识别`、`向量生成`、`导入向量数据库` 和 `处理完成`。

### 非流式查询

`POST http://127.0.0.1:8001/query`

请求体：

```json
{
  "query": "RS-12数字万用表如何测量电阻",
  "session_id": "",
  "is_stream": false
}
```

`session_id` 为空时由服务自动生成；后续请求携带同一个值即可继续多轮会话。非流式请求会等待查询图执行完成后返回：

```json
{
  "message": "查询请求已完成",
  "session_id": "生成或传入的会话ID",
  "task_id": "任务ID",
  "answer": "模型生成的答案",
  "error": "",
  "running_list": [],
  "done_list": [],
  "durations": {}
}
```

### SSE 流式查询

先提交查询：

```json
{
  "query": "RS-12数字万用表如何测量电阻",
  "session_id": "已有会话ID或空字符串",
  "is_stream": true
}
```

接口返回 `session_id` 和 `task_id` 后，前端通过以下地址建立 SSE 连接：

```text
GET http://127.0.0.1:8001/stream/{task_id}
```

事件类型：

- `progress`：节点运行状态、完成节点和耗时。
- `delta`：答案生成过程中的文本片段。
- `final`：答案生成结束，可能同时包含 `error`。

查询任务状态：

```text
GET /status/{task_id}
```

查询状态返回 `status`、`running_list`、`done_list`、`durations`、`answer` 和 `error`。

### 历史会话

```text
GET    /history/{session_id}?limit=50
DELETE /history/{session_id}
```

历史消息由 MongoDB 保存，查询页面使用 `session_id` 读取和清理会话。

## 常见问题

### 两个 API 不能同时启动

如果直接运行两个入口文件，它们都会尝试绑定 `8001`。使用上面的 Uvicorn 命令，把导入服务放在 `8000`，查询服务放在 `8001`。

### 上传接口返回 422

请求必须使用 `multipart/form-data`，字段名是 `file`。JSON、普通表单字段或字段名写成 `upload_file` 都不会匹配当前接口。

### 报错 `gbk codec can't decode byte 0xff`

这通常表示把二进制图片或 PDF 当成文本文件读取。检查导入流程中读取图片/PDF 的代码，二进制文件应使用 `rb`，Markdown 文本才使用合适的文本编码读取。

### 报错 `404` 或 MCP `401 Unauthorized`

模型接口的 404 通常是模型名或兼容 API 地址不匹配；MCP 401 则表示 `MCP_DASHSCOPE_API_KEY` 无效、为空或没有权限。分别检查 `OPENAI_API_BASE`、`LLM_DEFAULT_MODEL`、`VL_MODEL` 和 MCP 两组配置。

### 报错找不到图片或本地文件

导入任务使用 `knowledge/temp_data/<task_id>/` 保存本次文件。请从项目根目录启动服务，确保 `MD_ROOT_DIR` 和 `knowledge/core/paths.py` 的项目路径解析不被 IDE 的工作目录覆盖。

### 查询没有召回结果

先确认上传任务状态为完成，再确认 Milvus 中已经存在 `knowledge_chunks` 和 `knowledge_item_names` 集合，并检查查询服务使用的 `MILVUS_URL` 与导入服务一致。

## 项目结构

```text
knowledge/
  api/                  FastAPI 导入和查询入口
  core/                 路径和依赖注入
  front/                导入页和查询页
  processor/
    import_process/     文档导入 LangGraph 流程
    query_process/      查询问答 LangGraph 流程
  prompts/              LLM 提示词
  schema/               API 请求和响应模型
  services/             上传服务和查询服务
  utils/                AI 客户端、存储客户端、任务状态、SSE 等工具
  .env.example          环境变量模板
  requirements.txt      Python 依赖
docker-compose.yml      Milvus、MinIO、Etcd、MongoDB 等基础设施
```
