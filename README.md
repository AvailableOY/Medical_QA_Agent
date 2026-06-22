# Medical_QA_Agent

基于 Django、LangGraph、RAG、Neo4j、Chroma、MySQL 和 Redis 构建的医疗智能问答系统。项目面向医疗健康科普场景，支持医学文档检索、中药材/食材知识图谱检索、多轮会话追问、问答链路追踪、Redis 缓存、接口限流和热门问题统计。

> 说明：本项目用于医疗健康知识问答与工程实践展示，回答内容不能替代医生诊断、处方或线下医疗建议。

## 项目亮点

- 基于 Django 构建医疗问答后端服务，集成大模型 API，实现问题解析、知识检索、答案生成与接口返回。
- 基于 LangGraph 设计多路由 Agent，根据问题类型自动选择向量检索、Neo4j 知识图谱检索、混合检索或通用回答路径。
- 构建父子文档 RAG 检索机制，使用 Chroma 存储子文档向量索引，通过子文档精准召回、父文档补充上下文，提高回答完整性与可解释性。
- 基于 Neo4j 构建中药材/食材知识图谱，抽象功效、主治、适用人群、禁忌、配伍等结构化关系。
- 设计医疗问答安全兜底策略，在资料不足、低相关或高风险问题下控制回答边界，降低模型幻觉和误导性建议风险。
- 引入 Redis 实现短期会话上下文、接口限流、会话级分布式锁、热点问答缓存和热门问题排行榜。
- 使用 MySQL 持久化问答链路记录，记录用户、会话、请求、路由、检索命中数、兜底原因、响应耗时和异常信息，支持复盘与统计分析。

## 技术栈

- 后端框架：Django
- Agent 编排：LangGraph
- 大模型接口：OpenAI-compatible API / Qwen-compatible API
- 向量检索：Chroma
- Embedding / Rerank：SentenceTransformers / CrossEncoder
- 知识图谱：Neo4j
- 关系数据库：MySQL
- 缓存与并发控制：Redis
- 工具服务：MCP Streamable HTTP

## 系统架构

```text
用户请求
  |
  v
Django API
  |
  |-- Redis 限流 / 会话锁 / 会话历史 / 热点缓存
  |
  v
LangGraph Medical QA Agent
  |
  |-- 问题改写：结合 Redis 会话历史补全追问
  |-- 路由判断：vector_only / graph_only / both / general_answer
  |-- RAG 检索：Chroma + 父子文档
  |-- 图谱检索：Neo4j
  |-- 安全兜底：低相关 / 高风险 / 资料不足
  |
  v
大模型生成回答
  |
  |-- MySQL 保存问答链路记录
  |-- Redis 写入短期会话历史与热点缓存
  |
  v
返回答案、参考资料、debug 信息
```

## 核心功能

### 1. 多路由 Agent

系统会根据用户问题自动选择不同处理路径：

- `vector_only`：疾病、症状、检查、慢病管理等医学文档问题。
- `graph_only`：中药材、食材、功效、禁忌、适用人群等结构化知识问题。
- `both`：同时涉及疾病和食材/药材的问题，例如“糖尿病患者能不能吃苦瓜”。
- `general_answer`：通用健康科普问题。

### 2. 父子文档 RAG

医学文档以父文档保存完整内容，以子文档切片建立向量索引。检索时先命中高相关子片段，再回溯父文档补充上下文、注意事项和安全提示。

### 3. Neo4j 知识图谱

图谱数据包含 Herb、Effect、Indication、Population、Precaution、DietTherapy、Compatibility 等节点和关系，适合回答食材/药材的功效、主治、禁忌和适用人群问题。

### 4. 多用户会话隔离

每次请求都会携带或生成：

- `user_id`：用户标识
- `session_id`：会话标识
- `request_id`：请求标识

Redis 使用 `session_id` 作为 key 空间隔离依据，保存最近 5 轮对话，默认 2 小时过期，避免不同用户上下文污染。

### 5. Redis 企业级能力

- 短期会话上下文：`medical:session:{session_id}:messages`
- 接口限流：`medical:rate:{user_id_or_ip}`
- 会话级分布式锁：`medical:lock:session:{session_id}`
- 热点问答缓存：`medical:qa:public:{question_hash}`
- 热门问题排行：`medical:hot_questions`

### 6. 问答链路追踪

MySQL 中的 `qa_chatrecord` 表记录：

- 用户问题与最终回答
- Agent 路由结果
- 向量检索词与图谱检索词
- 向量/图谱命中数量
- 参考资料数量
- 兜底策略与原因
- 响应耗时
- 异常信息

## 接口说明

### 健康检查

```http
GET /qa/health/
```

### 大模型配置检查

```http
GET /qa/llm/check/
```

### 医疗问答

```http
POST /qa/chat/
Content-Type: application/json
```

请求示例：

```json
{
  "user_id": "user_001",
  "session_id": "optional-session-id",
  "question": "糖尿病饮食要注意什么？"
}
```

返回示例：

```json
{
  "code": 200,
  "msg": "success",
  "data": {
    "chat_record_id": 1,
    "user_id": "user_001",
    "session_id": "generated-or-request-session-id",
    "request_id": "generated-request-id",
    "question": "糖尿病饮食要注意什么？",
    "route": "vector_only",
    "answer": "...",
    "references": [],
    "fallback": {
      "risk_level": "normal",
      "reason": "正常回答"
    },
    "debug": {
      "cache_hit": false,
      "vector_result_count": 2,
      "graph_result_count": 0
    }
  }
}
```

### 问答历史

```http
GET /qa/chat-records/?limit=20
```

### 问答统计

```http
GET /qa/chat-records/stats/
```

统计内容包括总问答数、平均耗时、路由分布、兜底分布、异常率、平均检索命中数等。

### 热门问题

```http
GET /qa/hot-questions/?limit=10
```

## 本地启动

### 1. 克隆项目

```bash
git clone https://github.com/AvailableOY/Medical_QA_Agent.git
cd Medical_QA_Agent
```

### 2. 创建并激活虚拟环境

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

### 3. 安装依赖

建议根据当前环境生成 `requirements.txt` 后安装：

```bash
pip install -r requirements.txt
```

### 4. 配置环境变量

在项目根目录创建 `.env`：

```env
LLM_API_KEY=your_api_key
LLM_API_URL=your_llm_api_url
LLM_MODEL=your_model_name

EMBEDDING_MODEL_PATH=your_embedding_model_path
RERANKER_MODEL_PATH=your_reranker_model_path

NEO4J_URI=neo4j+s://your-neo4j-host
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=your_neo4j_password
NEO4J_DATABASE=neo4j

REDIS_URL=redis://127.0.0.1:6379/0
```

不要将 `.env` 上传到 GitHub。

### 5. 启动 MySQL、Redis、Neo4j

确保以下服务可用：

- MySQL：保存问答记录
- Redis：保存会话上下文、缓存、限流和热门问题排行
- Neo4j：保存中药材/食材知识图谱

### 6. 数据库迁移

```bash
python manage.py makemigrations
python manage.py migrate
```

### 7. 构建 RAG 索引

```bash
python qa/rag/parent_child_builder.py
```

### 8. 导入 Neo4j 图谱数据

```bash
python qa/graph/graph_importer.py
```

### 9. 启动 MCP 工具服务

新开一个终端：

```bash
python -m qa.mcp.server
```

### 10. 启动 Django 服务

再开一个终端：

```bash
python manage.py runserver
```

访问：

```text
http://127.0.0.1:8000/qa/health/
```

## 数据目录说明

```text
data/raw_docs/        医学 RAG 原始文档
data/parent_docs/     父文档 JSON
data/chroma_child_db/ Chroma 子文档向量库
data/graph_docs/      Neo4j 图谱导入文档
```

如果数据体积较大，建议不要全部提交到 GitHub，可在 README 中说明数据来源和构建方式。

## GitHub 上传注意事项

以下文件不建议上传：

```text
.env
db.sqlite3
*.log
__pycache__/
data/chroma_child_db/
```

如果包含真实 API Key、数据库密码或 Neo4j 密码，请先从 Git 历史中清理后再公开仓库。

## 项目价值

这个项目不是简单的大模型聊天 Demo，而是围绕医疗问答场景构建了完整的工程闭环：

- Agent 路由决策
- RAG 与知识图谱融合检索
- 医疗安全兜底
- 多用户上下文隔离
- Redis 缓存与并发控制
- MySQL 链路追踪
- 统计分析与热门问题反馈

这些能力可以支撑后续继续扩展为面向真实业务的医疗健康知识助手。
