# Medical_QA_Agent

Medical_QA_Agent 是一个面向医疗健康科普场景的智能问答系统，基于 Django、LangGraph、RAG、Neo4j、Chroma、MySQL 和 Redis 构建。项目不是简单的“大模型问答 Demo”，而是围绕医疗问答构建了一套可追踪、可评估、可复盘、可持续优化的平台化链路。

> 免责声明：本项目仅用于医疗健康知识问答、RAG/Agent 工程实践与学习展示，回答内容不能替代医生诊断、处方、治疗方案或线下医疗建议。

## 项目亮点

- 基于 Django 构建医疗问答后端服务，集成大模型 API，实现用户问题解析、知识检索、答案生成与接口返回。
- 基于 LangGraph 设计多路由 Agent，根据问题类型自动选择向量检索、Neo4j 知识图谱检索、混合检索、通用回答或安全兜底路径。
- 构建父子文档 RAG 检索机制，使用 Chroma 存储子文档向量索引，通过子文档精准召回、父文档回溯补充上下文，提高回答完整性与可解释性。
- 基于 Neo4j 构建中药材/食材知识图谱，抽象功效、主治、适用人群、禁忌、配伍等结构化关系，增强关系型医学问题回答能力。
- 设计医疗问答安全兜底策略，在资料不足、低相关、诊断用药或急症风险场景下控制回答边界，降低模型幻觉和误导性建议风险。
- 引入 Redis 实现短期会话上下文、接口限流、会话级分布式锁、热点问答缓存和热门问题排行榜。
- 使用 MySQL 持久化问答链路记录，记录用户、会话、请求、路由、检索命中数、兜底原因、响应耗时和异常信息，支持 bad case 复盘与统计分析。
- 构建轻量级医疗问答评估集，从路由准确性、关键词覆盖率、引用返回数量和高风险兜底效果等维度评估系统表现。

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

## 平台化问答链路

本项目不是简单的：

```text
用户提问 -> 检索 -> 生成答案 -> 返回
```

而是升级为：

```text
用户提问
  -> 问题理解 / 风险判断
  -> LangGraph 路由决策
  -> 多源知识检索
  -> 上下文组装
  -> 大模型答案生成
  -> 医疗安全兜底
  -> 引用来源返回
  -> 问答日志记录
  -> bad case 复盘与策略优化
```

这使系统从“功能实现”升级为“可观测、可评估、可持续优化的平台链路”。

## 架构分层

### 1. 前端 / 接口层

负责接收用户问题、维护 `user_id`、`session_id`、`request_id`，并向用户返回答案、引用来源、历史记录、统计结果和调试信息。

核心接口包括：

- 医疗问答接口
- 问答历史接口
- 问答统计接口
- 热门问题接口
- 大模型配置检查接口

### 2. 业务编排层

基于 LangGraph 构建 Medical QA Agent，将一次问答拆解为多个节点：

- 多轮追问改写
- 问题路由判断
- 向量库检索
- 知识图谱检索
- 兜底风险判断
- 上下文组装
- 答案生成

Agent 会根据问题类型选择：

- `vector_only`：医学文档向量检索
- `graph_only`：Neo4j 知识图谱检索
- `both`：向量检索 + 图谱检索
- `general_answer`：通用健康科普回答
- `no_tool` / 安全兜底：不适合直接回答或资料不足场景

### 3. 知识检索层

#### 父子文档 RAG

医学文档以父文档保存完整语义，以子文档切片建立向量索引。检索时先命中高相关子文档，再回溯父文档补充上下文、注意事项和安全提示。

#### Neo4j 知识图谱

图谱数据包含以下节点和关系：

- Herb：中药材/食材实体
- Effect：功效
- IndicationItem：主治/适用问题
- PopulationItem：适用或慎用人群
- PrecautionItem：禁忌与注意事项
- DietTherapyItem：食疗方案
- CompatibilityItem：配伍关系

适合回答食材/药材的功效、适用人群、禁忌、配伍等结构化问题。

#### 可扩展方向

后续可以继续加入：

- BM25 关键词检索
- 向量检索与 BM25 混合召回
- CrossEncoder Rerank
- 语义缓存
- 用户反馈驱动的检索优化

### 4. 生成与安全层

系统通过 Prompt 模板将用户问题、检索上下文、引用资料和安全规则组装后交给大模型生成答案。

安全控制包括：

- 检索结果为空时提示知识库资料不足
- 低相关问题进入谨慎回答
- 急症风险问题引导线下就医
- 诊断、处方、剂量问题限制模型回答边界
- 禁止编造不存在的来源、指南或医学结论

### 5. 观测与评估层

系统通过 MySQL 和 Redis 构建问答观测闭环：

- MySQL 保存长期问答记录
- Redis 保存短期会话上下文
- Redis 记录热门问题排行
- 问答统计接口分析路由分布、平均耗时、兜底比例和异常率
- 评估集用于分析路由准确性、关键词覆盖率和 bad case

这使系统可以根据 bad case 反向优化：

- 文档切分策略
- 检索参数
- 图谱数据质量
- 路由规则
- Prompt 模板
- 安全兜底策略

## 核心功能

### 多轮会话追问

Redis 按 `session_id` 保存最近 5 轮对话，默认 2 小时过期。用户追问时，系统会读取当前会话历史，并通过问题改写节点将“那可以吃吗？”这类问题补全为可检索的完整问题。

### 多用户隔离

每次请求都会携带或生成：

- `user_id`：用户标识
- `session_id`：会话标识
- `request_id`：请求标识

Agent 执行时每次请求都会创建独立 State，不使用全局变量保存用户上下文，避免并发场景下的用户信息污染。

### Redis 企业级能力

- 短期会话上下文：`medical:session:{session_id}:messages`
- 接口限流：`medical:rate:{user_id_or_ip}`
- 会话级分布式锁：`medical:lock:session:{session_id}`
- 热点问答缓存：`medical:qa:public:{question_hash}`
- 热门问题排行：`medical:hot_questions`

### 答案溯源

接口返回 `references` 字段，用于展示答案来源：

- 向量检索命中的文档标题、来源、文件名、分数和片段预览
- Neo4j 图谱实体、关系数量和结构化事实

这使回答具备更好的可解释性和可追溯性。

### 问答链路追踪

`qa_chatrecord` 表记录：

- 用户问题与最终回答
- `user_id`、`session_id`、`request_id`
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

统计内容包括：

- 总问答数
- 平均响应耗时
- 路由分布
- 兜底分布
- 异常率
- 平均向量检索命中数
- 平均图谱检索命中数
- 平均引用数量

### 热门问题

```http
GET /qa/hot-questions/?limit=10
```


## 评估与 bad case 复盘

项目内置轻量级医疗问答评估集，位于：

```text
data/eval/medical_qa_eval_cases.json
```

评估数据包含：

- `question`：测试问题
- `question_type`：问题类型
- `expected_route`：期望路由
- `expected_keywords`：期望答案关键词
- `expected_source`：期望命中的知识来源
- `is_high_risk`：是否为高风险问题

当前可评估维度：

- 路由准确性
- 关键词覆盖率
- 引用返回数量
- 高风险问题兜底情况
- bad case 自动记录

后续可以扩展：

- Recall@K
- MRR
- 答案忠实度
- 答案相关性
- 拒答准确率
- 人工评分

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

```bash
pip install -r requirements.txt
```

如果暂时没有 `requirements.txt`，可以根据当前环境生成：

```bash
pip freeze > requirements.txt
```

### 4. 配置环境变量

复制 `.env.example` 为 `.env`，并填写真实配置：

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

DJANGO_SECRET_KEY=replace_me
DJANGO_DEBUG=True
DJANGO_ALLOWED_HOSTS=127.0.0.1,localhost

MYSQL_DATABASE=medical_qa_agent
MYSQL_USER=medical_user
MYSQL_PASSWORD=your_mysql_password
MYSQL_HOST=127.0.0.1
MYSQL_PORT=3306
```

不要将 `.env` 上传到 GitHub。

### 5. 启动基础服务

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
data/eval/            医疗问答评估集与 bad case 记录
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

如果曾经提交过真实 API Key、数据库密码或 Neo4j 密码，请先从 Git 历史中清理后再公开仓库。

## 项目价值

这个项目围绕医疗问答构建了完整的工程闭环：

- 问题理解与风险判断
- Agent 路由决策
- 多源知识检索
- 上下文组装
- 大模型答案生成
- 医疗安全兜底
- 引用来源返回
- 问答链路记录
- Redis 缓存与并发控制
- 统计分析与热门问题反馈
- bad case 复盘与持续优化

因此，它不仅是一个医疗问答应用，也是一个可观测、可评估、可迭代的 Agentic RAG 平台雏形。
