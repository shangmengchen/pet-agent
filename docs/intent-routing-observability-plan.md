# 意图路由与链路监控实施方案

> 状态：核心链路、SQLite Trace 存储和宠物窗口查看面板已实现；分类阈值仍需用真实使用样例调优。
> 参考项目：[DevSupport-AI](https://github.com/xiaotuolu/DevSupport-AI)

## 目标

在现有桌面宠物 Agent 中加入轻量意图路由和端到端链路追踪。路由决定每轮请求需要哪些资源；Trace 展示路由选择及后续处理节点，使摄像头、记忆、模型和工具调用都能按一次请求关联查看。

实现需满足：

- 普通对话无需读取或发送摄像头画面。
- 当前画面问题能够访问当前帧；回忆类问题能够检索长期记忆和生活日志。
- 一次请求中的路由、检索、视觉、模型、工具、TTS 节点可按父子关系还原。
- 路由不确定或监控写入失败时，正常对话仍可继续。
- 默认只持久化元数据和简短摘要，不持久化原始音频、图像或完整对话。
- 不引入 LangGraph、FastAPI、Jaeger 等常驻服务；保留以后接入标准 OTLP 后端的可能。

## 当前项目背景

- 语音主流程位于 `workflows/voice_loop.py`。目前识别到一句话后固定读取一帧摄像头，并把图像交给 `Agent.chat`。
- `core/agent.py` 在同一入口构造对话上下文、调用模型和执行工具；工具由 `agent.tools` 配置启用。
- 知识、长期记忆和生活日志分别由 `core/knowledge.py`、`core/memory.py`、`core/app.py` 提供。
- 猫上桌监控及定时生活日志是独立后台流程，分别位于 `workflows/motion_watcher.py`、`workflows/log_loop.py`。
- 宠物 UI 使用 PyWebView，Python 桥接入口在 `main.py` 的 `PetBridge`；监控界面可通过该桥读取本地 Trace 数据。

## 总体架构

采用 **OpenTelemetry API/SDK + 本地 SQLite 导出与查询 + 宠物窗口链路视图**：

1. 业务代码通过 OpenTelemetry 的 Trace/Span API 标记处理步骤，使用标准父子关系、状态、属性和事件。
2. Span 导出至本地 SQLite。实现一个小型本地导出/查询适配层，不启动额外服务。
3. 宠物窗口展示最近 Trace 和所选 Trace 的步骤时间线。
4. 后续若要对接 Jaeger、Tempo 或其他 OTLP 后端，可增加导出器，业务代码保持不变。

Trace 上下文通过 OpenTelemetry 的上下文传播机制传递。对独立后台线程或排队播报，显式传递 Trace 上下文或创建新的后台 Trace，避免错误地把无关任务挂到用户请求下。

## 意图路由设计

### 路由结果

路由结果允许多个处理能力同时启用，不强制请求只能属于一个互斥类别。建议字段：

```text
intent: conversation | visual | memory | knowledge | tool | mixed | unknown
need_camera: bool
need_memory: bool
need_knowledge: bool
tool_name: optional string
confidence: 0.0–1.0
reason: 短原因码或脱敏摘要
route_version: 配置/规则版本
```

例子：

- “陪我聊会儿” → `conversation`，不取图。
- “猫现在在哪儿？” → `visual`，需要当前帧。
- “你上次说我家猫叫什么？” → `memory`，检索长期记忆。
- “刚才那只猫还在桌上吗？” → `mixed`，同时需要当前画面和相关历史。
- 明确的时间或已配置工具请求 → `tool`，只能选择配置允许的工具。

### 判定方式

- 明确请求先由轻量规则识别，避免为简单分类额外调用远程生成模型。
- 对模糊请求使用本地轻量语义分类；优先评估项目已有的本地 embedding 模型和少量意图示例。
- 只有置信度超过配置阈值才按分类执行；低置信度使用安全回退路径，并在 Trace 里标记 `fallback`。
- 视觉意图低置信度时不擅自读取或上传图像；可追问用户或走不带图的通用对话。
- 工具路由使用白名单；有副作用的工具不能仅凭分类结果自动执行。
- 多能力请求可并行检索相互独立的上下文；视觉回答仍需遵守当前画面证据规则。

语义分类的模型、阈值和示例集合在实施时通过真实请求集验证。不得让路由变成每轮固定的远程模型调用，否则可能增加延迟、费用和数据传输。

## Trace 范围与步骤

### 用户语音或文字轮次

每次用户输入一个根 Trace，来源标记为 `voice`、`console` 或 `ui`。语音唤醒等待和 VAD 静音循环不逐帧写 Trace；从识别到有效用户文本后开始记录。

典型步骤：

```text
user.turn
├─ stt.transcribe                 # 语音输入时
├─ intent.route
├─ context.world / knowledge.search / memory.search   # 按需出现
├─ camera.read / detector.yolo    # 视觉请求时
├─ agent.chat
│  ├─ llm.complete                # 每次模型调用单独记录
│  └─ tool.execute                # 实际发生工具调用时
└─ tts.speak                      # 语音输出时
```

### 后台任务

- 定时生活日志：每次实际生成日志时建立一个 `background.log` Trace，记录取帧、视觉模型、写入日志和记忆等步骤。
- 猫上桌监控：对实际进入判定/触发路径的候选事件建立 `watcher.event` Trace，记录检测结果、VLM 复核、冷却判断、播报、快照和事件日志。
- 普通空帧巡检不逐次持久化 Trace，避免 2 FPS 检测导致数据库快速增长。

### Span 信息

每个 Span 至少记录：

- `trace_id`、`span_id`、`parent_span_id`、名称、步骤序号、来源。
- 开始时间、耗时、状态（`ok`、`error`、`skip`）和错误类型/简短信息。
- 低敏属性，如意图、置信度、是否带图、模型名、工具名、检索命中数、图像尺寸、Token 用量（服务端提供时）。
- 输入输出摘要。默认摘要只描述元数据，例如文本长度、命中数量和返回长度。

Token 统计从 OpenAI 兼容接口响应的 usage 字段读取；没有 usage 时标记为不可用，不用估算值伪装成精确统计。Trace 列表和详情汇总聊天及 embedding 请求的输入、输出和总 Token，并按模型展示分项。模型成本不做默认估算，因为本地模型和中转服务的价格口径不同。

## 本地监控界面

在宠物窗口加入“链路监控”面板：

- 最近 Trace 列表：开始时间、来源、整体状态、总耗时、路由意图。
- Trace 详情：按时间显示有父子关系的步骤、耗时、状态、路由决策、属性和错误信息。
- 过滤：来源、状态、意图、时间范围；初版可先支持最近 N 条与失败 Trace。
- 详情仅显示经过脱敏的摘要，不显示音频和图像载荷。
- 查询使用 `PetBridge` 暴露的本地 Python API，不开放网络监听端口。

初版不制作成本看板；可先汇总请求数量、成功率、路由分布、失败节点和耗时分位数，Token 用量仅在服务返回时展示。

## 数据、安全与可靠性

- SQLite 文件建议独立为 `data/traces.db`，由 `observability` 配置控制启停、保留天数、最大 Trace 数及是否保存脱敏文本摘要。
- 初始默认 `capture_content: false`。图片、音频、Base64、完整 prompt、API Key 和原始工具参数不得写入 Trace。
- 若以后提供文本详情开关，需在写入前执行敏感字段脱敏，并在 UI 明确提示该选项会保存对话摘要。
- 设置数据保留策略，启动或低频维护时清理过期记录；SQLite 查询建立必要索引。
- 导出及查询失败只写普通运行日志，不影响 Agent 回复、模型调用或工具执行。
- 后台高频任务只记录有业务意义的周期/事件；不把摄像头帧或音频逐个保存为观测数据。

## 实施阶段

### 阶段一：路由模型

状态：已实现。

- 新增路由结果结构、规则路径、本地语义路径、置信度阈值和安全回退。
- 在 Agent 入口先路由，再决定是否取摄像头、检索记忆/知识和暴露工具。
- 将路由意图和决策依据作为请求 Trace 的首个业务 Span。

### 阶段二：OpenTelemetry 与 SQLite

状态：已实现主要业务链路埋点和 SQLite 持久化；高频摄像头空帧不逐次记 Trace。

- 配置 OpenTelemetry SDK 和本地 SQLite Span 导出/查询适配层。
- 贯穿 Agent、LLM、上下文检索、相机、检测器、工具、STT、TTS 的必要节点。
- 为生活日志及猫事件工作流建立独立 Trace。
- 处理异常状态、线程上下文传播、数据保留和脱敏。

### 阶段三：宠物窗口

状态：已实现最近 Trace 列表和嵌套步骤详情。

- 通过 `PetBridge` 增加 Trace 列表和详情查询。
- 在现有 UI 增加链路查看面板，展示节点树/时间线及关键属性。
- 监控数据不可用时界面显示状态，不影响宠物交互。

### 阶段四：验证与调优

状态：自动化验证已完成，现场路由误分样例和延迟评估待后续收集。

- 建立覆盖聊天、视觉、记忆、混合请求、工具、低置信度、模型异常和后台事件的固定请求集。
- 检查路由正确率、视觉请求漏路由率、普通对话不必要取图率、回退率、Trace 节点完整率及新增耗时。
- 根据误分样例调整示例和阈值；不以扩大分类体系作为默认修复手段。

## 验收标准

- 每个有效用户输入均有唯一 Trace；同一请求的 Span 具备正确父子关系和顺序。
- Trace 能显示路由决策，并与实际取图、检索、工具调用行为一致。
- 普通聊天不取摄像头；视觉和混合请求能够按需取图；记忆请求显示检索节点。
- 模型、工具、相机、STT 或 TTS 失败能标记对应节点，之后的回退或终止状态清楚。
- UI 可以查看最近 Trace 和节点详情，Python API 不对局域网开放。
- 路由/Trace 记录失败不会中断对话；默认数据库不含原始音视频或完整对话内容。
- 测试覆盖路由阈值与回退、Trace 关联、异常记录、SQLite 查询、保留策略和隐私默认值。

## 参考资料

- [DevSupport-AI README](https://github.com/xiaotuolu/DevSupport-AI)：意图路由、工作流节点与可观测界面概览。
- [DevSupport-AI TraceCollector](https://github.com/xiaotuolu/DevSupport-AI/blob/main/backend/app/observability/trace.py)：Trace ID、节点顺序、耗时、状态、Token 与摘要采集。
- [DevSupport-AI Trace API](https://github.com/xiaotuolu/DevSupport-AI/blob/main/backend/app/api/traces.py)：Trace 列表和详情查询。
- [OpenTelemetry Python instrumentation](https://opentelemetry.io/docs/languages/python/instrumentation/)：Python 手动埋点与上下文传播。
- [OpenTelemetry Python exporters](https://opentelemetry.io/docs/languages/python/exporters/)：SDK 导出器扩展方式。
