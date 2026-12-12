# 边缘宠物 Agent：实现与状态

> 更新日期：2026-12-07。本文记录当前代码和开发配置的实际状态；使用步骤见 [README.md](README.md)。

## 项目目标

在 Windows 开发机上运行一个带语音交互、摄像头观察、猫上桌提醒、生活日志和长期记忆的桌面宠物。硬件目标暂未选定，RK3588/Jetson 部署尚未实现。

## 当前实现

- **模型接口**：通过 OpenAI 兼容客户端调用 Ollama；开发配置使用 `qwen2.5vl:3b` 做文字/视觉对话，`bge-m3` 生成检索向量。
- **语音对话**：麦克风 16 kHz 音频 -> Sherpa KWS 唤醒 -> Silero VAD 切句 -> SenseVoice 转写 -> Agent -> Piper 合成与播放。默认唤醒词为“小团子”，20 秒无新语音后结束会话并尝试写入摘要。
- **意图路由**：明确的画面、记忆、知识和已配置工具请求按需分流；模糊代词请求可使用本地 embedding 做语义兜底，低置信度/低分差时回退到普通对话。普通聊天不读取摄像头。
- **语音视觉问答**：仅路由为视觉或混合意图时读取当前摄像头帧并交给视觉模型。系统提示要求画面细节不清楚时说明看不清；多模态轮次不把旧助手回答当成视觉证据。
- **猫上桌提醒**：YOLOv8n 只检测 `cat`；检测到猫后，最多每 10 秒调用视觉模型复核一次。确认猫在桌面上且状态从“否”变“是”时，播报一条提示、保存快照、生成事件日志，并启动 120 秒冷却。
- **定时生活日志**：每 60 秒从摄像头取帧，让视觉模型按人设生成描述，并写入 SQLite 日志与长期记忆。语音会话期间暂停定时日志。
- **上下文和记忆**：`knowledge/world/` 内容始终注入人设上下文；`knowledge/docs/` 建立分块向量索引并按查询检索；对话和观察摘要写入长期向量记忆。
- **Agent 工具**：支持多轮 Reactor 推理、主动 `look` 摄像头工具、独立视觉子 Agent，以及通过 stdio/SSE 加载 MCP 工具。
- **语音输出**：支持 `print`、Piper 和 CosyVoice；播报队列会在对话期间暂停，免打扰时段丢弃播报。
- **宠物窗口**：`--ui` 通过 PyWebView 打开 `ui/cat.html`，支持前端对话及 Agent 播报推送。
- **链路监控**：OpenTelemetry Trace/Span 导出到 `data/traces.db`；覆盖语音/文字输入、路由、上下文检索、模型、工具、视觉、TTS 和有业务意义的后台事件。UI 可查看最近链路、嵌套步骤，以及模型服务返回的输入/输出/总 Token（含 embedding）；不提供价格估算。默认不保存完整对话、音频或图片。

## 当前开发配置

配置文件是 `config/dev.yaml`，路径均相对项目目录解析。

- `detector.type: yolo`，权重为 `models/yolo/yolov8n.pt`，只检测猫。
- `watcher.triggers` 已配置“猫上桌”事件。
- `voice.enabled: true`，使用 Piper、Sherpa SenseVoice、Silero VAD 和 Sherpa KWS。
- `voice.quiet_hours: null`，调试时不屏蔽事件播报。
- 摄像头默认索引为 0，分辨率 640x480；麦克风使用系统默认设备。

## 模块职责

| 文件/目录 | 职责 |
|---|---|
| `main.py` | 命令入口、后台任务和 PyWebView 窗口 |
| `core/app.py` | 按 YAML 装配 Pet、模型、记忆、摄像头和播报组件 |
| `core/agent.py` | 人设、情绪、对话历史、工具调用、图像对话和摘要 |
| `core/intent.py`、`core/observability.py` | 多能力意图路由、OpenTelemetry 埋点、本地 SQLite Trace 导出与查询 |
| `core/mcp.py` | MCP 工具客户端，支持 stdio 和 SSE |
| `core/vision_agent.py` | 独立视觉推理 Agent 和主 Agent 工具入口 |
| `core/tools.py` | `get_time`、`look` 摄像头工具 |
| `core/tts.py`、`core/speaker.py` | Print/Piper/CosyVoice TTS、播报队列和 UI 播报事件 |
| `core/vision.py`、`core/detectors.py` | 摄像头取帧、JPEG 编码和 YOLO 检测 |
| `core/knowledge.py`、`core/memory.py`、`core/vectorstore.py` | 文件知识、生活日志、长期记忆和 SQLite 向量检索 |
| `workflows/` | 语音对话、事件监控和定时日志循环 |
| `ui/cat.html`、`ui/assets/` | PyWebView 宠物前端 |
| `tests/test_functional.py` | Agent、记忆、知识、日志、事件、播报和语音循环功能测试 |

## 验证记录

- Windows / Python 3.12 虚拟环境下，`python -m unittest discover -s tests -v`：29 项通过（含意图路由、Trace 父子关系、Token 汇总、隐私脱敏和按需读帧）。
- `compileall`、`pip check` 和 `git diff --check` 通过。
- 已实测 Ollama 对话与 embedding、`--once` 摄像头日志、`--chat`、Piper `--say`、SenseVoice、合成语音经 VAD/KWS、YOLO 摄像头帧推理。
- YOLO 有成功加载和推理，但当前测试画面没有猫；猫上桌事件路径使用模拟检测做过测试，真实猫场景的命中率尚未评估。

## 尚未实现或需要现场评估

- RK3588/Jetson 的设备配置、模型转换、加速推理和部署。
- 真人语音和不同噪声环境下，唤醒词的误触发率、漏检率及阈值调优。
- 真实猫上桌画面中的 YOLO/VLM 准确率。当前视觉模型为 3B，仍可能误判。
- 快照保留/清理策略；快照文件路径目前只在事件终端日志输出，没有写入数据库。
- YOLO 监控、语音回答和定时日志共享同一个视觉模型服务；高负载时请求可能排队。

硬件选型与迁移思路保留在 [edge-pet-agent-plan(1).md](edge-pet-agent-plan(1).md)。

意图路由与可观测链路的实施设计见 [docs/intent-routing-observability-plan.md](docs/intent-routing-observability-plan.md)。
