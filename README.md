# 边缘宠物 Agent

一个运行在本地电脑上的桌面宠物 Agent，结合语音、摄像头和大语言模型，支持日常对话、按需视觉问答、猫上桌提醒、生活日志与长期记忆。项目重点是让边缘设备上的多模态交互可配置、可观察。

## 功能

- **语音陪伴**：唤醒词、语音活动检测、语音识别、模型回复和语音合成。
- **意图路由**：区分普通对话、当前画面、记忆和知识请求；只有需要视觉信息时才读取摄像头。
- **视觉问答**：把当前摄像头帧交给视觉模型，回答画面中能确认的内容。
- **猫上桌提醒**：目标检测器发现猫后，由视觉模型复核事件并执行提醒、快照和日志记录。
- **日志与记忆**：定时生成生活日志，支持知识文件检索、向量记忆和对话摘要。
- **Agent 工具**：支持工具调用、独立视觉子 Agent，以及通过 stdio/SSE 接入 MCP 工具。
- **链路监控**：通过 OpenTelemetry 和 SQLite 记录意图路由、检索、模型、工具和后台任务；在宠物窗口查看步骤耗时、错误和模型服务返回的 Token 用量。
- **宠物窗口**：通过 PyWebView 展示宠物、摄像头画面、交互和链路监控。

项目实现状态、限制和现场验证记录见 [edge-pet-agent.md](edge-pet-agent.md)，意图路由与链路监控设计见 [docs/intent-routing-observability-plan.md](docs/intent-routing-observability-plan.md)。

## 环境要求

- Windows 10/11；当前开发与测试环境为 Python 3.12。
- 摄像头、麦克风和扬声器按使用的功能选配。
- 一个 OpenAI 兼容的聊天模型服务。默认示例使用本地 Ollama；也可以配置兼容的远程服务。
- 语音、YOLO 和 Piper 需要额外依赖及模型文件；模型权重不包含在 Git 仓库中。

## 安装

在 PowerShell 中从项目目录执行：

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
```

安装基础依赖，并按需安装硬件功能依赖：

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -r requirements-voice.txt  # 语音识别与合成
.\.venv\Scripts\python.exe -m pip install -r requirements-yolo.txt   # YOLO 检测
.\.venv\Scripts\python.exe -m pip install -r requirements-ui.txt      # PyWebView 窗口
```

`requirements-voice.txt`、`requirements-yolo.txt` 和 `requirements-ui.txt` 会一并安装基础依赖。

## 配置模型服务

复制示例配置，创建本机使用的配置文件：

```powershell
Copy-Item config/dev.example.yaml config/dev.yaml
```

`config/dev.yaml` 已加入 `.gitignore`，用于保存本机模型地址和密钥，不会被提交。远程模型服务的 API Key 请只填在本机配置中；不要把真实密钥提交到仓库。

### 本地 Ollama

安装 Ollama 后，启动服务并下载示例模型：

```powershell
$env:OLLAMA_MODELS = "D:\AI_Models"
$env:OLLAMA_HOST = "127.0.0.1:11435"
ollama serve
```

另开一个 PowerShell 窗口执行：

```powershell
$env:OLLAMA_HOST = "127.0.0.1:11435"
ollama pull qwen2.5vl:3b
ollama pull bge-m3
```

示例配置的聊天和 embedding 地址均指向本机 Ollama。若直接使用其他模型服务，请修改 `llm.provider`、对应 provider 的 `base_url`、`model` 和 API Key；embedding 可单独配置。

### 语音和猫检测模型

启用语音时，在 `config/dev.yaml` 中配置并准备对应模型：

```text
models/
  stt/sense-voice/model.int8.onnx
  stt/sense-voice/tokens.txt
  vad/silero_vad.onnx
  kws/encoder.onnx
  kws/decoder.onnx
  kws/joiner.onnx
  tts/zh_CN-huayan-medium.onnx
```

启用 YOLO 猫检测时，还需准备权重文件，例如 `models/yolo/yolov8n.pt`，并在配置中把 `detector.type` 设为 `yolo`。语音、YOLO 和 TTS 初始未开启，避免在模型文件未安装时启动失败。

## 启动

```powershell
.\.venv\Scripts\python.exe main.py --chat       # 控制台文字聊天
.\.venv\Scripts\python.exe main.py --once       # 生成一条摄像头生活日志
.\.venv\Scripts\python.exe main.py --say "你好" # 测试语音播报
.\.venv\Scripts\python.exe main.py --ui         # 打开宠物窗口
```

仓库附带的 `run.ps1` 会将 Ollama 地址设为 `127.0.0.1:11435`，并尝试启动 Ollama 服务。配置、端口或模型目录不同时，可直接运行 `main.py`，或编辑脚本适配本机环境。

启用常驻模式前，请在 `config/dev.yaml` 中设置 `voice.enabled: true`、配置语音组件，并按需启用 `watcher.triggers`。常驻模式按 `Ctrl+C` 退出。

## 配置和数据

- 示例配置：[`config/dev.example.yaml`](config/dev.example.yaml)；本机配置：`config/dev.yaml`。
- 人设与常驻世界设定：`persona`、`knowledge/world/`。
- 可检索知识文件：`knowledge/docs/`。
- 运行数据库：`data/pet.db`、`data/memory.db`、`data/knowledge.db`、`data/traces.db`。
- 事件快照：`data/snapshots/`。

`data/`、`models/`、虚拟环境和本机开发配置均由 Git 忽略。Trace 默认记录元数据和用量统计，不保存原始音频、图片或完整对话文本；Token 用量取自模型服务返回的 usage，服务未提供时不进行推算。

## 测试

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m compileall -q core workflows tests ui main.py
.\.venv\Scripts\python.exe -m pip check
```

自动化测试覆盖 Agent、意图路由、链路追踪、Token 统计、记忆、知识检索、工具、语音循环和猫事件。真实唤醒效果、真实猫上桌识别率及 RK3588/Jetson 部署仍需在目标设备上验证。
