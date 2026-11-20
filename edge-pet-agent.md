# 边缘宠物 Agent：需求、进度与方案

> 最后更新：2026-11-20。代码在本目录。**所有代码目前都还没有运行验证过**，见"三、当前进度"。

## 一、需求

做一个常驻在边缘设备上的宠物 Agent：

1. **语音聊天**：在边缘设备上部署大模型，支持语音输入和语音输出，有固定性格（人设"小团子"），有记忆。
2. **猫上桌检测**：设备接一个固定摄像头，检测猫是否跳上桌子。检测到后保存图片、写日志，并用语音播报。
3. **生活日志**：每隔固定时间（目前 60 秒）用摄像头画面写一条日志，并存入长期记忆。

### 已确认的设计决定

| 事项 | 决定 |
|------|------|
| 硬件 | 未定（RK3588 或 Jetson）。先在 Windows 上开发，上板时只换配置文件 |
| 框架 | 不用 LangChain，直接用 openai SDK 调 OpenAI 兼容接口 |
| 扩展性 | 世界观/知识库、长期记忆、检测器（含自训练 YOLO 权重）、TTS 都按 `type:` 注册，在配置里切换 |
| 猫上桌判定 | YOLO 先检测到猫，再把画面交给视觉大模型回答"猫是否在桌上"（是/否）。只在"否变是"的那一刻触发一次 |
| 摄像头 | 固定不动，不需要运动检测或相机标定 |
| 定时日志 | 保持开启 |
| 唤醒方式 | 唤醒词（喊宠物名字才开始听） |
| 播报内容 | 配置里写几句固定提示语，随机选一句 |
| 播报时机 | 对话中排队，聊完再播；免打扰时段（默认 23:00-07:00）只记录不出声 |

## 二、整体架构

```
摄像头 ──> YOLO（便宜的前哨）──检测到猫──> 视觉大模型判断"猫在桌上吗"
                                              │ 否变是
                                              ├─> 语音播报（Speaker 队列）
                                              ├─> 保存快照 data/snapshots/
                                              └─> 大模型按人设写日志 ─> SQLite + 长期记忆

麦克风 ──> 唤醒词 ──> VAD 切句 ──> STT ──> Agent（人设 + 世界观 + 记忆）──> TTS ──> 扬声器
```

所有大模型调用都走 `core/llm_client.py` 的 OpenAI 兼容接口。电脑上后端是 Ollama，板子上换成 RKLLM-server、vLLM 或 TensorRT-LLM，业务代码不变。

### 目录与职责

| 路径 | 职责 | 状态 |
|------|------|------|
| `core/registry.py` | `@register(kind, name)`、`create(kind, cfg)`、`load_plugins` | 已写 |
| `core/base.py` | `Detector`、`ContextProvider`、`Memory`、`TTS`、`Tool` 基类 | 已写 |
| `core/llm_client.py` | `complete`、`chat`、`chat_vision`、`embed` | 已写 |
| `core/vision.py` | 摄像头抓帧、JPEG 编码 | 已写 |
| `core/detectors.py` | `none`、`yolo`（可填自己的权重） | 已写 |
| `core/knowledge.py` | `files`：`always_dir` 整段注入世界观，`docs_dir` 切块后按相似度检索 | 已写 |
| `core/memory.py`、`core/vectorstore.py` | 日志表和长期记忆（SQLite + numpy 余弦相似度，向量来自 bge-m3） | 已写 |
| `core/agent.py` | 拼 system prompt、短期对话、Reactor 多轮推理循环、MCP 工具展开 | 已写 |
| `core/tts.py` | `print`（只打印）、`piper`（本地合成并播放）、`cosyvoice`（高质量本地 TTS） | 已写 |
| `core/speaker.py` | 播报队列、对话中暂停、免打扰时段 | 已写 |
| `core/app.py` | `Pet`：按配置装配所有组件，`save_snapshot`、`write_log`、`announce` | 已写 |
| `core/mcp.py` | MCP 工具客户端：stdio / SSE 两种传输，动态加载工具列表 | 已写 |
| `core/vision_agent.py` | 视觉子 Agent 和 `VisionAgentTool`：独立 Reactor 循环，主 Agent 通过 tool call 调用 | 已写 |
| `core/tools.py` | `get_time`、`look`（YOLO + VLM 单次查看） | 已写 |
| `workflows/log_loop.py` | 定时日志 | 已写 |
| `workflows/motion_watcher.py` | YOLO 触发、大模型判断、播报、存图、写日志 | 已写 |
| `main.py` | 入口，参数 `--once`、`--chat`、`--say` | 已写 |
| `config/dev.yaml` | 电脑开发配置 | 已写 |
| `core/audio.py` | 麦克风读取（sounddevice，16 kHz 单声道） | 已写 |
| `core/stt.py` | `sherpa_sensevoice`：语音转文字 | 已写 |
| `core/wakeword.py` | `sherpa_kws`（唤醒词）、`always`（调试用，永远视为已唤醒） | 已写 |
| `core/vad.py` | `Segmenter`：silero-vad 切句 | 已写 |
| `workflows/voice_loop.py` | 语音对话主循环：唤醒、切句、转写、回复、播放、超时、对话摘要写入长期记忆 | 已写 |
| `config/rk.yaml`、`config/jetson.yaml` | 板子配置 | 未写 |

## 三、当前进度

**Windows 开发环境和电脑端主链路已完成验证。** Python 3.12 虚拟环境、基础/YOLO/语音依赖、Ollama 模型以及语音和视觉模型均已安装。本机 Ollama 0.40.16 由 `run.ps1` 按配置运行在 `127.0.0.1:11435`。

### 本轮验证（2026-11-20）
- `python -m unittest discover -s tests -v`：11 项通过，覆盖情绪状态、Agent 上下文/摘要/工具/图像对话、知识与向量存储、定时日志、检测边沿触发、播报队列和语音会话流程。
- `compileall`、`pip check`、`git diff --check`：通过，无依赖冲突。
- Ollama OpenAI 兼容接口已用 `qwen2.5vl:3b` 和 `bge-m3` 验证；`--once` 成功读取真实摄像头帧、生成中文视觉日志，并写入 SQLite 日志与长期记忆。
- 默认配置的 `--chat` 文字对话通过；世界观/知识库建立 1 个向量索引块，记忆数据库写入成功。
- CPU 版 PyTorch、Ultralytics、OpenCV、sounddevice、sherpa-onnx 2.0.1、Piper TTS 均可导入；SenseVoice、VAD、KWS 接口与代码调用相符。
- 中文语音链已用 Piper 合成样例端到端验证：KWS 唤醒、VAD 切句、SenseVoice 转写、Agent 回复、Piper 播报均通过。每轮语音提问现在都会附加一帧当前摄像头画面；默认麦克风能采集音频块。本轮未用真人讲话评估准确率。单独说“小团子”过短时有漏检，“小团子，你好”可触发。
- YOLOv8n 已在真实摄像头帧上完成 CPU 推理；当前帧无检测目标。猫上桌判断为“是”时的播报、快照和日志分支已用模拟检测结果验证。
- Piper `--say` 实际合成和播放通过。修复了 Windows 下中文通过 stdin 传给 Piper 产生编码异常的问题。
- `--once` 现会在生成日志失败时返回非零状态，避免将失败报告为成功。

### 已写好的功能
- 文字对话：人设、世界观、知识库检索、长期记忆、短期记忆。
- 定时日志：每 60 秒抓一帧，大模型按人设写一两句，存日志表和长期记忆。
- 猫上桌流水线（当前已启用）：YOLO 检测到猫 -> 每 10 秒最多问一次大模型 -> 回答"是"且上一次不是"是" -> 播报、存图、写日志，冷却 120 秒。
- 语音输出：`print`、`piper`、`cosyvoice` 三种 TTS，播报排队，免打扰时段丢弃播报。

- 语音输入：麦克风读取、VAD、STT、唤醒词、摄像头画面随语音问题送入视觉模型；会话超时后，把本次对话总结成一两句写入长期记忆。
- 对话优先：会话期间定时日志暂停。猫上桌的判断不暂停，播报会进队列，聊完再播。
- 半双工：宠物说话时丢弃麦克风音频。
- 情绪系统：7 种情绪（开心/兴奋/好奇/平静/无聊/撒娇/困），聊天后自然过渡，长时间空闲向低能量漂移，可外部设置。
- 可配置性格：`persona` 新增 `traits`、`speaking_style`、`relationship_title`，动态拼入 system prompt。
- 对话摘要：每 N 轮自动让模型以宠物视角把对话要点写进长期记忆。
- Reactor 多轮推理：Agent 内部 tool-calling 循环支持最多 `max_reactor_rounds` 轮，模型自主决定是否继续调用工具，直到无工具调用为止。
- 主动视觉工具（`look`）：模型在对话中自主决定是否查看摄像头，调用 YOLO 检测后把结果和图像一并交给 VLM 回答。
- 视觉子 Agent（`vision_agent`）：独立的视觉推理 Agent，有自己的 Reactor 循环和视觉专属系统提示，主 Agent 通过 tool call 调用；适合多步视觉任务。
- MCP 工具支持：通过 `mcp_server` 接入任意 MCP 兼容工具，支持 stdio（子进程）和 SSE（HTTP）两种传输模式，启动时动态加载工具列表。

### 还没做
- 用真人语音评估 KWS 唤醒词的误触发和漏检率，并按房间噪声调整阈值。
- `rk.yaml`、`jetson.yaml`，以及模型转换和部署。

### 已知问题
- 3B 视觉模型可能误判"猫在桌上"，需要用真实画面调判断提示词。
- 快照没有清理策略，日志表里也没有记录快照路径，目前只能靠时间戳对应。
- 当前使用 `models/yolo/yolov8n.pt` 做猫检测，视觉模型复核猫是否在桌面上；现场误报率仍需观察。
- 调试配置的免打扰时段已关闭（`quiet_hours: null`），方便验证事件播报；正式常驻时可按需恢复。
- `piper` 的调用按命令行用法写成，装好后可能要按实际版本调整。
- 唤醒词模型的关键词文件（`keywords_file`）必须先用 sherpa-onnx 的工具把中文转成拼音 token，这一步没有自动化。
- `wakeword: always` 在会话超时后会立刻重新开始会话，所以排队的播报基本放不出来。它只适合调试语音识别。
- 对话摘要依赖 `pet.llm.chat` 和长期记忆；没有配置记忆组件时会跳过。
- MCP stdio 模式假设 server 进程在握手阶段内启动完成（默认超时 30 秒）；慢启动的 server（如首次 `npx` 下载）可能需要调大 `timeout`。
- `vision_agent` 工具里的 `VisionAgent` 是懒加载（第一次调用时创建），第一次对话涉及视觉任务时会有额外延迟。
- Reactor 循环的 `[reactor]` 日志打印在终端，日志量较大时建议用 `--chat` 模式单独测试。

## 八、技术细节（2026-11-20 新增）

本节记录 2026-11-20 新增功能的技术实现，供后续维护参考。

### 1. 情绪系统与可配置性格（`core/agent.py`）

**MoodState（情绪状态机）**

7 种情绪：`开心 / 兴奋 / 好奇 / 平静 / 无聊 / 撒娇 / 困`，每种带 `energy` 权重（0.1–1.0）和自然语言描述。两张转移表驱动情绪变化：

- `_AFTER_CHAT`：每次聊天后调用 `after_interaction()`，情绪向活跃方向过渡（如 `无聊 → 开心`）。
- `_IDLE_DRIFT`：每 30 分钟无互动调用 `idle_drift()`，向低能量方向漂移（如 `兴奋 → 开心 → 平静 → 无聊 → 困`），最多漂 3 档。

外部组件（如 `motion_watcher`）可调用 `agent.set_mood("兴奋")` 直接设置情绪。

**PersonaConfig（性格配置）**

从 `config/dev.yaml` 的 `persona` 块读取。除原有 `name` / `system_prompt` / `log_prompt` 外，新增三个可选字段：

| 字段 | 作用 |
|------|------|
| `traits` | 性格词列表，如 `[活泼, 好奇, 有点腹黑]`，拼入 system prompt |
| `speaking_style` | 语气风格，如 `喜欢用省略号，偶尔撒娇`，拼入 system prompt |
| `relationship_title` | 称呼主人的词，默认"主人" |

每次 `chat()` 调用前，`PersonaConfig.render(mood)` 动态拼出完整 system prompt，包含基础人设、性格特征、当前情绪描述。情绪描述不直接写给模型（如"你现在兴奋"），而是以自然语言描述行为状态（如"心情很好，活蹦乱跳的，请让这种情绪自然地体现在回复里"）。

**对话摘要写入长期记忆**

`Agent` 新增 `summarize_every` 参数（默认 10 轮）。每 N 轮 `chat()` 调用后，自动把 `history` 里的对话文本发给 LLM，让它以宠物第一人称写 2–3 句摘要，写入 `VectorMemory`。下次对话涉及相关话题时，摘要会被语义检索召回注入 system prompt，实现跨重启的"长期记忆"。

---

### 2. Reactor 多轮推理（`core/agent.py`）

原有 `_run()` 是单次 tool-calling 循环（最多 `max_tool_rounds` 轮）。新版重写为完整的 **ReAct（Reason + Act）** 模式：

```
用户输入
  └─→ build_system + 对话历史
      └─→ LLM: 返回 tool_calls 或最终回复
          ├─ 有 tool_calls → 执行所有工具 → 追加 tool results → 继续下一轮
          └─ 无 tool_calls → 返回给用户（最终回复）
              （超出 max_reactor_rounds 轮 → llm.chat 收尾）
```

关键设计：

- **模型自主决定何时停止**：只要模型返回的消息没有 `tool_calls`，就认为推理完成，不强制跑满轮次。
- **轮次上限**：`max_reactor_rounds`（默认 8），防止工具调用链无限循环。超出后调用一次无工具的 `llm.chat` 让模型基于已有上下文做最终总结。
- **工具为空时短路**：没有任何工具时直接走 `llm.chat`，避免无意义的完整循环。
- **调试日志**：每轮工具调用打印 `[reactor] round=N tool=X -> 结果前80字符`，便于追踪推理链路。

新增 `max_reactor_rounds` 参数通过 `app.py` 从 `agent.max_reactor_rounds` 配置读取，默认 8。

---

### 3. MCP 工具支持（`core/mcp.py`）

MCP（Model Context Protocol）是 Anthropic 推出的开放工具协议，允许 LLM 通过标准接口调用外部工具服务。接入后可扩展 Filesystem、Web Search、Database、Calendar 等数百个现成 server，无需修改业务代码。

**两种传输模式**

| 模式 | 实现类 | 适用场景 |
|------|------|------|
| stdio | `_StdioTransport` | 本地子进程，如 `npx @modelcontextprotocol/server-filesystem` |
| SSE | `_SSETransport` | 远端 HTTP 服务，如云端 MCP server |

**初始化流程**

1. 启动传输层（subprocess 或 HTTP client）
2. 发送 `initialize` 握手（声明 `protocolVersion: 2024-11-05`）
3. 调用 `tools/list` 获取该 server 暴露的所有工具定义
4. 每个工具包装成 `_MCPToolWrapper`（实现 `Tool.schema()` 和 `Tool.run()`）
5. 注册进 `MCPServer.tools` 列表

**在 Agent 中展开**

`MCPServer` 本身不是单个 `Tool`，而是工具工厂。`Agent.__init__` 识别到 `MCPServer` 实例时，自动把它展开为多个 `_MCPToolWrapper` 加入 `self.tools`，对 Reactor 循环透明。

**工具调用协议**

```
_MCPToolWrapper.run(**kwargs)
  → transport.call("tools/call", {"name": self.name, "arguments": kwargs})
  → 解析 result.content[].text 拼成字符串返回
```

**配置示例**（`config/dev.yaml`）

```yaml
agent:
  tools:
    - type: mcp_server
      name: filesystem
      command: ["npx", "-y", "@modelcontextprotocol/server-filesystem", "/tmp"]
    - type: mcp_server
      name: brave_search
      url: http://localhost:3001/sse
      headers:
        Authorization: "Bearer <token>"
```

---

### 4. 视觉子 Agent（`core/vision_agent.py`）

**设计动机**

主 Agent 的 `observe()` 方法是单次 VLM 调用，适合"描述画面"这类简单任务。对于需要多步推理的视觉任务（如"追踪猫在桌上待了多久"、"对比两帧画面的变化"、"反复拍直到看清楚"），需要独立的推理循环。

**VisionAgent**

独立的视觉推理 agent，不带宠物人设，专注客观分析：

- 系统提示：强调"只描述真实观察到的内容，不推测画面外的事"，不用宠物语气。
- 唯一工具：`snapshot(question?)`，每次调用拍一帧，先跑 YOLO 检测，再把检测结果 + 图像 + 问题发给 VLM，返回分析文本。
- Reactor 循环：最多 `max_rounds`（默认 4）轮，模型可以多次调用 `snapshot` 才给出最终结论。

**VisionAgentTool（主 Agent 的入口）**

注册为 `type: vision_agent`，主 Agent 通过 tool calling 调用：

```
主 Agent Reactor 循环
  └─→ tool_call: vision_agent(task="判断桌上有没有猫")
      └─→ VisionAgent.run(task)
          └─→ 子 Reactor 循环（最多4轮）
              └─→ snapshot() → YOLO + VLM（无人设）
              └─→ 返回分析结果
  └─→ 主 Agent 拿到结果，组织成宠物语气回复
```

**两个 Agent 的职责对比**

| 维度 | 主 Agent | 视觉子 Agent |
|------|------|------|
| 人设 | 有（小团子，可配置性格） | 无（客观分析） |
| 触发 | 用户语音/文字 | 主 Agent tool call |
| 写记忆 | ✅ 对话摘要写入 VectorMemory | ❌ 结果交给主 Agent |
| Reactor | 最多 `max_reactor_rounds`（默认 8）| 最多 `max_rounds`（默认 4）|
| 检测器 | 全局 `detector` 配置 | 独立 `detector` 配置（可与全局不同） |

**与现有流水线的关系**

- `motion_watcher` 的 `_judge()` 仍然直接调用 `llm.chat_vision()`（单次、无人设），不走视觉子 Agent，适合"是/否"判断场景。
- 对话中的 `look` 工具也是单次调用，适合即时查看。
- `vision_agent` 适合主 Agent 在对话中发起的复杂多步视觉任务。

---

### 5. TTS 自然度改进（`core/tts.py`）

**PiperTTS 新增韵律参数**

| 参数 | 默认值 | 作用 |
|------|------|------|
| `length_scale` | 1.05 | 语速（<1 更快，>1 更慢），略慢可增加停顿感 |
| `noise_scale` | 0.667 | 语调起伏量，越大音调变化越丰富 |
| `noise_w` | 0.8 | 音素时长随机性，模拟自然的节奏不均匀感 |
| `sentence_pause` | 0.12 | 句末静音时长（秒），模拟说完一句话的气口 |

**新增 CosyVoiceTTS**

[CosyVoice2](https://github.com/FunAudioLLM/CosyVoice) 是阿里开源的高质量 TTS 模型，本地运行，韵律自然度远高于 Piper。接入方式是 HTTP 客户端调用本地 FastAPI 服务：

```
本地启动 CosyVoice2 服务（python runtime/python/fastapi/server.py --port 50000）
↓
CosyVoiceTTS.speak(text)
  → POST /inference_sft（预置音色）
  → 或 POST /inference_zero_shot（零样本克隆，提供参考音频）
  → 解析返回的 WAV 字节流
  → sounddevice 播放
```

零样本克隆功能（`ref_audio` + `ref_text` 配置）可提供一段目标声音的音频，让合成结果的音色、语调接近参考录音，是实现"带口音"声音的本地可行方案。

**口语化说话风格（`knowledge/world/world.md`）**

在世界观文件里加入说话习惯描述，让 LLM 输出短句和口语语气词（嗯/哎/呀/呢/嘛），配合 TTS 的韵律参数，共同改善听感。这是"更像人"的关键：TTS 的参数只影响韵律，真正的节奏感来自模型输出里有没有自然停顿点（语气词、短句）。

## 四、实施计划

| 步骤 | 内容 | 验收 |
|------|------|------|
| 0 | 在 Windows 上跑通现有代码 | `python main.py --once` 写出一条日志；`--chat` 能带人设和记忆回复 |
| 1 | 播报链路（代码已写） | `--say` 出声；猫上桌时终端出现"判断: 是"，`data/snapshots/` 有图，听到播报，日志表多一条 |
| 2 | 语音输入：`audio` + `stt`（代码已写） | 用 `wakeword: always` 验证麦克风和识别效果 |
| 3 | 唤醒词 + VAD + 会话超时 + 播报排队，完整 `voice_loop`（代码已写） | 喊唤醒词能对话；对话中触发猫上桌，播报在聊完后才出声 |
| 4 | 对话摘要写入长期记忆（代码已写），调人设和知识库 | 重启后问以前聊过的事，宠物能回忆 |
| 5 | 选板子、模型转换、写 `rk.yaml` 或 `jetson.yaml` | 7x24 常驻运行 |

### 语音输入的技术选择
- STT：sherpa-onnx 的 SenseVoice 或 paraformer 中文模型，ARM 上有现成包。
- 唤醒词：sherpa-onnx 的 KeywordSpotter，支持自定义中文唤醒词。
- VAD：sherpa-onnx 自带的 silero-vad，不单独引入依赖。
- 半双工：宠物说话时暂停麦克风读取，避免听到自己。扬声器离麦克风很近时，上板阶段可能还要加回声消除。

## 五、怎么运行（第 0、1 步）

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements-yolo.txt        # 需要 YOLO 时；只文字对话装 requirements.txt 即可
ollama pull qwen2.5vl:3b
ollama pull bge-m3                           # Ollama 必须先启动，知识库启动时会做向量化

python main.py --chat                        # 文字对话
python main.py --once                        # 抓一帧写一条日志
python main.py --say "测试播报"               # 测试 TTS
python main.py                               # 常驻：定时日志 + 猫上桌监视
```

启用猫上桌检测，在 `config/dev.yaml` 里做两处修改：

1. `detector` 改成 `type: yolo`（权重默认 `yolov8n.pt`，COCO 里已有 `cat` 类，自训练权重只需改 `weights`）。
2. 取消 `watcher.triggers` 里"猫上桌"示例的注释，按需修改 `judge`、`say`、冷却时间。

启用真实发声：装 `requirements-voice.txt`，下载 piper 的中文声音模型，把 `voice.tts` 改成 `type: piper` 并填 `model` 路径。

### 启用语音对话

1. `pip install -r requirements-voice.txt`（含 `sounddevice`、`sherpa-onnx`、`piper-tts`）。
2. 下载模型，放到 `models/` 下，路径与 `config/dev.yaml` 里 `voice` 段的注释一致：
   - STT：sherpa-onnx 的 SenseVoice 中文模型（`model.int8.onnx` 和 `tokens.txt`）。
   - VAD：`silero_vad.onnx`。
   - 唤醒词：sherpa-onnx 的中文 KWS 模型（encoder、decoder、joiner、tokens），并按官方工具把唤醒词转成拼音 token，写入 `keywords_file`。
   - TTS：piper 的中文声音模型。
3. 在 `config/dev.yaml` 的 `voice` 段取消 `stt`、`vad`、`wakeword` 的注释，`tts` 改成 `piper`，`enabled` 改成 `true`。
4. 先把 `wakeword` 临时设为 `type: always`，确认麦克风、识别、回复、播放整条链路通，再换成 `sherpa_kws`。
5. `python main.py` 启动。测试播报时记得避开 `quiet_hours`。

## 六、硬件与迁移

硬件选型、价格和迁移清单沿用原文档 [edge-pet-agent-plan(1).md](edge-pet-agent-plan(1).md) 的第三、九章，此处只保留结论：

- 预算最低、愿意折腾：RK3588（香橙派 5 Max 16GB），3B VLM 4-bit，功耗低于 15W，必须加金属散热壳和风扇。
- 开发体验优先、想跑更大模型：Jetson Orin Nano Super 或 Orin NX。
- 远场语音必须用麦克风阵列（如 ReSpeaker 4-Mic）。
- 迁移步骤：模型转换（RKLLM/RKNN 或 TensorRT）、起推理服务、改 yaml 里的 `llm.base_url` 和检测器插件、接外设。业务代码不改。
- 板子上的 YOLO 要写成检测器插件（`plugins:` 里列出模块，用 `@register("detector", "rknn")` 注册）。

## 七、风险

| 风险 | 应对 |
|------|------|
| 3B 视觉模型误判猫在桌上 | 用真实画面调 `judge` 提示词；不行就换更大的模型，或让 YOLO 先限定桌子区域再判断 |
| 对话、定时日志、猫上桌判断共用一个大模型，请求排队 | 会话期间已跳过定时日志；猫上桌判断仍会占用模型，对话回复可能变慢，实测后再决定要不要加锁 |
| 中文唤醒词效果不稳 | 换一个更长、音节更清楚的名字 |
| 快照占满磁盘 | 后续加按天数或数量清理 |
| RKLLM 对新模型支持滞后、JetPack 版本依赖严格 | 选型前查官方支持列表和兼容矩阵 |
| 真实唤醒词误触发率、猫上桌识别准确率尚未用真实场景评估 | 后续用不同距离、噪声和猫活动画面做现场测试 |


