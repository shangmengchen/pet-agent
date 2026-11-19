# 边缘宠物 Agent：需求、进度与方案

> 最后更新：2026-11-16。代码在本目录。**所有代码目前都还没有运行验证过**，见"三、当前进度"。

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
| `core/agent.py` | 拼 system prompt、短期对话、工具调用循环 | 已写 |
| `core/tts.py` | `print`（只打印）、`piper`（本地合成并播放） | 已写 |
| `core/speaker.py` | 播报队列、对话中暂停、免打扰时段 | 已写 |
| `core/app.py` | `Pet`：按配置装配所有组件，`save_snapshot`、`write_log`、`announce` | 已写 |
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
- 语音输出：`print` 和 `piper` 两种 TTS，播报排队，免打扰时段丢弃播报。

- 语音输入：麦克风读取、VAD、STT、唤醒词、摄像头画面随语音问题送入视觉模型；会话超时后，把本次对话总结成一两句写入长期记忆。
- 对话优先：会话期间定时日志暂停。猫上桌的判断不暂停，播报会进队列，聊完再播。
- 半双工：宠物说话时丢弃麦克风音频。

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


