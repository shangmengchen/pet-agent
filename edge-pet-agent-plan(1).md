# 边缘宠物 Agent — 跨平台部署方案（RK / Jetson 双路线）

> **场景**：边缘设备常驻运行带视觉的 LLM Agent，像小宠物一样陪伴，摄像头生成"生活日志"，支持全语音双向对话。
>
> **现状**：边缘设备未定，可能选 Rockchip 国产方案，也可能选 NVIDIA Jetson 系列。
>
> **策略**：**先在电脑上完成全部开发**，架构做好硬件抽象，最后再根据预算/体验锁定板子一键迁移。

---

## 一、核心架构原则

| 原则 | 说明 |
|------|------|
| **推理服务化** | LLM/VLM 以 HTTP 服务形式部署，业务代码只调 OpenAI 兼容 API |
| **配置与代码分离** | `dev.yaml` / `rk.yaml` / `jetson.yaml` 三套配置，切换只改 yaml |
| **业务 100% 可移植** | Agent / 工作流 / 存储逻辑纯 Python，跨平台零修改 |
| **外设统一接口** | OpenCV（摄像头）、PyAudio/sounddevice（音频），跨平台兼容 |

---

## 二、项目代码架构（通用）

```
pet-agent/
├── config/
│   ├── dev.yaml          # 电脑开发：Ollama 后端
│   ├── rk.yaml           # RK3588：RKLLM-server 后端
│   └── jetson.yaml       # Jetson：TensorRT-LLM / vLLM / Ollama 后端
├── core/
│   ├── llm_client.py     # OpenAI 兼容封装（后端无感）
│   ├── vision.py         # OpenCV 抓帧 + YOLO 检测
│   ├── stt.py            # Whisper 封装
│   ├── tts.py            # Piper / ChatTTS 封装
│   ├── vad.py            # silero-vad
│   ├── memory.py         # SQLite + 向量检索
│   └── agent.py          # Agent Loop（人格、工具、短期记忆）
├── workflows/
│   ├── log_loop.py       # 生活日志循环
│   ├── chat_loop.py      # 对话循环
│   └── motion_watcher.py # YOLO 事件触发
├── models/               # （部署时放模型，版本化忽略）
└── main.py               # 入口，根据 config 装配
```

**关键抽象：`llm_client.py`**

```python
# 业务代码永远这么写：
from core.llm_client import LLMClient
client = LLMClient(config)   # 后端由 config 决定
reply = client.chat_vision(image, messages)
```

无论后端是 Ollama / vLLM / TensorRT-LLM / RKLLM-server，调用方式完全一致。

---

## 三、硬件平台对比：RK vs NVIDIA Jetson

### 3.1 国产路线（Rockchip RK）

| 板型 | 内存 | NPU 算力 | 参考价 | 适合模型 |
|------|------|---------|-------|---------|
| 香橙派 5 Max 16GB | 16GB | 6 TOPS | ~1500 | 3B VLM Q4 |
| Radxa Rock 5B+ 16GB | 16GB | 6 TOPS | ~1400 | 3B VLM Q4 |
| 香橙派 5 Plus 32GB | 32GB | 6 TOPS | ~2000 | 7B VLM 勉强 |

**工具链**：RKLLM、RKNN（Rockchip 官方）
**优点**：便宜、功耗低（<15W）、国产自主、二次开发活跃
**缺点**：工具链成熟度不如 NVIDIA、新模型支持有滞后、生态社区小

### 3.2 NVIDIA Jetson 路线

| 板型 | 内存 | 算力 | 参考价 | 适合模型 |
|------|------|------|-------|---------|
| Jetson Orin Nano Super 8GB | 8GB | 67 TOPS | ~3000 | 3B VLM 流畅 |
| Jetson Orin NX 16GB | 16GB | 100 TOPS | ~5500 | 7B VLM 流畅 |
| Jetson AGX Orin 32GB | 32GB | 200 TOPS | ~1.2万 | 13B VLM 舒服 |
| Jetson AGX Orin 64GB | 64GB | 275 TOPS | ~2万 | 32B 以下任选 |

**工具链**：TensorRT-LLM、TensorRT、CUDA、cuDNN（NVIDIA 官方）
**优点**：生态成熟、推理速度快（10-30 tok/s）、新模型支持快、CUDA 开发经验完全复用
**缺点**：贵、功耗稍高（15-60W）、散热要求高、供货不稳

### 3.3 决策参考

| 诉求 | 推荐 |
|------|------|
| 预算最低 + 可以折腾 | RK3588（香橙派 5 Max 16GB） |
| 开发体验 + 快速迭代 | Jetson Orin Nano Super |
| 想跑 7B+ VLM | Jetson Orin NX 16GB |
| 想顺便学 CUDA/TensorRT | Jetson 系列 |
| 想顺便学国产 NPU | RK 系列 |
| **初学者 + 追求成功率** | **Jetson Orin Nano Super（推荐）** |
| **极致性价比** | **RK3588 香橙派 5 Max** |

---

## 四、电脑开发阶段（无边缘设备也能完成 80% 工作）

### 4.1 推理后端选择

| 你的电脑 | 推荐后端 | 命令 |
|---------|---------|------|
| 有 NVIDIA 显卡（>=6GB） | **Ollama** | `ollama pull qwen2.5vl:3b` |
| Mac M 系列 | **Ollama**（Metal 加速） | 同上 |
| 纯 CPU | **llama.cpp**（GGUF Q4） | 慢但可用，恰好模拟边缘速度 |

### 4.2 开发环境

```
Python 3.10+
├── openai            # 调用 OpenAI 兼容 API
├── opencv-python     # 摄像头
├── sounddevice       # 麦克风 / 音箱
├── pywhispercpp      # Whisper 封装
├── piper-tts         # TTS
├── silero-vad        # VAD（PyTorch）
├── ultralytics       # YOLO
├── chromadb/sqlite   # 存储
└── pyyaml            # 配置
```

### 4.3 电脑阶段能完成的事（P0 → P2 全部）

- Agent Loop 全部逻辑
- 生活日志循环
- 双向语音对话
- YOLO 事件触发
- 长期记忆与检索
- 人格 prompt 调试

**电脑上搞不定的只有两件事**：
- 真机推理速度调优（延迟、功耗）
- NPU/TensorRT 的模型转换和部署

**→ 这两件事等买了板子再做，一周内就能收尾。**

---

## 五、完整技术栈（跨平台通用）

| 模块 | 开源方案 | 电脑开发 | RK 部署 | Jetson 部署 |
|------|---------|---------|--------|------------|
| **VLM 模型** | Qwen2.5-VL-3B / MiniCPM-V 2.6 | Ollama | RKLLM 转换 | TensorRT-LLM / Ollama |
| **对话 LLM** | 同上 VLM | 同上 | 同上 | 同上 |
| **STT** | whisper.cpp / sherpa-onnx | 跨平台直装 | ARM 编译 | ARM 编译 |
| **TTS** | Piper（首选）/ ChatTTS | 跨平台 | ARM 编译 | ARM 编译 |
| **VAD** | silero-vad | 跨平台 ONNX | 同 | 同 |
| **YOLO** | YOLOv8n / YOLOv11n | Ultralytics | RKNN 转换 | TensorRT 转换 |
| **记忆** | SQLite + bge-small-zh ONNX | 跨平台 | 同 | 同 |

---

## 六、YOLO 集成（强烈推荐）

**作用**：便宜的"前哨"，替 VLM 挡掉无意义的帧。

```
摄像头 30fps 常驻
    ↓
YOLO（NPU/GPU 常驻，20-30ms/帧）
    ↓
  检测到感兴趣事件？
    ├─ 是 → 关键帧 → VLM → 日志
    └─ 否 → 丢弃

+ 定时兜底：每 1-2 小时强制环视一次
```

**性能预期**：
- RK3588 NPU：YOLOv8n 约 30-60 FPS
- Jetson Orin Nano：YOLOv8n 约 100+ FPS
- 内存占用都在几十 MB 级别

**顺带的学习价值**：YOLO 是练习量化/剪枝最好的小模型，小而完整。

---

## 七、分阶段实施计划

### P0 — 电脑 MVP（第 1 周）
- 电脑装 Ollama + Qwen2.5-VL-3B
- 代码骨架搭起来
- 摄像头 → VLM → 控制台/微信日志
- **验收：定时抓帧，生成文字日志**

### P1 — 加语音输出（第 2 周）
- 接入 Piper TTS
- 日志改成 TTS 播报
- **验收：每小时听到小宠物念日志**

### P2 — 双向对话（第 3-4 周）
- VAD + Whisper + Agent Loop
- 人格 prompt、短期记忆
- **验收：电脑上完整宠物 Agent 可用**

### P3 — 选型 + 买板子（第 5 周）
- 根据预算和体验要求选 RK / Jetson
- 到货后 1-2 天刷系统、装环境

### P4 — 迁移部署（第 6 周）
- 模型转换（RKLLM 或 TensorRT-LLM）
- 起推理服务
- 代码 git clone 过来，改一个 config
- 接外置摄像头 / 麦克风阵列 / 音箱
- 调性能、调散热
- **验收：7x24 常驻运行**

### P5 — 优化与学习（后续）
- YOLO 事件触发
- 长期记忆、向量检索
- 可选：学量化 / 剪枝 / LoRA 微调

---

## 八、学习路线（可选）

> 建议**学习线和项目线分开**，不要把宠物 Agent 当实验场。

### 推荐顺序

1. **量化**（最实用）
   - 工具：auto-gptq、autoawq、llama.cpp quantize
   - 练手：Qwen-0.5B，对比 FP16 / INT8 / INT4

2. **YOLO 全流程**（最佳练手）
   - YOLOv8n 训练 → 剪枝 → 量化 → RKNN / TensorRT 部署
   - **学完直接用在宠物 Agent 的 motion_watcher 模块**

3. **剪枝**
   - torch.nn.utils.prune 入门
   - Wanda / SparseGPT 对 LLM

4. **蒸馏**（最后学）
   - 复现 DistilBERT
   - LLM 蒸馏论文：MiniLLM

5. **并行 / CUDA 编程**（可选）
   - Jetson 用户建议学 Triton / TensorRT plugin
   - RK 用户看 RKNN 算子开发

---

## 九、迁移 Checklist

### 电脑 → RK3588
- [ ] 刷 Ubuntu / Armbian
- [ ] PC 上装 rknn-llm-toolkit
- [ ] 转换模型：Qwen2.5-VL → .rkllm
- [ ] 转换模型：YOLOv8n → .rknn
- [ ] 板子上起 rkllm-server
- [ ] git clone 项目
- [ ] 改配置：endpoint = http://localhost:xxxx/v1
- [ ] 接摄像头 / 麦克风阵列 / 音箱
- [ ] 装金属散热壳（别忘！）
- [ ] 启动 main.py

### 电脑 → Jetson
- [ ] 刷 JetPack 6.0+
- [ ] 装 jetson-containers 或 vLLM / Ollama for ARM
- [ ] 下载 / 量化模型（TensorRT-LLM 转 engine 或 GGUF）
- [ ] YOLOv8n 用 TensorRT 转 engine
- [ ] 起推理服务（vLLM / Ollama / TensorRT-LLM Triton）
- [ ] git clone 项目
- [ ] 改配置：endpoint = http://localhost:xxxx/v1
- [ ] 接摄像头 / 麦克风阵列 / 音箱
- [ ] 用 nvpmodel 和 jetson_clocks 调满性能
- [ ] 启动 main.py

---

## 十、风险与坑点

| 风险 | 规避方式 |
|------|---------|
| RKLLM 新模型支持滞后 | 选型前先查 `rknn-llm` 仓库的模型支持列表 |
| Jetson JetPack 版本依赖严格 | 严格按官方 compatibility matrix 装 |
| 3B VLM 场景理解有限 | 把"看错"写成萌点，反而加分 |
| 中文 TTS 音色有限 | Piper 速度优先 / ChatTTS 质量优先，二选一 |
| 远场拾音 | 必须用麦克风阵列（ReSpeaker 4-Mic 等） |
| RK3588 发热 | 金属散热壳 + 风扇，必备 |
| Jetson 功耗模式 | 用 nvpmodel 和 jetson_clocks 调满 |
| 电脑开发环境过胖 | 一开始就控制依赖，别用 LangChain 这种重量级 |

---

## 附录：关键资源链接

**模型 / 框架**
- Qwen2.5-VL: https://github.com/QwenLM/Qwen2.5-VL
- MiniCPM-V: https://github.com/OpenBMB/MiniCPM-V
- Ollama: https://ollama.com/

**Rockchip 工具链**
- RKNN-LLM: https://github.com/airockchip/rknn-llm
- RKNN Toolkit2: https://github.com/airockchip/rknn-toolkit2
- 香橙派 5 Max: http://www.orangepi.cn/

**NVIDIA Jetson 工具链**
- JetPack: https://developer.nvidia.com/embedded/jetpack
- TensorRT-LLM: https://github.com/NVIDIA/TensorRT-LLM
- jetson-containers: https://github.com/dusty-nv/jetson-containers
- vLLM: https://github.com/vllm-project/vllm

**语音 / 视觉**
- whisper.cpp: https://github.com/ggerganov/whisper.cpp
- sherpa-onnx: https://github.com/k2-fsa/sherpa-onnx
- Piper TTS: https://github.com/rhasspy/piper
- silero-vad: https://github.com/snakers4/silero-vad
- Ultralytics YOLO: https://github.com/ultralytics/ultralytics

**学习资源**
- auto-gptq: https://github.com/AutoGPTQ/AutoGPTQ
- autoawq: https://github.com/casper-hansen/AutoAWQ
- llm-compressor: https://github.com/vllm-project/llm-compressor
- SparseGPT: https://github.com/IST-DASLab/sparsegpt
- Wanda: https://github.com/locuslab/wanda

---

*文档生成于 2026-11-16 — 目标：一套代码，两条部署路线*