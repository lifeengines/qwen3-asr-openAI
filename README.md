# qwen3-asr-openAI

**Qwen3-ASR OpenAI API Gateway** — 将 Qwen3-ASR 封装为 OpenAI 兼容的语音 API 网关。

仓库地址：[github.com/lifeengines/qwen3-asr-openAI](https://github.com/lifeengines/qwen3-asr-openAI)

基于 [Qwen3-ASR](https://github.com/QwenLM/Qwen3-ASR) 官方 Docker 镜像，提供 **OpenAI 兼容的 HTTP / WebSocket API**。可在本地或服务器上自建 STT（语音转文字）与实时翻译服务，替代 OpenAI Audio API，适用于 [BiBi-Keyboard](https://github.com/BryceWG/BiBi-Keyboard) 等支持 OpenAI 协议的客户端。
## 功能特性

| 能力 | 端点 | 说明 |
|------|------|------|
| 语音转文字 | `POST /v1/audio/transcriptions` | 兼容 OpenAI Whisper 接口 |
| 语音翻译 | `POST /v1/audio/translations` | 将任意语言音频翻译为英文文本 |
| 实时转写 | `WS /v1/realtime` | OpenAI Realtime Transcription 协议 |
| 实时翻译 | `WS /v1/realtime/translations` | OpenAI Realtime Translation 协议 |
| 模型列表 | `GET /v1/models` | 返回可用模型信息 |
| 健康检查 | `GET /health` | 容器健康检查与监控 |

默认模型：`Qwen/Qwen3-ASR-1.7B`（通过 vLLM 推理，首次启动自动从 Hugging Face 下载）。

## 系统要求

### 硬件

- **NVIDIA GPU**（必需）：建议显存 ≥ 8 GB（1.7B 模型）
- 内存：建议 ≥ 16 GB
- 磁盘：模型约 4–6 GB，预留 `./data` 目录空间

### 软件

- [Docker](https://docs.docker.com/get-docker/) ≥ 24.0
- [Docker Compose](https://docs.docker.com/compose/install/) v2
- [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html)（GPU 透传）

验证 GPU 是否可用：

```bash
docker run --rm --gpus all nvidia/cuda:12.0.0-base-ubuntu22.04 nvidia-smi
```

## 快速开始

### 1. 克隆仓库

```bash
git clone https://github.com/lifeengines/qwen3-asr-openAI.git
cd qwen3-asr-openAI
```

### 2. 配置环境变量

```bash
cp .env.example .env
```

编辑 `.env`，至少确认端口；如需鉴权请设置 `API_KEY`：

```env
HOST_PORT=8000
API_KEY=sk-your-secret-key
```

### 3. 启动服务

```bash
docker compose up -d --build
```

首次启动会拉取基础镜像并下载模型，**可能需要 5–15 分钟**。查看日志：

```bash
docker compose logs -f qwen3-asr
```

看到 `OpenAI-compatible STT + realtime translation API is ready` 即表示就绪。

### 4. 验证服务

```bash
curl http://localhost:8000/health
# {"status":"ok","model":"Qwen/Qwen3-ASR-1.7B"}

curl http://localhost:8000/v1/models
```

## 部署流程（生产环境）

### 架构概览

```
客户端 (BiBi-Keyboard / curl / SDK)
        │
        ▼
  Nginx / Caddy (HTTPS, 可选)
        │
        ▼
  Docker: qwen3-asr-openai (:8000)
        │
        ├── FastAPI 网关 (server/)
        └── Qwen3-ASR + vLLM (官方镜像)
                │
                ▼
          ./data/huggingface (模型缓存)
```

### 步骤一：准备服务器

1. 安装 Ubuntu 22.04+（或其他 Linux 发行版）
2. 安装 NVIDIA 驱动、`docker`、`docker compose`、`nvidia-container-toolkit`
3. 将当前用户加入 `docker` 组：`sudo usermod -aG docker $USER`

### 步骤二：部署应用

```bash
# 上传或 git clone 到服务器
git clone https://github.com/lifeengines/qwen3-asr-openAI.git /opt/qwen3-asr-openAI
cd /opt/qwen3-asr-openAI

cp .env.example .env
# 编辑 .env：设置 API_KEY、HOST_PORT 等

# 构建并后台运行
docker compose up -d --build

# 确认健康
docker compose ps
curl -s http://127.0.0.1:8000/health
```

模型权重缓存在 `./data/huggingface`，重启容器不会重复下载。

### 步骤三：配置 HTTPS 反向代理（推荐）

生产环境建议在容器前加 Nginx / Caddy，提供 TLS 并转发 WebSocket。

**Nginx 示例**（`/etc/nginx/sites-available/qwen3-asr-openAI`）：

```nginx
map $http_upgrade $connection_upgrade {
    default upgrade;
    ''      close;
}

server {
    listen 443 ssl http2;
    server_name asr.example.com;

    ssl_certificate     /path/to/fullchain.pem;
    ssl_certificate_key /path/to/privkey.pem;

    client_max_body_size 50M;

    location / {
        proxy_pass http://127.0.0.1:8000;
        proxy_http_version 1.1;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header Upgrade $http_upgrade;
        proxy_set_header Connection $connection_upgrade;
        proxy_read_timeout 3600s;
    }
}
```

WebSocket 路径 `/v1/realtime` 与 `/v1/realtime/translations` 需保持长连接，注意 `proxy_read_timeout`。

### 步骤四：启用 API 鉴权

在 `.env` 中设置：

```env
API_KEY=sk-xxxxxxxxxxxxxxxx
```

客户端请求需携带：

```
Authorization: Bearer sk-xxxxxxxxxxxxxxxx
```

`/health` 端点无需鉴权，便于负载均衡探活。

### 步骤五：防火墙与监控

```bash
# 仅开放 443（若使用反向代理）
sudo ufw allow 443/tcp

# 查看容器资源
docker stats qwen3-asr

# 查看最近日志
docker compose logs --tail=100 qwen3-asr
```

Compose 已配置 `healthcheck`（启动宽限期 180s），`docker compose ps` 中 `healthy` 表示服务正常。

## 环境变量说明

| 变量 | 默认值 | 说明 |
|------|--------|------|
| `HOST_BIND` | `0.0.0.0` | 宿主机绑定地址 |
| `HOST_PORT` | `8000` | 宿主机映射端口 |
| `CONTAINER_PORT` | `8000` | 容器内监听端口 |
| `LISTEN_HOST` | `0.0.0.0` | uvicorn 绑定地址 |
| `API_KEY` | （空） | Bearer Token；为空则关闭鉴权 |
| `ASR_MODEL` | `Qwen/Qwen3-ASR-1.7B` | Hugging Face 模型 ID 或容器内本地路径 |
| `REALTIME_TRANSLATE_MODEL` | `gpt-realtime-translate` | 实时翻译模型别名 |
| `GPU_MEMORY_UTILIZATION` | `0.8` | vLLM GPU 显存占用比例 |
| `MAX_NEW_TOKENS` | `4096` | 单次推理最大 token 数 |
| `CHUNK_SIZE_SEC` | `1.0` | 流式推理分块时长（秒） |
| `UNFIXED_CHUNK_NUM` | `4` | 流式缓冲块数 |
| `UNFIXED_TOKEN_NUM` | `5` | 流式 token 缓冲 |
| `HF_TOKEN` | （空） | Hugging Face Token（私有/限速模型时需要） |

使用本地已下载模型：

```env
ASR_MODEL=/data/Qwen3-ASR-1.7B
```

将模型目录挂载到 `./data/Qwen3-ASR-1.7B`。

## API 使用示例

### 语音转文字

```bash
curl -X POST http://localhost:8000/v1/audio/transcriptions \
  -H "Authorization: Bearer sk-your-key" \
  -F file=@audio.wav \
  -F model=Qwen/Qwen3-ASR-1.7B \
  -F language=zh \
  -F response_format=json
```

响应：

```json
{"text": "你好，世界。"}
```

### 语音翻译（译为英文）

```bash
curl -X POST http://localhost:8000/v1/audio/translations \
  -H "Authorization: Bearer sk-your-key" \
  -F file=@audio.wav \
  -F model=Qwen/Qwen3-ASR-1.7B
```

### Python SDK（OpenAI 官方库）

```python
from openai import OpenAI

client = OpenAI(
    api_key="sk-your-key",
    base_url="http://localhost:8000/v1",
)

with open("audio.wav", "rb") as f:
    result = client.audio.transcriptions.create(
        model="Qwen/Qwen3-ASR-1.7B",
        file=f,
        language="zh",
    )
print(result.text)
```

### 实时转写 WebSocket

连接：`ws://localhost:8000/v1/realtime?intent=transcription`

主要客户端事件：

| 事件 | 方向 | 说明 |
|------|------|------|
| `session.update` | 客户端 → 服务端 | 设置采样率、语言、prompt |
| `input_audio_buffer.append` | 客户端 → 服务端 | 追加 PCM16 base64 音频 |
| `input_audio_buffer.commit` | 客户端 → 服务端 | 提交当前音频块 |
| `session.created` | 服务端 → 客户端 | 会话建立 |
| `conversation.item.input_audio_transcription.delta` | 服务端 → 客户端 | 增量转写文本 |

自托管实时接口使用 **16 kHz** PCM（与 OpenAI 官方 24 kHz 不同，BiBi-Keyboard 等客户端已适配）。

## 客户端配置

### BiBi-Keyboard

在应用设置中将 OpenAI API 地址改为你的服务 URL，例如：

- HTTP：`http://192.168.1.100:8000/v1`
- HTTPS：`https://asr.example.com/v1`
- 实时 WebSocket：`ws://192.168.1.100:8000/v1/realtime`

API Key 填写 `.env` 中的 `API_KEY`（未设置则留空）。

## 项目结构

```
qwen3-asr-openAI/
├── Dockerfile              # 基于 qwenllm/qwen3-asr 的 API 网关镜像
├── docker-compose.yml      # 一键部署配置（GPU、卷、健康检查）
├── entrypoint.sh           # 容器启动脚本
├── .env.example            # 环境变量模板
├── server/
│   ├── app.py              # FastAPI 主入口
│   ├── auth.py             # Bearer API Key 鉴权
│   ├── audio_utils.py      # 音频解码、重采样、语言映射
│   ├── streaming_engine.py # 流式推理引擎封装
│   ├── realtime_transcription.py  # /v1/realtime 处理器
│   └── realtime_translation.py    # /v1/realtime/translations 处理器
└── data/                   # 模型与 Hugging Face 缓存（git 忽略）
```

## 常见问题

### 容器启动后长时间 unhealthy

- 首次下载模型较慢，等待 `start_period`（180s）内完成
- 查看日志：`docker compose logs -f qwen3-asr`
- 确认 GPU 可用：`docker exec qwen3-asr nvidia-smi`

### CUDA / GPU 相关错误

- 确认已安装 `nvidia-container-toolkit`
- 重启 Docker：`sudo systemctl restart docker`
- 检查 `docker compose` 中 `deploy.resources.reservations.devices` 配置

### 音频解码失败

- 容器内已安装 `ffmpeg`，支持 wav、mp3、m4a、ogg 等常见格式
- 确保上传文件非空且格式正确

### WebSocket 连接被拒绝（401）

- 检查 `API_KEY` 是否与客户端一致
- WebSocket 需在握手头中携带：`Authorization: Bearer <API_KEY>`

### 显存不足（OOM）

降低 GPU 占用：

```env
GPU_MEMORY_UTILIZATION=0.6
```

或换用更小批次、关闭其他 GPU 进程。

## 更新与维护

```bash
# 拉取最新代码
git pull

# 重新构建并滚动更新
docker compose up -d --build

# 停止服务
docker compose down

# 清理镜像（保留模型数据）
docker compose down --rmi local
```

## 参考链接

- [本项目仓库](https://github.com/lifeengines/qwen3-asr-openAI)
- [Qwen3-ASR 官方仓库](https://github.com/QwenLM/Qwen3-ASR)
- [Qwen3-ASR Docker Hub](https://hub.docker.com/r/qwenllm/qwen3-asr)
- [OpenAI Speech to Text API](https://platform.openai.com/docs/guides/speech-to-text)
- [OpenAI Realtime Transcription](https://platform.openai.com/docs/guides/realtime-transcription)

## 许可证

本项目 API 网关代码可自由使用。Qwen3-ASR 模型遵循其官方许可证，使用前请查阅 [Qwen3-ASR](https://github.com/QwenLM/Qwen3-ASR) 说明。
