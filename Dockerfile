# OpenAI-compatible STT + realtime translation on official Qwen3-ASR image.
# https://hub.docker.com/r/qwenllm/qwen3-asr

ARG BASE_IMAGE=qwenllm/qwen3-asr:latest
FROM ${BASE_IMAGE}

ENV PYTHONUNBUFFERED=1
ENV HF_HOME=/data/huggingface
ENV ASR_MODEL=Qwen/Qwen3-ASR-1.7B
ENV REALTIME_TRANSLATE_MODEL=gpt-realtime-translate
ENV HOST=0.0.0.0
ENV PORT=8000
ENV GPU_MEMORY_UTILIZATION=0.8

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/* \
    && pip3 install -U \
    fastapi \
    uvicorn[standard] \
    python-multipart \
    websockets

WORKDIR /app
COPY server/ /app/
COPY entrypoint.sh /entrypoint.sh
RUN sed -i 's/\r$//' /entrypoint.sh && chmod +x /entrypoint.sh

EXPOSE 8000
ENTRYPOINT ["/entrypoint.sh"]
