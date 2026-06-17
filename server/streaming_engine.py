"""Shared streaming helpers for OpenAI Realtime handlers."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import numpy as np
from fastapi import WebSocket

from audio_utils import pcm16_base64_to_float32_16k


class StreamingEngine:
    def __init__(
        self,
        asr_model,
        *,
        chunk_size_sec: float,
        unfixed_chunk_num: int,
        unfixed_token_num: int,
    ):
        self.asr = asr_model
        self.chunk_size_sec = chunk_size_sec
        self.unfixed_chunk_num = unfixed_chunk_num
        self.unfixed_token_num = unfixed_token_num
        self._lock = asyncio.Lock()

    async def send(self, websocket: WebSocket, event: dict[str, Any]) -> None:
        await websocket.send_text(json.dumps(event, ensure_ascii=False))

    async def init_state(self, language: str | None = None, context: str = ""):
        async with self._lock:
            return await asyncio.to_thread(
                self.asr.init_streaming_state,
                language=language,
                context=context,
                unfixed_chunk_num=self.unfixed_chunk_num,
                unfixed_token_num=self.unfixed_token_num,
                chunk_size_sec=self.chunk_size_sec,
            )

    async def append_pcm(
        self,
        websocket: WebSocket,
        *,
        state,
        pending: list[np.ndarray],
        sample_rate: int,
        audio_b64: str,
        on_update,
    ) -> None:
        chunk = pcm16_base64_to_float32_16k(audio_b64, sample_rate)
        pending.append(chunk)
        await self.flush_pending(websocket, state=state, pending=pending, on_update=on_update)

    async def flush_pending(
        self,
        websocket: WebSocket,
        *,
        state,
        pending: list[np.ndarray],
        on_update,
    ) -> None:
        if not pending:
            return
        async with self._lock:
            while pending:
                chunk = pending.pop(0)
                await asyncio.to_thread(self.asr.streaming_transcribe, chunk, state)
            await on_update(websocket, state)

    async def finish(self, state) -> None:
        async with self._lock:
            await asyncio.to_thread(self.asr.finish_streaming_transcribe, state)
