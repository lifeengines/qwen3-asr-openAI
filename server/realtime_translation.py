"""OpenAI Realtime translation WebSocket (/v1/realtime/translations)."""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from dataclasses import dataclass, field

import numpy as np
from fastapi import WebSocket, WebSocketDisconnect

from audio_utils import SELF_HOSTED_REALTIME_SR, openai_language_to_qwen, pcm16_base64_to_float32_16k
from streaming_engine import StreamingEngine


@dataclass
class TranslationSession:
    session_id: str
    sample_rate: int = SELF_HOSTED_REALTIME_SR
    output_language: str = "English"
    input_state: object | None = None
    output_state: object | None = None
    last_input_text: str = ""
    last_output_text: str = ""
    pending_audio: list[np.ndarray] = field(default_factory=list)
    closing: bool = False


class RealtimeTranslationHandler:
    def __init__(self, engine: StreamingEngine):
        self.engine = engine

    async def _ensure_states(self, session: TranslationSession) -> None:
        if session.input_state is None:
            session.input_state = await self.engine.init_state(None)
            session.last_input_text = ""
        if session.output_state is None:
            session.output_state = await self.engine.init_state(session.output_language)
            session.last_output_text = ""

    async def _emit_deltas(self, websocket: WebSocket, session: TranslationSession) -> None:
        if session.input_state is not None:
            input_text = getattr(session.input_state, "text", "") or ""
            if input_text != session.last_input_text:
                delta = input_text[len(session.last_input_text) :]
                session.last_input_text = input_text
                if delta:
                    await self.engine.send(
                        websocket,
                        {"type": "session.input_transcript.delta", "delta": delta},
                    )

        if session.output_state is not None:
            output_text = getattr(session.output_state, "text", "") or ""
            if output_text != session.last_output_text:
                delta = output_text[len(session.last_output_text) :]
                session.last_output_text = output_text
                if delta:
                    await self.engine.send(
                        websocket,
                        {"type": "session.output_transcript.delta", "delta": delta},
                    )

    async def _reset_states(self, session: TranslationSession) -> None:
        for state in (session.input_state, session.output_state):
            if state is not None:
                try:
                    await self.engine.finish(state)
                except Exception:
                    pass
        session.input_state = None
        session.output_state = None
        session.last_input_text = ""
        session.last_output_text = ""
        session.pending_audio.clear()

    async def _process_audio(self, websocket: WebSocket, session: TranslationSession) -> None:
        if not session.pending_audio:
            return
        await self._ensure_states(session)
        async with self.engine._lock:
            while session.pending_audio:
                chunk = session.pending_audio.pop(0)
                await asyncio.to_thread(
                    self.engine.asr.streaming_transcribe, chunk, session.input_state
                )
                await asyncio.to_thread(
                    self.engine.asr.streaming_transcribe, chunk, session.output_state
                )
        await self._emit_deltas(websocket, session)

    async def handle(self, websocket: WebSocket) -> None:
        await websocket.accept()
        session = TranslationSession(session_id=f"sess_{uuid.uuid4().hex}")
        await self.engine.send(
            websocket,
            {
                "type": "session.created",
                "session": {
                    "id": session.session_id,
                    "type": "translation",
                    "created_at": int(time.time()),
                },
            },
        )

        try:
            while True:
                event = json.loads(await websocket.receive_text())
                event_type = event.get("type", "")

                if event_type == "session.update":
                    output_lang = (
                        event.get("session", {})
                        .get("audio", {})
                        .get("output", {})
                        .get("language", "en")
                    )
                    qwen_lang = openai_language_to_qwen(output_lang) or "English"
                    if qwen_lang != session.output_language:
                        session.output_language = qwen_lang
                        if session.output_state is not None:
                            try:
                                await self.engine.finish(session.output_state)
                            except Exception:
                                pass
                            session.output_state = await self.engine.init_state(session.output_language)
                            session.last_output_text = ""
                    await self.engine.send(
                        websocket,
                        {
                            "type": "session.updated",
                            "session": {
                                "id": session.session_id,
                                "type": "translation",
                                "output_language": output_lang,
                            },
                        },
                    )

                elif event_type == "session.input_audio_buffer.append":
                    audio_b64 = event.get("audio", "")
                    if not audio_b64:
                        continue
                    chunk = pcm16_base64_to_float32_16k(audio_b64, session.sample_rate)
                    session.pending_audio.append(chunk)
                    await self._process_audio(websocket, session)

                elif event_type == "session.close":
                    session.closing = True
                    await self._process_audio(websocket, session)
                    await self._reset_states(session)
                    await self.engine.send(websocket, {"type": "session.closed"})
                    break

                else:
                    await self.engine.send(
                        websocket,
                        {
                            "type": "error",
                            "error": {
                                "type": "invalid_request_error",
                                "message": f"Unsupported event type: {event_type}",
                            },
                        },
                    )

        except WebSocketDisconnect:
            if session.input_state is not None or session.output_state is not None:
                await self._reset_states(session)
