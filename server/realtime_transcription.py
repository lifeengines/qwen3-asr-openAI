"""OpenAI Realtime transcription WebSocket (/v1/realtime)."""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field

import numpy as np
from fastapi import WebSocket, WebSocketDisconnect

from audio_utils import SELF_HOSTED_REALTIME_SR, openai_language_to_qwen
from streaming_engine import StreamingEngine


@dataclass
class TranscriptionSession:
    session_id: str
    sample_rate: int = SELF_HOSTED_REALTIME_SR
    language: str | None = None
    prompt: str = ""
    streaming_state: object | None = None
    last_text: str = ""
    pending_audio: list[np.ndarray] = field(default_factory=list)
    current_item_id: str | None = None
    last_committed_item_id: str | None = None
    turn_index: int = 0


class RealtimeTranscriptionHandler:
    def __init__(self, engine: StreamingEngine):
        self.engine = engine

    def _next_item_id(self, session: TranscriptionSession) -> str:
        session.turn_index += 1
        return f"item_{session.turn_index:03d}"

    async def _ensure_turn(self, session: TranscriptionSession) -> None:
        if session.current_item_id is not None:
            return
        session.current_item_id = self._next_item_id(session)
        session.last_text = ""
        session.streaming_state = await self.engine.init_state(
            session.language,
            context=session.prompt,
        )

    async def _emit_delta(self, websocket: WebSocket, session: TranscriptionSession) -> None:
        state = session.streaming_state
        item_id = session.current_item_id
        if state is None or not item_id:
            return
        current_text = getattr(state, "text", "") or ""
        if current_text == session.last_text:
            return
        delta = current_text[len(session.last_text) :]
        session.last_text = current_text
        if delta:
            await self.engine.send(
                websocket,
                {
                    "type": "conversation.item.input_audio_transcription.delta",
                    "item_id": item_id,
                    "content_index": 0,
                    "delta": delta,
                },
            )

    async def _send_committed(self, websocket: WebSocket, session: TranscriptionSession) -> None:
        item_id = session.current_item_id
        if not item_id:
            return
        await self.engine.send(
            websocket,
            {
                "type": "input_audio_buffer.committed",
                "item_id": item_id,
                "previous_item_id": session.last_committed_item_id or "",
            },
        )

    async def _finalize_item(self, websocket: WebSocket, session: TranscriptionSession) -> None:
        if session.streaming_state is None or not session.current_item_id:
            return

        await self.engine.finish(session.streaming_state)
        transcript = getattr(session.streaming_state, "text", "") or ""
        item_id = session.current_item_id

        await self.engine.send(
            websocket,
            {
                "type": "conversation.item.input_audio_transcription.completed",
                "item_id": item_id,
                "content_index": 0,
                "transcript": transcript,
            },
        )

        session.last_committed_item_id = item_id
        session.streaming_state = None
        session.current_item_id = None
        session.last_text = ""
        session.pending_audio.clear()

    def _apply_session_update(self, session: TranscriptionSession, payload: dict) -> None:
        audio_cfg = payload.get("audio", {}).get("input", {})
        fmt = audio_cfg.get("format", {})
        if fmt.get("rate"):
            session.sample_rate = int(fmt["rate"])

        transcription_cfg = audio_cfg.get("transcription", {})
        if isinstance(transcription_cfg, dict):
            lang = transcription_cfg.get("language")
            session.language = openai_language_to_qwen(lang if lang else None)
            session.prompt = str(transcription_cfg.get("prompt", "") or "").strip()

        # noise_reduction, turn_detection and other fields are intentionally ignored.

    async def _reset_active_turn(self, session: TranscriptionSession) -> None:
        session.pending_audio.clear()
        if session.streaming_state is not None:
            try:
                await self.engine.finish(session.streaming_state)
            except Exception:
                pass
        session.streaming_state = None
        session.current_item_id = None
        session.last_text = ""

    async def handle(self, websocket: WebSocket) -> None:
        await websocket.accept()
        session = TranscriptionSession(session_id=f"sess_{uuid.uuid4().hex}")
        await self.engine.send(
            websocket,
            {
                "type": "session.created",
                "session": {
                    "id": session.session_id,
                    "type": "transcription",
                    "created_at": int(time.time()),
                },
            },
        )

        try:
            while True:
                event = json.loads(await websocket.receive_text())
                event_type = event.get("type", "")

                if event_type == "session.update":
                    self._apply_session_update(session, event.get("session", {}))
                    await self.engine.send(
                        websocket,
                        {
                            "type": "session.updated",
                            "session": {"id": session.session_id, "type": "transcription"},
                        },
                    )

                elif event_type == "input_audio_buffer.append":
                    audio_b64 = event.get("audio", "")
                    if not audio_b64:
                        continue
                    await self._ensure_turn(session)
                    await self.engine.append_pcm(
                        websocket,
                        state=session.streaming_state,
                        pending=session.pending_audio,
                        sample_rate=session.sample_rate,
                        audio_b64=audio_b64,
                        on_update=lambda ws, _state: self._emit_delta(ws, session),
                    )

                elif event_type == "input_audio_buffer.commit":
                    if session.streaming_state is None and not session.pending_audio:
                        await self.engine.send(
                            websocket,
                            {
                                "type": "error",
                                "error": {
                                    "type": "invalid_request_error",
                                    "message": "Error committing input audio buffer: buffer too small. Expected at least 100ms of audio.",
                                },
                            },
                        )
                        continue

                    await self._ensure_turn(session)
                    await self.engine.flush_pending(
                        websocket,
                        state=session.streaming_state,
                        pending=session.pending_audio,
                        on_update=lambda ws, _state: self._emit_delta(ws, session),
                    )
                    await self._send_committed(websocket, session)
                    await self._finalize_item(websocket, session)

                elif event_type == "input_audio_buffer.clear":
                    await self._reset_active_turn(session)

                elif event_type in {"session.created", "session.updated"}:
                    continue

                # Silently ignore unknown client events for forward compatibility.

        except WebSocketDisconnect:
            if session.streaming_state is not None:
                try:
                    await self.engine.finish(session.streaming_state)
                except Exception:
                    pass
