"""OpenAI-compatible speech-to-text and realtime translation API for Qwen3-ASR."""

from __future__ import annotations

import asyncio
import os
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile, WebSocket
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse

from audio_utils import load_audio_bytes, openai_language_to_qwen, resample_to_16k
from auth import is_auth_enabled, verify_http_request, verify_websocket
from realtime_transcription import RealtimeTranscriptionHandler
from realtime_translation import RealtimeTranslationHandler
from streaming_engine import StreamingEngine

DEFAULT_MODEL = os.getenv("ASR_MODEL", "Qwen/Qwen3-ASR-1.7B")
REALTIME_TRANSLATE_MODEL = os.getenv("REALTIME_TRANSLATE_MODEL", "gpt-realtime-translate")
SUPPORTED_MODELS = {
    DEFAULT_MODEL.lower(),
    "qwen-asr-1.7b",
    "qwen3-asr-1.7b",
    "qwen/qwen3-asr-1.7b",
    REALTIME_TRANSLATE_MODEL.lower(),
    "whisper-1",
    "gpt-4o-mini-transcribe",
    "gpt-4o-transcribe",
    "gpt-4o-transcribe-diarize",
}
GPU_MEMORY_UTILIZATION = float(os.getenv("GPU_MEMORY_UTILIZATION", "0.8"))
MAX_NEW_TOKENS = int(os.getenv("MAX_NEW_TOKENS", "4096"))
CHUNK_SIZE_SEC = float(os.getenv("CHUNK_SIZE_SEC", "1.0"))
UNFIXED_CHUNK_NUM = int(os.getenv("UNFIXED_CHUNK_NUM", "4"))
UNFIXED_TOKEN_NUM = int(os.getenv("UNFIXED_TOKEN_NUM", "5"))
HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", "8000"))

asr_model = None
streaming_engine: StreamingEngine | None = None
transcription_handler: RealtimeTranscriptionHandler | None = None
translation_handler: RealtimeTranslationHandler | None = None
inference_lock = asyncio.Lock()


def normalize_model_name(model: str | None) -> str:
    if not model or model.lower() in SUPPORTED_MODELS:
        return DEFAULT_MODEL
    raise HTTPException(
        status_code=400,
        detail=(
            f"Unsupported model '{model}'. Supported: {DEFAULT_MODEL}, "
            f"{REALTIME_TRANSLATE_MODEL}, qwen-asr-1.7b, whisper-1"
        ),
    )


def model_cards() -> list[dict[str, Any]]:
    now = int(time.time())
    return [
        {
            "id": DEFAULT_MODEL,
            "object": "model",
            "created": now,
            "owned_by": "qwen",
        },
        {
            "id": REALTIME_TRANSLATE_MODEL,
            "object": "model",
            "created": now,
            "owned_by": "qwen",
        },
    ]


@asynccontextmanager
async def lifespan(_: FastAPI):
    global asr_model, streaming_engine, transcription_handler, translation_handler

    from qwen_asr import Qwen3ASRModel

    print(f"Loading Qwen3-ASR model: {DEFAULT_MODEL}")
    asr_model = Qwen3ASRModel.LLM(
        model=DEFAULT_MODEL,
        gpu_memory_utilization=GPU_MEMORY_UTILIZATION,
        max_new_tokens=MAX_NEW_TOKENS,
        max_inference_batch_size=8,
    )
    streaming_engine = StreamingEngine(
        asr_model,
        chunk_size_sec=CHUNK_SIZE_SEC,
        unfixed_chunk_num=UNFIXED_CHUNK_NUM,
        unfixed_token_num=UNFIXED_TOKEN_NUM,
    )
    transcription_handler = RealtimeTranscriptionHandler(streaming_engine)
    translation_handler = RealtimeTranslationHandler(streaming_engine)
    auth_status = "enabled" if is_auth_enabled() else "disabled"
    print(f"OpenAI-compatible STT + realtime translation API is ready (auth: {auth_status}).")
    yield


app = FastAPI(
    title="qwen3-asr-openAI",
    description="Qwen3-ASR OpenAI-compatible transcription, translation, and realtime endpoints.",
    lifespan=lifespan,
)


def _openai_error_type(status_code: int) -> str:
    if status_code >= 500:
        return "server_error"
    if status_code == 401:
        return "authentication_error"
    return "invalid_request_error"


def _openai_error_response(status_code: int, message: str) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"error": {"message": message, "type": _openai_error_type(status_code)}},
    )


@app.exception_handler(HTTPException)
async def http_exception_handler(_: Request, exc: HTTPException) -> JSONResponse:
    message = exc.detail if isinstance(exc.detail, str) else str(exc.detail)
    return _openai_error_response(exc.status_code, message)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(_: Request, exc: RequestValidationError) -> JSONResponse:
    message = "; ".join(error.get("msg", "validation error") for error in exc.errors())
    return _openai_error_response(400, message)


@app.middleware("http")
async def api_key_middleware(request: Request, call_next):
    await verify_http_request(request)
    return await call_next(request)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok", "model": DEFAULT_MODEL}


@app.get("/v1/models")
async def list_models() -> dict[str, Any]:
    return {"object": "list", "data": model_cards()}


@app.get("/v1/models/{model_id:path}")
async def retrieve_model(model_id: str) -> dict[str, Any]:
    normalize_model_name(model_id)
    for card in model_cards():
        if card["id"] == model_id or model_id.lower() in SUPPORTED_MODELS:
            return card
    return model_cards()[0]


async def _run_transcription(
    file: UploadFile,
    *,
    language: str | None,
    prompt: str | None,
    target_language: str | None,
) -> str:
    if asr_model is None:
        raise HTTPException(status_code=503, detail="Model is not ready")

    audio_bytes = await file.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Empty audio file")

    try:
        wav, sr = await asyncio.to_thread(
            load_audio_bytes,
            audio_bytes,
            filename=file.filename,
            content_type=file.content_type,
        )
        wav16k = await asyncio.to_thread(resample_to_16k, wav, sr)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to decode audio: {exc}") from exc

    qwen_language = openai_language_to_qwen(target_language or language)

    async with inference_lock:
        results = await asyncio.to_thread(
            asr_model.transcribe,
            audio=(wav16k, 16000),
            language=qwen_language,
            context=prompt or "",
            return_time_stamps=False,
        )

    if not results:
        raise HTTPException(status_code=500, detail="Empty transcription result")
    return results[0].text


def _format_response(text: str, response_format: str, *, task: str) -> Any:
    if response_format == "text":
        return PlainTextResponse(text)
    if response_format in {"json", "verbose_json"}:
        payload: dict[str, Any] = {"text": text}
        if response_format == "verbose_json":
            payload.update({"task": task, "duration": None, "language": None, "segments": []})
        return JSONResponse(payload)
    raise HTTPException(
        status_code=400,
        detail="Supported response_format values: json, text, verbose_json",
    )


@app.post("/v1/audio/transcriptions")
async def create_transcription(
    file: UploadFile = File(...),
    model: str = Form(DEFAULT_MODEL),
    language: str | None = Form(None),
    prompt: str | None = Form(None),
    response_format: str = Form("json"),
    temperature: float | None = Form(None),
) -> Any:
    normalize_model_name(model)
    _ = temperature
    text = await _run_transcription(
        file,
        language=language,
        prompt=prompt,
        target_language=None,
    )
    return _format_response(text, response_format, task="transcribe")


@app.post("/v1/audio/translations")
async def create_translation(
    file: UploadFile = File(...),
    model: str = Form(DEFAULT_MODEL),
    prompt: str | None = Form(None),
    response_format: str = Form("json"),
    temperature: float | None = Form(None),
) -> Any:
    normalize_model_name(model)
    _ = temperature
    text = await _run_transcription(
        file,
        language=None,
        prompt=prompt,
        target_language="en",
    )
    return _format_response(text, response_format, task="translate")


@app.post("/v1/realtime/translations/client_secrets")
async def create_translation_client_secret(body: dict[str, Any] | None = None) -> dict[str, Any]:
    """Minimal stub so browser clients can obtain a session token."""
    _ = body
    return {
        "value": f"qwen-local-{uuid.uuid4().hex}",
        "expires_at": int(time.time()) + 3600,
    }


@app.websocket("/v1/realtime")
async def realtime_transcription(websocket: WebSocket) -> None:
    if transcription_handler is None:
        await websocket.close(code=1013)
        return
    if not await verify_websocket(websocket):
        return
    await transcription_handler.handle(websocket)


@app.websocket("/v1/realtime/translations")
async def realtime_translation(websocket: WebSocket) -> None:
    if translation_handler is None:
        await websocket.close(code=1013)
        return
    if not await verify_websocket(websocket):
        return
    await translation_handler.handle(websocket)


def main() -> None:
    uvicorn.run(
        "app:app",
        host=HOST,
        port=PORT,
        log_level=os.getenv("LOG_LEVEL", "info"),
        reload=False,
    )


if __name__ == "__main__":
    main()
