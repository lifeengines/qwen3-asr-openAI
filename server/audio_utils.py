"""Audio decoding, resampling, and language mapping."""

from __future__ import annotations

import base64
import io
import os
import shutil
import subprocess
import tempfile
from typing import Tuple

import librosa
import numpy as np
import soundfile as sf

TARGET_SR = 16000
OPENAI_OFFICIAL_REALTIME_SR = 24000
SELF_HOSTED_REALTIME_SR = 16000

OPENAI_TO_QWEN_LANGUAGE = {
    "en": "English",
    "english": "English",
    "zh": "Chinese",
    "chinese": "Chinese",
    "yue": "Cantonese",
    "cantonese": "Cantonese",
    "ja": "Japanese",
    "japanese": "Japanese",
    "ko": "Korean",
    "korean": "Korean",
    "fr": "French",
    "french": "French",
    "de": "German",
    "german": "German",
    "es": "Spanish",
    "spanish": "Spanish",
    "pt": "Portuguese",
    "portuguese": "Portuguese",
    "ru": "Russian",
    "russian": "Russian",
    "ar": "Arabic",
    "arabic": "Arabic",
    "hi": "Hindi",
    "hindi": "Hindi",
    "th": "Thai",
    "thai": "Thai",
    "vi": "Vietnamese",
    "vietnamese": "Vietnamese",
    "id": "Indonesian",
    "indonesian": "Indonesian",
    "it": "Italian",
    "italian": "Italian",
    "tr": "Turkish",
    "turkish": "Turkish",
    "ms": "Malay",
    "malay": "Malay",
    "nl": "Dutch",
    "dutch": "Dutch",
    "sv": "Swedish",
    "swedish": "Swedish",
    "da": "Danish",
    "danish": "Danish",
    "fi": "Finnish",
    "finnish": "Finnish",
    "pl": "Polish",
    "polish": "Polish",
    "cs": "Czech",
    "czech": "Czech",
    "fil": "Filipino",
    "filipino": "Filipino",
    "fa": "Persian",
    "persian": "Persian",
    "el": "Greek",
    "greek": "Greek",
    "hu": "Hungarian",
    "hungarian": "Hungarian",
    "mk": "Macedonian",
    "macedonian": "Macedonian",
    "ro": "Romanian",
    "romanian": "Romanian",
}


_CONTENT_TYPE_SUFFIX = {
    "audio/wav": ".wav",
    "audio/x-wav": ".wav",
    "audio/wave": ".wav",
    "audio/mp4": ".m4a",
    "audio/m4a": ".m4a",
    "audio/aac": ".aac",
    "audio/mpeg": ".mp3",
    "audio/mp3": ".mp3",
    "audio/ogg": ".ogg",
    "audio/webm": ".webm",
    "audio/flac": ".flac",
}


def _normalize_mono_float32(wav: np.ndarray) -> np.ndarray:
    wav = np.asarray(wav, dtype=np.float32)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    return wav


def _suffix_from_filename(filename: str | None) -> str | None:
    if not filename:
        return None
    _, ext = os.path.splitext(filename.strip().lower())
    return ext or None


def _suffix_from_content_type(content_type: str | None) -> str | None:
    if not content_type:
        return None
    mime = content_type.split(";", 1)[0].strip().lower()
    return _CONTENT_TYPE_SUFFIX.get(mime)


def _guess_suffix(
    audio_bytes: bytes,
    *,
    filename: str | None = None,
    content_type: str | None = None,
) -> str:
    for hint in (_suffix_from_filename(filename), _suffix_from_content_type(content_type)):
        if hint:
            return hint

    if len(audio_bytes) >= 12:
        if audio_bytes[:4] == b"RIFF" and audio_bytes[8:12] == b"WAVE":
            return ".wav"
        if audio_bytes[:4] == b"fLaC":
            return ".flac"
        if audio_bytes[:4] == b"OggS":
            return ".ogg"
        if audio_bytes[4:8] == b"ftyp":
            return ".m4a"
        if audio_bytes[:3] == b"ID3":
            return ".mp3"
        if audio_bytes[:4] == b"\x1aE\xdf\xa3":
            return ".webm"
    if len(audio_bytes) >= 2 and audio_bytes[0] == 0xFF:
        if (audio_bytes[1] & 0xE0) == 0xE0 or (audio_bytes[1] & 0xF6) >= 0xF0:
            return ".mp3" if (audio_bytes[1] & 0xE0) == 0xE0 else ".aac"
    return ".bin"


def _load_with_soundfile(audio_bytes: bytes) -> Tuple[np.ndarray, int]:
    with io.BytesIO(audio_bytes) as buffer:
        wav, sr = sf.read(buffer, dtype="float32", always_2d=False)
    return _normalize_mono_float32(wav), int(sr)


def _load_with_ffmpeg(audio_bytes: bytes) -> Tuple[np.ndarray, int]:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg not found")

    proc = subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            "pipe:0",
            "-ac",
            "1",
            "-f",
            "wav",
            "pipe:1",
        ],
        input=audio_bytes,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        stderr = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(stderr or "ffmpeg decode failed")
    return _load_with_soundfile(proc.stdout)


def _load_with_librosa_tempfile(
    audio_bytes: bytes,
    *,
    filename: str | None = None,
    content_type: str | None = None,
) -> Tuple[np.ndarray, int]:
    suffix = _guess_suffix(audio_bytes, filename=filename, content_type=content_type)
    fd, path = tempfile.mkstemp(suffix=suffix)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(audio_bytes)
        wav, sr = librosa.load(path, sr=None, mono=True)
        return wav.astype(np.float32), int(sr)
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass


def load_audio_bytes(
    audio_bytes: bytes,
    *,
    filename: str | None = None,
    content_type: str | None = None,
) -> Tuple[np.ndarray, int]:
    errors: list[str] = []

    try:
        return _load_with_soundfile(audio_bytes)
    except Exception as exc:
        errors.append(f"soundfile: {exc}")

    try:
        return _load_with_ffmpeg(audio_bytes)
    except Exception as exc:
        errors.append(f"ffmpeg: {exc}")

    try:
        return _load_with_librosa_tempfile(
            audio_bytes,
            filename=filename,
            content_type=content_type,
        )
    except Exception as exc:
        errors.append(f"librosa: {exc}")

    raise ValueError("; ".join(errors))


def resample_to_16k(wav: np.ndarray, sr: int) -> np.ndarray:
    if sr == TARGET_SR:
        return wav.astype(np.float32, copy=False)
    return librosa.resample(wav, orig_sr=sr, target_sr=TARGET_SR).astype(np.float32)


def pcm16_base64_to_float32_16k(audio_b64: str, sample_rate: int) -> np.ndarray:
    raw = base64.b64decode(audio_b64)
    pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    return resample_to_16k(pcm, sample_rate)


def openai_language_to_qwen(language: str | None) -> str | None:
    if not language:
        return None
    normalized = language.strip().lower()
    if normalized in OPENAI_TO_QWEN_LANGUAGE:
        return OPENAI_TO_QWEN_LANGUAGE[normalized]
    title = language.strip()
    if title in OPENAI_TO_QWEN_LANGUAGE.values():
        return title
    return title
