"""T41 media describer: a vision description per media file, made once and cached by the file's sha256."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
from pydantic import BaseModel

from agent import config
from agent.llm import LLM, LLMError
from agent.models import Ad
from agent.store import Store

MAX_VISION_CALLS = 80  # hard cap on described files over the whole run
MAX_FRAMES = 8
FRAME_SIDE = 512  # frames are resized so the longer side is at most this many pixels
GRID_MS = 3000  # one frame every 3 s, after the segment starts

SYSTEM = (
    "You describe advertising creatives for a marketing analyst. Describe only what is visible in the supplied "
    "image or video frames. Do not guess about anything you cannot see. Reply with JSON only."
)


class Scene(BaseModel):
    at: str  # mm:ss from the start of the original video (or "image")
    what: str


class MediaDescription(BaseModel):
    summary: str
    scenes: list[Scene]
    on_screen_text: list[str]
    objects: list[str]


def _cache_dir() -> Path:
    return config.CACHE_DIR / "media"


def vision_calls_used() -> int:
    return len(list(_cache_dir().glob("*.json"))) if _cache_dir().exists() else 0


def frame_times(store: Store, media_path: str, duration_ms: int) -> list[int]:
    """Segment starts of every delivery that used this file first, then a 3 s grid. At most 8, in time order."""
    starts = sorted({g.start_ms for d in store.delivery.values() if store.ad[d.ad_id].media_path == media_path
                     for g in store.segments_by_delivery.get(d.delivery_id, ())})
    grid = range(0, duration_ms, GRID_MS)
    chosen = [t for t in starts if t < duration_ms][:MAX_FRAMES]
    chosen += [t for t in grid if t not in chosen][:MAX_FRAMES - len(chosen)]
    return sorted(chosen)


def extract_frames(path: Path, times_ms: list[int]) -> list[bytes]:
    """JPEG frames at the given timestamps (CAP_PROP_POS_MSEC), longer side resized to 512 px."""
    capture = cv2.VideoCapture(str(path))
    frames = []
    try:
        for t in times_ms:
            capture.set(cv2.CAP_PROP_POS_MSEC, t)
            ok, frame = capture.read()
            if not ok:
                continue
            scale = FRAME_SIDE / max(frame.shape[:2])
            if scale < 1:
                frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            frames.append(cv2.imencode(".jpg", frame)[1].tobytes())
    finally:
        capture.release()
    return frames


def _duration_ms(path: Path) -> int:
    capture = cv2.VideoCapture(str(path))
    try:
        fps = capture.get(cv2.CAP_PROP_FPS) or 0
        return int(1000 * capture.get(cv2.CAP_PROP_FRAME_COUNT) / fps) if fps else 0
    finally:
        capture.release()


def _prompt_and_images(store: Store, ad: Ad, path: Path) -> tuple[str, list[bytes]]:
    if path.suffix.lower() in (".mp4", ".mov", ".webm"):
        times = frame_times(store, ad.media_path, _duration_ms(path))
        frames = extract_frames(path, times)
        stamps = ", ".join(f"frame {i + 1} = {t // 60000:02d}:{(t // 1000) % 60:02d}" for i, t in enumerate(times))
        return (f"These are frames of one ad video ({stamps}). Give the scenes with their timestamps, the on-screen "
                f"text, and the main objects. The summary is two sentences.", frames)
    return ("This is one ad image. Give the summary (two sentences), the objects, and the on-screen text. "
            "Use 'image' as the scene timestamp.", [path.read_bytes()])


def describe(llm: LLM, store: Store, ad: Ad) -> MediaDescription | None:
    """The description of an ad's media file, or None (no media, file missing, cap reached, or the call failed)."""
    path = config.DATASET_DIR / ad.media_path
    if not ad.media_path or not path.is_file():
        return None
    cached = _cache_dir() / f"{hashlib.sha256(path.read_bytes()).hexdigest()}.json"
    if cached.exists():
        return MediaDescription.model_validate(json.loads(cached.read_text(encoding="utf-8"))["description"])
    if vision_calls_used() >= MAX_VISION_CALLS:
        return None
    prompt, images = _prompt_and_images(store, ad, path)
    try:
        reply = llm.structured(purpose="media", system=SYSTEM, user=prompt, schema=MediaDescription,
                               images=images, max_tokens=900)
    except LLMError:
        return None
    cached.parent.mkdir(parents=True, exist_ok=True)
    cached.write_text(json.dumps({"media_path": ad.media_path, "provider": reply.provider, "model": reply.model,
                                  "description": reply.value.model_dump()}, ensure_ascii=False, indent=1) + "\n",
                      encoding="utf-8", newline="\n")
    return reply.value


def description_text(d: MediaDescription) -> str:
    """Everything a description says, as one string (used to check quotes against it)."""
    return " ".join([d.summary, *d.on_screen_text, *d.objects, *(s.what for s in d.scenes)])
