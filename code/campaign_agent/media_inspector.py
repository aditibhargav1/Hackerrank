"""Multimodal image and video creative inspector with on-disk caching."""

from __future__ import annotations

import json
import tempfile
import threading
from pathlib import Path
from typing import Any

import cv2
from PIL import Image

from .config import CACHE_DIR, DATASET_DIR
from .llm_client import LLMClient


class MediaInspector:
    """Inspects ad images (.jpg) and videos (.mp4) and caches visual summaries."""

    def __init__(
        self,
        dataset_dir: Path = DATASET_DIR,
        cache_path: Path | None = None,
    ) -> None:
        self.dataset_dir = Path(dataset_dir)
        self.cache_path = cache_path or (CACHE_DIR / "media_cache.json")
        self._lock = threading.Lock()
        self._media_locks: dict[str, threading.Lock] = {}
        self._cache: dict[str, dict[str, Any]] = self._load_cache()

    def _get_media_lock(self, media_rel: str) -> threading.Lock:
        with self._lock:
            if media_rel not in self._media_locks:
                self._media_locks[media_rel] = threading.Lock()
            return self._media_locks[media_rel]

    def _load_cache(self) -> dict[str, dict[str, Any]]:
        if self.cache_path.exists():
            try:
                return json.loads(self.cache_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                return {}
        return {}

    def _save_cache(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(json.dumps(self._cache, indent=2), encoding="utf-8")

    def inspect_technical_metadata(self, media_rel_path: str) -> dict[str, Any]:
        """Inspect image resolution or video duration/FPS/frames without external API calls."""
        if not media_rel_path:
            return {"exists": False, "type": "none"}

        full_path = self.dataset_dir / media_rel_path
        if not full_path.exists():
            return {"exists": False, "path": media_rel_path, "type": "missing"}

        ext = full_path.suffix.lower()
        if ext in (".jpg", ".jpeg", ".png", ".webp"):
            with Image.open(full_path) as im:
                return {
                    "exists": True,
                    "path": media_rel_path,
                    "type": "image",
                    "width": im.width,
                    "height": im.height,
                    "format": im.format,
                }
        if ext in (".mp4", ".mov", ".webm"):
            cap = cv2.VideoCapture(str(full_path))
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            cap.release()
            duration_s = round(frame_count / fps, 2) if fps > 0 else 0.0
            return {
                "exists": True,
                "path": media_rel_path,
                "type": "video",
                "width": width,
                "height": height,
                "fps": round(fps, 2),
                "frame_count": frame_count,
                "duration_s": duration_s,
            }
        return {"exists": True, "path": media_rel_path, "type": "other"}

    def _extract_video_frames(
        self,
        video_path: Path,
        target_timestamps_s: list[float],
        out_dir: Path,
    ) -> list[tuple[float, Path]]:
        cap = cv2.VideoCapture(str(video_path))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        duration_s = frame_count / fps if fps > 0 else 0.0

        if not target_timestamps_s:
            if duration_s > 0:
                target_timestamps_s = sorted(
                    {round(t, 2) for t in [0.5, min(2.0, duration_s * 0.25), duration_s * 0.5, max(0.5, duration_s - 0.5)] if t < duration_s}
                )
            else:
                target_timestamps_s = [0.0]

        extracted: list[tuple[float, Path]] = []
        for idx, ts in enumerate(target_timestamps_s[:6]):
            frame_idx = min(max(0, int(ts * fps)), max(0, frame_count - 1)) if fps > 0 else 0
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, frame = cap.read()
            if ok and frame is not None:
                out_file = out_dir / f"frame_{idx}_{ts:.2f}s.jpg"
                cv2.imwrite(str(out_file), frame)
                extracted.append((ts, out_file))
        cap.release()
        return extracted

    def inspect_with_llm(
        self,
        ad_row: dict[str, Any],
        llm: LLMClient,
        case_id: str | None = None,
        segment_windows_ms: list[tuple[int, int]] | None = None,
    ) -> dict[str, Any]:
        """Inspect creative media visually with the multimodal LLM, returning a cached summary."""
        media_rel = ad_row.get("media_path", "")
        tech = self.inspect_technical_metadata(media_rel)
        if not tech.get("exists"):
            return tech

        with self._get_media_lock(media_rel):
            with self._lock:
                if media_rel in self._cache and self._cache[media_rel].get("visual_summary"):
                    return {**tech, **self._cache[media_rel], "cached": True}

            if not llm.is_live:
                return {**tech, "cached": False, "visual_summary": None}

            full_path = self.dataset_dir / media_rel
            system_prompt = (
                "You are a creative analyst inspecting ad media for a marketing agency. "
                "Return strict JSON with keys: visual_summary (string), key_elements (list of strings), "
                "on_screen_text (list of strings), product_appearance (string), scene_timeline (list of strings with timestamps)."
            )

            if tech["type"] == "image":
                user_prompt = (
                    f"Inspect this ad image for ad_id={ad_row.get('ad_id')} ({ad_row.get('brand')}). "
                    f"Copy: {ad_row.get('ad_copy')!r}. CTA: {ad_row.get('cta')!r}. "
                    "Describe exact visible objects, product colors/variants, people, setting, and any visible text."
                )
                result = llm.generate_json(
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    case_id=case_id,
                    call_type="media_inspection_image",
                    image_paths=[full_path],
                )
            elif tech["type"] == "video":
                timestamps: list[float] = []
                if segment_windows_ms:
                    for start_ms, end_ms in segment_windows_ms:
                        timestamps.append(round((start_ms + end_ms) / 2000.0, 2))
                with tempfile.TemporaryDirectory() as tmpdir:
                    frames = self._extract_video_frames(full_path, timestamps, Path(tmpdir))
                    ts_desc = ", ".join(f"{ts:.2f}s" for ts, _ in frames)
                    seg_txt = ""
                    if segment_windows_ms:
                        seg_txt = " Reported segments: " + ", ".join(
                            f"[{s/1000:.2f}s-{e/1000:.2f}s]" for s, e in segment_windows_ms
                        ) + "."
                    user_prompt = (
                        f"Inspect these chronological frames (at timestamps: {ts_desc}) from ad video "
                        f"ad_id={ad_row.get('ad_id')} ({ad_row.get('brand')}, duration {tech.get('duration_s')}s).{seg_txt} "
                        f"Copy: {ad_row.get('ad_copy')!r}. CTA: {ad_row.get('cta')!r}. "
                        "Describe the opening scene, product demo timing, exact on-screen text at each timestamp, and key visual changes."
                    )
                    result = llm.generate_json(
                        system_prompt=system_prompt,
                        user_prompt=user_prompt,
                        case_id=case_id,
                        call_type="media_inspection_video",
                        image_paths=[p for _, p in frames],
                    )
            else:
                return tech

            with self._lock:
                self._cache[media_rel] = result
                self._save_cache()
            return {**tech, **result, "cached": False}
