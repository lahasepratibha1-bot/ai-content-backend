"""Backend client for the GPU worker's Wan2.1 T2V 1.3B text-to-video endpoint."""
import base64
import os
from pathlib import Path
from typing import Dict, Any
import requests
import time
from fastapi import HTTPException

OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)
WORKER_URL = os.getenv("IMAGE_WORKER_URL", "").rstrip("/")
WORKER_TOKEN = os.getenv("IMAGE_WORKER_TOKEN", "")
TIMEOUT = int(os.getenv("VIDEO_WORKER_TIMEOUT", "900"))


def _headers():
    # LocalTunnel serves a browser interstitial unless this header is present.
    # Keep the same bypass behavior as image_engine so health and video POSTs
    # reach the worker API instead of receiving an HTML reminder page.
    h = {"Content-Type": "application/json", "bypass-tunnel-reminder": "true"}
    if WORKER_TOKEN:
        h["Authorization"] = f"Bearer {WORKER_TOKEN}"
    return h


def video_worker_health():
    if not WORKER_URL:
        return {"success": False, "configured": False,
                "error": "IMAGE_WORKER_URL is not set. Configure the upgraded GPU worker URL."}
    try:
        r = requests.get(WORKER_URL + "/health", headers=_headers(), timeout=30)
        r.raise_for_status()
        body = r.json()
        supported = bool(body.get("video_generation_supported"))
        return {"success": supported, "configured": True, "worker": body,
                "error": body.get("reason") if not supported else None}
    except requests.RequestException as exc:
        return {"success": False, "configured": True, "error": f"GPU worker health check failed: {exc}"}


WAN_FPS = 16
WAN_FRAME_CHOICES = (33, 49, 65, 81, 97)
WAN_MAX_CLIP_SECONDS = (97 - 1) / WAN_FPS


def _frame_count(seconds: float, fps: int = WAN_FPS) -> int:
    """Choose the shortest valid Wan frame count that covers the target duration."""
    target = max(33 / WAN_FPS, min(WAN_MAX_CLIP_SECONDS, seconds))
    for frames in WAN_FRAME_CHOICES:
        if frames / WAN_FPS >= target:
            return frames
    return WAN_FRAME_CHOICES[-1]


def _split_scene_duration(seconds: float):
    """Split long scene timings into <=6.1s motion clips instead of freezing a final frame."""
    target = max(0.1, float(seconds))
    count = max(1, int((target + WAN_MAX_CLIP_SECONDS - 1e-9) // WAN_MAX_CLIP_SECONDS))
    # Correct floating-point boundary cases and distribute time evenly.
    while target / count > WAN_MAX_CLIP_SECONDS:
        count += 1
    return [target / count] * count


def _prompt(scene: Dict[str, Any], video_format: str, visual_style: str) -> str:
    ratio = "vertical 9:16 portrait video" if video_format == "shorts" else "horizontal 16:9 landscape video"
    character = scene.get("characters") or "consistent Indian characters, natural age-appropriate appearance"
    action = scene.get("action") or "natural everyday movement"
    emotion = scene.get("emotion") or "subtle natural emotion"
    text = scene.get("scene_text") or ""
    camera = scene.get("camera_direction") or "cinematic medium shot"
    return (
        f"Photorealistic live-action Indian cinema, {ratio}. {visual_style}. "
        f"One continuous cinematic shot showing this exact story moment: {text}. "
        f"Character continuity: {character}. Visible physical action: {action}. "
        f"Facial performance: {emotion}; believable eye movement, breathing, natural body language, "
        f"subtle hand and head movement. Camera: {camera}, gentle controlled dolly or handheld movement, "
        "realistic human anatomy, natural skin texture, practical lighting, cinematic depth of field, "
        "film color grading, stable faces, coherent motion from beginning to end. No cuts, no text, "
        "no subtitles, no logos, no watermark."
    )


def generate_scene_videos(job_id: str, scene_job: Dict[str, Any], total_audio_duration: float):
    health = video_worker_health()
    if not health.get("success"):
        raise RuntimeError("Real AI video generation is not ready: " + health.get("error", "unknown GPU worker error"))
    scenes = scene_job.get("scenes") or []
    if not scenes:
        raise RuntimeError("Scene planner returned no scenes.")
    weights = [max(1, len((s.get("scene_text") or "").split())) for s in scenes]
    total_weight = sum(weights)
    generated = []
    base_seed = int(os.getenv("VIDEO_BASE_SEED", "20261105"))
    for index, (scene, weight) in enumerate(zip(scenes, weights), 1):
        target = total_audio_duration * weight / total_weight
        segment_targets = _split_scene_duration(target)
        scene_clip_paths = []
        scene_duration = 0.0
        for segment_index, segment_target in enumerate(segment_targets, 1):
            payload = {
                "prompt": _prompt(scene, scene_job.get("video_format", "shorts"), scene_job.get("visual_style", "cinematic natural lighting")),
                "negative_prompt": "cartoon, anime, illustration, plastic skin, deformed face, extra fingers, extra limbs, flicker, jitter, abrupt camera shake, text, captions, watermark",
                "width": 480 if scene_job.get("video_format") == "shorts" else 832,
                "height": 832 if scene_job.get("video_format") == "shorts" else 480,
                "num_frames": _frame_count(segment_target),
                "fps": WAN_FPS,
                "steps": int(os.getenv("VIDEO_INFERENCE_STEPS", "8")),
                "guidance_scale": 5.0,
                "seed": base_seed + index * 100 + segment_index,
            }
            try:
                # Queue generation quickly; do not keep one HTTP request open
                # for the several minutes Wan needs to render a clip.
                response = requests.post(WORKER_URL + "/generate-video/jobs", json=payload,
                                         headers=_headers(), timeout=(20, 60))
                response.raise_for_status()
                queued = response.json()
                worker_job_id = queued.get("job_id")
                if not queued.get("success") or not worker_job_id:
                    raise RuntimeError(queued.get("error", "Worker did not return a job ID."))

                deadline = time.monotonic() + TIMEOUT
                while True:
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"GPU worker job {worker_job_id} exceeded {TIMEOUT}s.")
                    status_response = requests.get(
                        WORKER_URL + f"/generate-video/jobs/{worker_job_id}",
                        headers=_headers(), timeout=(20, 60))
                    status_response.raise_for_status()
                    worker_status = status_response.json()
                    state = worker_status.get("status")
                    if state == "completed":
                        break
                    if state == "failed":
                        raise RuntimeError(worker_status.get("error", "GPU worker video generation failed."))
                    if state not in ("queued", "processing"):
                        raise RuntimeError(f"Unexpected GPU worker job status: {state}")
                    time.sleep(5)

                result_response = requests.get(
                    WORKER_URL + f"/generate-video/jobs/{worker_job_id}/result",
                    headers=_headers(), timeout=(30, 180), stream=True)
                result_response.raise_for_status()
                clip_path = OUTPUT_DIR / f"{job_id}_scene_{index:02d}_part_{segment_index:02d}.mp4"
                with clip_path.open("wb") as output_file:
                    for chunk in result_response.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            output_file.write(chunk)
                if not clip_path.is_file() or clip_path.stat().st_size < 12:
                    raise RuntimeError("GPU worker returned an empty MP4 file.")
                with clip_path.open("rb") as video_file:
                    if video_file.read(12)[4:8] != b"ftyp":
                        raise RuntimeError("GPU worker response is not a valid MP4 file.")
                scene_clip_paths.append(clip_path)
                generated.append(clip_path)
                scene_duration += float(worker_status.get("duration_seconds") or 0)
            except Exception as exc:
                scene["video_status"] = "failed"
                scene["video_error"] = str(exc)
                raise RuntimeError(f"Scene {index}, clip {segment_index} video generation failed: {exc}") from exc
        scene["video_urls"] = [f"/outputs/{p.name}" for p in scene_clip_paths]
        scene["video_url"] = scene["video_urls"][0]
        scene["video_status"] = "completed"
        scene["video_duration_seconds"] = round(scene_duration, 2)
    return generated


def compose_cinematic_video(job_id: str, clip_paths, audio_path: Path, video_format: str,
                            resolution: str, audio_duration: float, ffmpeg: str):
    if not clip_paths:
        raise RuntimeError("No moving video clips were generated; final render stopped.")
    list_path = OUTPUT_DIR / f"{job_id}_concat.txt"
    # FFmpeg concat demuxer requires escaped absolute paths.
    lines = []
    total_clip_duration = 0.0
    for p in clip_paths:
        escaped = str(p.resolve()).replace("'", "'\\''")
        lines.append(f"file '{escaped}'")
        # Read duration from ffprobe-like ffmpeg output.
        import subprocess, re
        probe = subprocess.run([ffmpeg, "-i", str(p), "-hide_banner"], capture_output=True, text=True)
        match = re.search(r"Duration: (\d+):(\d+):(\d+)\.(\d+)", probe.stderr or "")
        if match:
            fraction = match.group(4)
            total_clip_duration += (
                int(match.group(1)) * 3600
                + int(match.group(2)) * 60
                + int(match.group(3))
                + int(fraction) / (10 ** len(fraction))
            )
    list_path.write_text("\n".join(lines), encoding="utf-8")
    width, height = (720, 1280) if video_format == "shorts" else (1280, 720)
    if resolution == "1080p":
        width, height = width * 1.5, height * 1.5
    width, height = int(width), int(height)
    extra_hold = max(0.0, audio_duration - total_clip_duration)
    if extra_hold > 0.20:
        raise RuntimeError(
            f"Generated motion clips are {extra_hold:.2f}s shorter than the voice-over. "
            "Refusing to freeze the final frame to fill the gap."
        )
    out_path = OUTPUT_DIR / f"{job_id}.mp4"
    vf = f"scale={width}:{height}:force_original_aspect_ratio=increase,crop={width}:{height},fps=24,setsar=1,format=yuv420p"
    if extra_hold > 0.15:
        vf += f",tpad=stop_mode=clone:stop_duration={extra_hold:.3f}"
    cmd = [ffmpeg, "-y", "-f", "concat", "-safe", "0", "-i", str(list_path), "-i", str(audio_path),
           "-vf", vf, "-map", "0:v:0", "-map", "1:a:0", "-t", f"{audio_duration:.3f}",
           "-c:v", "libx264", "-preset", "veryfast", "-crf", "21", "-pix_fmt", "yuv420p",
           "-c:a", "aac", "-b:a", "160k", "-shortest", "-movflags", "+faststart", str(out_path)]
    import subprocess
    run = subprocess.run(cmd, capture_output=True, text=True)
    try:
        list_path.unlink(missing_ok=True)
    except Exception:
        pass
    if run.returncode != 0:
        raise RuntimeError("Cinematic video composition failed: " + (run.stderr[-2000:] if run.stderr else "unknown FFmpeg error"))
    return out_path
