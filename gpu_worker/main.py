"""Personal AI Video Studio GPU worker.

Adds a real text-to-video endpoint alongside the existing SDXL image endpoint.
Video backend: Wan2.1 T2V 1.3B (Diffusers pipeline with CPU offload).
This worker detects VRAM and refuses local video generation below the configured
minimum instead of silently returning a still-image slideshow.
"""
import base64
import gc
import json
import os
import time
import subprocess
import threading
import tempfile
import uuid
from pathlib import Path
from typing import Optional

import torch
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, field_validator
from diffusers import AutoPipelineForText2Image, AutoPipelineForImage2Image
from diffusers.utils import export_to_video

IMAGE_MODEL_ID = os.getenv("MODEL_ID", "stabilityai/sdxl-turbo")
VIDEO_MODEL_ID = os.getenv("VIDEO_MODEL_ID", "Wan-AI/Wan2.1-T2V-1.3B-Diffusers")
TOKEN = os.getenv("IMAGE_WORKER_TOKEN", "")
# Wan2.1 T2V 1.3B is documented to run with about 11 GB VRAM using CPU offload.
# Keep a safety margin on 16 GB-class GPUs; actual generation still requires a GPU smoke test.
MIN_VIDEO_VRAM_GB = float(os.getenv("MIN_VIDEO_VRAM_GB", "12"))
# Require headroom at request time as well as sufficient physical VRAM.
# CPU offload reduces residency but does not eliminate peak allocations.
MIN_FREE_VIDEO_VRAM_GB = float(os.getenv("MIN_FREE_VIDEO_VRAM_GB", "8"))
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

app = FastAPI(title="Personal AI Video Studio GPU Worker", version="4.0.0")
image_pipe = None
image_to_image_pipe = None
video_pipe = None
active_model = "none"
model_lock = threading.Lock()
video_jobs = {}
video_jobs_lock = threading.Lock()
VIDEO_JOB_DIR = Path(tempfile.gettempdir()) / "viralverse_video_jobs"
VIDEO_JOB_DIR.mkdir(parents=True, exist_ok=True)
VIDEO_JOB_STATE = VIDEO_JOB_DIR / "jobs.json"
VIDEO_JOB_RETENTION_SECONDS = int(os.getenv("VIDEO_JOB_RETENTION_SECONDS", "172800"))


def _persist_video_jobs_locked():
    """Atomically persist job metadata; caller must hold video_jobs_lock."""
    temp_path = VIDEO_JOB_STATE.with_suffix(".json.tmp")
    temp_path.write_text(json.dumps(video_jobs, ensure_ascii=False), encoding="utf-8")
    os.replace(temp_path, VIDEO_JOB_STATE)


def _restore_video_jobs():
    """Recover completed results after a worker process restart."""
    if not VIDEO_JOB_STATE.is_file():
        return
    try:
        saved = json.loads(VIDEO_JOB_STATE.read_text(encoding="utf-8"))
        now = time.time()
        for job_id, job in saved.items():
            if not isinstance(job, dict):
                continue
            result_path = job.get("result_path")
            if job.get("status") == "completed" and result_path and Path(result_path).is_file():
                video_jobs[job_id] = job
            elif job.get("status") in ("queued", "processing"):
                job.update({"status": "failed", "error": "Worker restarted before this job completed. Please submit the job again."})
                job["updated_at"] = now
                video_jobs[job_id] = job
        # Keep the persisted index bounded; completed MP4s are retained for the same window.
        cutoff = now - VIDEO_JOB_RETENTION_SECONDS
        for job_id, job in list(video_jobs.items()):
            if float(job.get("created_at", now)) < cutoff:
                result_path = job.get("result_path")
                if result_path:
                    Path(result_path).unlink(missing_ok=True)
                video_jobs.pop(job_id, None)
        _persist_video_jobs_locked()
    except Exception as exc:
        # A corrupt state file must not prevent the worker from starting.
        print(f"WARNING: Could not restore video job state: {type(exc).__name__}: {exc}", flush=True)


_restore_video_jobs()

class ImageRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=6000)
    negative_prompt: str = ""
    width: int = Field(default=512, ge=256, le=1024)
    height: int = Field(default=768, ge=256, le=1536)
    steps: int = Field(default=4, ge=1, le=8)
    guidance_scale: float = Field(default=0.0, ge=0.0, le=10.0)
    seed: int = -1
    reference_image_base64: Optional[str] = None
    strength: float = Field(default=0.62, ge=0.2, le=0.9)

class VideoRequest(BaseModel):
    prompt: str = Field(min_length=5, max_length=6000)
    negative_prompt: str = "low quality, blurry, jittery motion, deformed face, extra limbs, flicker, text, watermark"
    width: int = Field(default=512, ge=320, le=1024)
    height: int = Field(default=896, ge=320, le=1024)
    num_frames: int = Field(default=81, ge=33, le=145)
    fps: int = Field(default=16, ge=8, le=30)
    steps: int = Field(default=30, ge=8, le=50)
    guidance_scale: float = Field(default=3.0, ge=1.0, le=5.0)
    seed: int = -1

    @field_validator("num_frames")
    @classmethod
    def validate_wan_frame_count(cls, value):
        if (value - 1) % 4 != 0:
            raise ValueError("num_frames must satisfy (num_frames - 1) % 4 == 0 for Wan2.1.")
        return value

    @field_validator("width", "height")
    @classmethod
    def validate_dimensions_multiple_of_16(cls, value):
        if value % 16 != 0:
            raise ValueError("width and height must be multiples of 16 for Wan2.1.")
        return value


def auth(value):
    if not TOKEN:
        raise HTTPException(503, "IMAGE_WORKER_TOKEN is not configured on the GPU worker.")
    if value != "Bearer " + TOKEN:
        raise HTTPException(401, "Invalid worker token.")


def gpu_info():
    if not torch.cuda.is_available():
        return {"cuda_available": False, "device": "cpu", "gpu_name": None, "vram_total_gb": 0.0,
                "vram_free_gb": 0.0, "video_generation_supported": False,
                "reason": "CUDA GPU is not available on this worker."}
    props = torch.cuda.get_device_properties(0)
    free_bytes, total_bytes = torch.cuda.mem_get_info(0)
    total_gb = round(total_bytes / (1024**3), 2)
    free_gb = round(free_bytes / (1024**3), 2)
    total_supported = total_gb >= MIN_VIDEO_VRAM_GB
    free_supported = free_gb >= MIN_FREE_VIDEO_VRAM_GB
    supported = total_supported and free_supported
    if not total_supported:
        reason = (f"Wan2.1 T2V 1.3B with CPU offload needs at least "
                  f"{MIN_VIDEO_VRAM_GB} GB total VRAM; this GPU reports {total_gb} GB.")
    elif not free_supported:
        reason = (f"Wan2.1 T2V 1.3B needs at least {MIN_FREE_VIDEO_VRAM_GB} GB free VRAM "
                  f"before loading; this GPU currently has {free_gb} GB free.")
    else:
        reason = None
    return {"cuda_available": True, "device": "cuda", "gpu_name": props.name,
            "vram_total_gb": total_gb, "vram_free_gb": free_gb,
            "video_generation_supported": supported,
            "video_model": VIDEO_MODEL_ID if supported else None,
            "reason": reason}


def clear_models():
    global image_pipe, image_to_image_pipe, video_pipe, active_model
    image_pipe = None
    image_to_image_pipe = None
    video_pipe = None
    active_model = "none"
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def load_image_models():
    global image_pipe, image_to_image_pipe, active_model
    if active_model == "image" and image_pipe is not None:
        return
    clear_models()
    dtype = torch.float16 if DEVICE == "cuda" else torch.float32
    pipe = AutoPipelineForText2Image.from_pretrained(
        IMAGE_MODEL_ID, torch_dtype=dtype, use_safetensors=True
    )
    if DEVICE == "cuda":
        # Keep most SDXL weights in system RAM and move modules to the T4 only
        # while they are executing. This is substantially safer on 16 GB-class GPUs.
        pipe.enable_model_cpu_offload()
        pipe.enable_attention_slicing()
    else:
        pipe.to(DEVICE)
    image_pipe = pipe
    # Do not allocate a second image pipeline for ordinary text-to-image jobs.
    # Image-to-image is initialized separately only when a reference image is used.
    image_to_image_pipe = None
    active_model = "image"


def load_image_to_image_model():
    global image_pipe, image_to_image_pipe, video_pipe, active_model
    if active_model == "image" and image_to_image_pipe is not None:
        return
    clear_models()
    dtype = torch.float16 if DEVICE == "cuda" else torch.float32
    pipe = AutoPipelineForImage2Image.from_pretrained(
        IMAGE_MODEL_ID, torch_dtype=dtype, use_safetensors=True
    )
    if DEVICE == "cuda":
        pipe.enable_model_cpu_offload()
        pipe.enable_attention_slicing()
    else:
        pipe.to(DEVICE)
    image_to_image_pipe = pipe
    active_model = "image"


def fit_prompt_to_sdxl(prompt: str, pipe) -> str:
    """Truncate prompts explicitly to SDXL's 77-token CLIP context."""
    tokenizers = [getattr(pipe, "tokenizer", None), getattr(pipe, "tokenizer_2", None)]
    limits = [min(77, int(tok.model_max_length)) for tok in tokenizers if tok is not None]
    limit = min(limits) if limits else 77
    tokenizer = next((tok for tok in tokenizers if tok is not None), None)
    if tokenizer is None:
        return prompt
    encoded = tokenizer(
        prompt,
        truncation=True,
        max_length=limit,
        add_special_tokens=True,
    )
    return tokenizer.decode(encoded.input_ids, skip_special_tokens=True)


def load_video_model():
    global video_pipe, active_model
    if video_pipe is not None and active_model == "video":
        return
    info = gpu_info()
    if not info["video_generation_supported"]:
        raise RuntimeError(info["reason"])
    clear_models()
    # Wan2.1 T2V 1.3B is documented for ~11 GB VRAM with CPU offload.
    # T4 supports FP16; CPU offload keeps peak VRAM within a 16 GB GPU budget.
    from diffusers import WanPipeline

    pipe = WanPipeline.from_pretrained(VIDEO_MODEL_ID, torch_dtype=torch.float16)
    pipe.enable_model_cpu_offload()
    video_pipe = pipe
    active_model = "video"


@app.get("/health")
def health():
    info = gpu_info()
    return {
        "status": "healthy",
        "version": "4.1.0",
        "image_model": IMAGE_MODEL_ID,
        "image_generation_supported": torch.cuda.is_available(),
        "image_to_image_supported": torch.cuda.is_available(),
        "video_generation_supported": bool(info.get("video_generation_supported")),
        "video_generation_available": video_pipe is not None,
        "video_model": VIDEO_MODEL_ID,
        "active_model": active_model,
        "models_loaded": {
            "image": image_pipe is not None or image_to_image_pipe is not None,
            "video": video_pipe is not None,
        },
        **info,
    }


@app.post("/generate")
def generate_image(data: ImageRequest, authorization: Optional[str] = Header(default=None)):
    global image_pipe, image_to_image_pipe
    auth(authorization)
    with model_lock:
        try:
            if data.reference_image_base64:
                load_image_to_image_model()
            else:
                load_image_models()
            pipe = image_to_image_pipe if data.reference_image_base64 else image_pipe
            fitted_prompt = fit_prompt_to_sdxl(data.prompt, pipe)
            gen = torch.Generator(device=DEVICE).manual_seed(data.seed) if data.seed >= 0 else None
            with torch.inference_mode():
                # SDXL Turbo is distilled for guidance_scale=0 and does not
                # benefit from negative-prompt conditioning; do not pretend it does.
                if data.reference_image_base64:
                    from PIL import Image
                    import io
                    raw = base64.b64decode(data.reference_image_base64, validate=True)
                    init = Image.open(io.BytesIO(raw)).convert("RGB").resize((data.width, data.height))
                    result = image_to_image_pipe(prompt=fitted_prompt,
                        image=init, strength=data.strength, num_inference_steps=max(2, data.steps),
                        guidance_scale=0.0, generator=gen)
                else:
                    result = image_pipe(prompt=fitted_prompt,
                        width=data.width, height=data.height, num_inference_steps=data.steps,
                        guidance_scale=0.0, generator=gen)
            import io
            out = io.BytesIO()
            result.images[0].save(out, format="PNG")
            return {"success": True, "image_base64": base64.b64encode(out.getvalue()).decode("utf-8"),
                    "width": result.images[0].width, "height": result.images[0].height, "model": IMAGE_MODEL_ID}
        except Exception as exc:
            raise HTTPException(500, f"Image generation error: {exc}")


def _render_video_bytes(data: VideoRequest):
    with model_lock:
        load_video_model()
        gen = torch.Generator(device="cuda").manual_seed(data.seed) if data.seed >= 0 else None
        with torch.inference_mode():
            result = video_pipe(prompt=data.prompt, negative_prompt=data.negative_prompt,
                width=data.width, height=data.height, num_frames=data.num_frames,
                num_inference_steps=data.steps, guidance_scale=data.guidance_scale,
                generator=gen, output_type="pil")
        frames = result.frames[0]
        with tempfile.TemporaryDirectory() as tmp:
            mp4_path = Path(tmp) / "scene.mp4"
            export_to_video(frames, str(mp4_path), fps=data.fps)
            video_bytes = mp4_path.read_bytes()
        return video_bytes, len(frames)


@app.post("/generate-video")
def generate_video(data: VideoRequest, authorization: Optional[str] = Header(default=None)):
    """Legacy synchronous endpoint retained for backward compatibility."""
    auth(authorization)
    try:
        video_bytes, frame_count = _render_video_bytes(data)
        return {"success": True, "video_base64": base64.b64encode(video_bytes).decode("utf-8"),
                "mime_type": "video/mp4", "frames": frame_count, "fps": data.fps,
                "duration_seconds": round(frame_count / data.fps, 2), "model": VIDEO_MODEL_ID}
    except Exception as exc:
        raise HTTPException(500, f"Video generation error: {exc}")


def _run_video_job(job_id: str, data: VideoRequest):
    try:
        with video_jobs_lock:
            video_jobs[job_id].update({"status": "processing", "updated_at": time.time()})
            _persist_video_jobs_locked()
        video_bytes, frame_count = _render_video_bytes(data)
        output_path = VIDEO_JOB_DIR / f"{job_id}.mp4"
        temp_output = output_path.with_suffix(".mp4.tmp")
        temp_output.write_bytes(video_bytes)
        os.replace(temp_output, output_path)
        with video_jobs_lock:
            video_jobs[job_id].update({"status": "completed", "result_path": str(output_path),
                "frames": frame_count, "fps": data.fps,
                "duration_seconds": round(frame_count / data.fps, 2), "model": VIDEO_MODEL_ID,
                "updated_at": time.time()})
            _persist_video_jobs_locked()
    except Exception as exc:
        with video_jobs_lock:
            if job_id in video_jobs:
                video_jobs[job_id].update({"status": "failed", "error": f"{type(exc).__name__}: {exc}",
                    "updated_at": time.time()})
                _persist_video_jobs_locked()


@app.post("/generate-video/jobs")
def create_video_job(data: VideoRequest, authorization: Optional[str] = Header(default=None)):
    auth(authorization)
    job_id = str(uuid.uuid4())
    with video_jobs_lock:
        now = time.time()
        video_jobs[job_id] = {"job_id": job_id, "status": "queued", "error": None,
            "created_at": now, "updated_at": now}
        _persist_video_jobs_locked()
    threading.Thread(target=_run_video_job, args=(job_id, data), daemon=True).start()
    return {"success": True, "job_id": job_id, "status": "queued"}


@app.get("/generate-video/jobs/{job_id}")
def get_video_job_status(job_id: str, authorization: Optional[str] = Header(default=None)):
    auth(authorization)
    with video_jobs_lock:
        job = video_jobs.get(job_id)
        if not job:
            raise HTTPException(404, "Video worker job not found.")
        return {k: v for k, v in job.items() if k != "result_path"}


@app.get("/generate-video/jobs/{job_id}/result")
def get_video_job_result(job_id: str, authorization: Optional[str] = Header(default=None)):
    auth(authorization)
    with video_jobs_lock:
        job = video_jobs.get(job_id)
        if not job:
            raise HTTPException(404, "Video worker job not found.")
        if job.get("status") != "completed":
            raise HTTPException(409, "Video worker job is not completed.")
        result_path = job.get("result_path")
    if not result_path or not Path(result_path).is_file():
        raise HTTPException(410, "Generated video file is no longer available.")
    return FileResponse(result_path, media_type="video/mp4", filename=f"{job_id}.mp4")
