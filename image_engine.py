import base64
import os
from pathlib import Path

import requests
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from scene_engine import SCENE_JOBS

router = APIRouter(prefix="/api/images", tags=["AI Image Engine"])
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)
WORKER_URL = os.getenv("IMAGE_WORKER_URL", "").rstrip("/")
WORKER_TOKEN = os.getenv("IMAGE_WORKER_TOKEN", "")
TIMEOUT = int(os.getenv("IMAGE_WORKER_TIMEOUT", "300"))


class ImageRequest(BaseModel):
    width: int = Field(default=576, ge=256, le=1024)
    height: int = Field(default=1024, ge=256, le=1536)
    strength: float = Field(default=0.62, ge=0.2, le=0.9)
    generate_character_reference: bool = True
    reference_image_base64: str | None = None


def worker_health():
    if not WORKER_URL:
        return {"success": False, "configured": False,
                "error": "IMAGE_WORKER_URL is not set on the backend."}
    headers = {"Authorization": f"Bearer {WORKER_TOKEN}"} if WORKER_TOKEN else {}
    try:
        response = requests.get(WORKER_URL + "/health", headers=headers, timeout=20)
        response.raise_for_status()
        return {"success": True, "configured": True, "provider": "existing_gpu_worker",
                "worker": response.json()}
    except requests.RequestException as exc:
        return {"success": False, "configured": True, "error": str(exc)}


def worker_call(payload):
    if not WORKER_URL:
        raise RuntimeError("GPU worker is not configured. Set IMAGE_WORKER_URL on the backend service.")
    headers = {"Content-Type": "application/json"}
    if WORKER_TOKEN:
        headers["Authorization"] = f"Bearer {WORKER_TOKEN}"
    try:
        response = requests.post(WORKER_URL + "/generate", json=payload,
                                 headers=headers, timeout=TIMEOUT)
        response.raise_for_status()
        body = response.json()
        if not body.get("success") or not body.get("image_base64"):
            raise RuntimeError(body.get("error", "GPU worker returned no image."))
        try:
            image_bytes = base64.b64decode(body["image_base64"], validate=True)
        except Exception as exc:
            raise RuntimeError("GPU worker returned invalid base64 image data.") from exc
        if not image_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
            raise RuntimeError("GPU worker response is not a valid PNG image.")
        return image_bytes
    except requests.RequestException as exc:
        detail = ""
        if getattr(exc, "response", None) is not None:
            detail = f" Worker response: {exc.response.text[:1000]}"
        raise RuntimeError(f"GPU worker request failed: {exc}.{detail}") from exc


def save_png(data, filename):
    path = OUTPUT_DIR / filename
    path.write_bytes(data)
    return "/outputs/" + filename


def generate_scene_images(job_id: str, data: ImageRequest):
    job = SCENE_JOBS.get(job_id)
    if not job:
        raise HTTPException(404, "Scene job not found.")

    health = worker_health()
    if not health.get("success"):
        raise HTTPException(503, "GPU worker is unavailable: " +
                            health.get("error", "unknown worker error"))

    job["image_generation_status"] = "processing"
    job["image_generation_error"] = None
    job["character_reference_urls"] = {}
    try:
        # Do not feed one shared portrait into every scene. Img2img preserves much
        # of the reference composition, which caused near-identical scene outputs.
        # The current worker has single-image conditioning only; it cannot reliably
        # condition two separate character identities at once.
        completed = 0
        for scene in job["scenes"]:
            scene["image_status"] = "processing"
            action = scene.get("action", "")
            # Keep exclusions aligned with this specific story: it is an ordinary
            # mother-daughter reunion, not a wedding, religious ceremony or crowd scene.
            scene_negative = (
                "wedding, bride, groom, bridal lehenga, bridal saree, mandap, baraat, "
                "wedding guests, wedding garland, religious ceremony, puja, temple ritual, "
                "royal costume, historical costume, crowd, group portrait, extra person, "
                "unrelated man, unrelated woman, elderly woman, very old woman, grandmother, "
                "baby, infant, toddler, child, boy, man, duplicate person, collage, split screen, "
                "poster, typography, letters, subtitles, logo, watermark, cartoon, illustration, "
                "painting, CGI, plastic skin, deformed hands, extra fingers, extra limbs, "
                "distorted face, bad anatomy, blurry, low quality"
            )
            payload = {
                "prompt": scene["image_prompt"],
                "negative_prompt": scene_negative,
                "width": data.width,
                "height": data.height,
                "steps": 4,
                # SDXL Turbo is distilled for very low CFG; retain its validated
                # setting rather than changing sampler behavior without a GPU test.
                "guidance_scale": 2.0,
                # A distinct deterministic seed per scene; no shared img2img reference.
                "seed": 20261202 + int(scene.get("scene_number", completed + 1)),
                "reference_image_base64": None,
            }
            raw = worker_call(payload)
            scene["image_url"] = save_png(
                raw, f"{job_id}_scene_{scene['scene_number']}.png"
            )
            scene["image_status"] = "completed"
            scene["image_error"] = None
            completed += 1

        job["image_generation_status"] = "completed"
        job["images_generated"] = completed
        job["image_provider"] = "existing_gpu_worker"
        job["image_generation_mode"] = "scene_specific_text_to_image"
        job["image_generation_model_settings"] = {"steps": 4, "guidance_scale": 2.0, "model": "stabilityai/sdxl-turbo"}
        job["character_consistency_note"] = (
            "Each scene is generated independently with a scene-specific action-first prompt. "
            "The current SDXL Turbo worker is a fast low-step model and may not obey complex prompts reliably. "
            "Negative prompts are sent with guidance_scale=2.0 to give them a non-zero conditioning effect. "
            "This setting requires a fresh GPU quality test; exact face identity across scenes is not guaranteed."
        )
        return {
            "success": True,
            "job_id": job_id,
            "images_generated": completed,
            "character_reference_urls": {},
            "character_consistency_note": job["character_consistency_note"],
            "provider": "existing_gpu_worker",
            "scenes": job["scenes"],
        }
    except Exception as exc:
        job["image_generation_status"] = "failed"
        job["image_generation_error"] = str(exc)
        for scene in job["scenes"]:
            if scene.get("image_status") == "processing":
                scene["image_status"] = "failed"
                scene["image_error"] = str(exc)
        if isinstance(exc, HTTPException):
            raise
        raise HTTPException(502, f"Image generation failed: {exc}")


@router.get("/health")
def image_health():
    return worker_health()


@router.post("/jobs/{job_id}/generate")
def generate_images(job_id: str, data: ImageRequest):
    return generate_scene_images(job_id, data)
