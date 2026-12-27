import base64
import io
import os

from PIL import Image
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
    width: int = Field(default=512, ge=256, le=1024)
    height: int = Field(default=768, ge=256, le=1536)
    strength: float = Field(default=0.62, ge=0.2, le=0.9)
    generate_character_reference: bool = True
    reference_image_base64: str | None = None


def worker_health():
    if not WORKER_URL:
        return {"success": False, "configured": False,
                "error": "IMAGE_WORKER_URL is not set on the backend."}
    headers = {"bypass-tunnel-reminder": "true"}
    if WORKER_TOKEN:
        headers["Authorization"] = f"Bearer {WORKER_TOKEN}"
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
    headers = {"Content-Type": "application/json", "bypass-tunnel-reminder": "true"}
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
        try:
            with Image.open(io.BytesIO(image_bytes)) as image:
                image.verify()
        except Exception as exc:
            raise RuntimeError("GPU worker returned a corrupted PNG image.") from exc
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
    references = {}
    try:
        # Build reusable visual anchors first. The worker supports one img2img
        # reference per request, so use a dedicated mother, daughter, and duo
        # reference according to each scene's character_ids.
        if data.generate_character_reference:
            reference_specs = {
                "mother": (
                    "One Indian woman age 50, mature not elderly, dark hair in a low bun, "
                    "bottle-green cotton saree, minimal jewelry, full body, neutral home background, "
                    "photorealistic live-action portrait, vertical 9:16."
                ),
                "daughter": (
                    "One Indian woman age 24, youthful adult face, long dark hair, "
                    "light-blue cotton kurta and white dupatta, minimal jewelry, full body, "
                    "neutral street background, photorealistic live-action portrait, vertical 9:16."
                ),
            }
            for key, prompt in reference_specs.items():
                ref_payload = {
                    "prompt": prompt,
                    "negative_prompt": "extra people, elderly, child, wedding, bridal, text, watermark, cartoon, deformed face",
                    "width": data.width,
                    "height": data.height,
                    "steps": 4,
                    "guidance_scale": 0.0,
                    "seed": 20261220 + len(references),
                    "reference_image_base64": None,
                }
                ref_bytes = worker_call(ref_payload)
                references[key] = base64.b64encode(ref_bytes).decode("utf-8")
                job["character_reference_urls"][key] = save_png(
                    ref_bytes, f"{job_id}_reference_{key}.png"
                )


        completed = 0
        for scene in job["scenes"]:
            scene["image_status"] = "processing"
            ids = set(scene.get("character_ids", []))
            # Use the scene planner's own composition. Avoid conditioning
            # two-person scenes on a crude side-by-side portrait collage.
            if ids == {"mother", "daughter"}:
                reference = None
            elif "mother" in ids and "mother" in references:
                reference = references["mother"]
            elif "daughter" in ids and "daughter" in references:
                reference = references["daughter"]
            else:
                reference = None

            prompt = scene.get("image_prompt") or (
                "Photorealistic candid live-action Indian family scene, natural expression, "
                "realistic anatomy, medium-wide framing."
            )
            prompt += " Documentary-style natural light, believable everyday Indian setting."
            payload = {
                "prompt": prompt,
                "negative_prompt": "",
                "width": data.width,
                "height": data.height,
                "steps": 4,
                "guidance_scale": 0.0,
                "seed": 20261202 + int(scene.get("scene_number", completed + 1)),
                "reference_image_base64": reference,
                "strength": min(data.strength, 0.3) if reference else data.strength,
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
        job["image_generation_mode"] = "character_reference_img2img"
        job["image_generation_model_settings"] = {
            "steps": 4, "guidance_scale": 0.0,
            "strength": min(data.strength, 0.4),
            "model": "stabilityai/sdxl-turbo"
        }
        job["character_consistency_note"] = (
            "Separate character references are used for single-character scenes. "
            "Two-character scenes use the planner composition without a distorted collage reference. "
            "SDXL Turbo does not guarantee exact face identity across scenes."
        )
        return {
            "success": True,
            "job_id": job_id,
            "images_generated": completed,
            "character_reference_urls": job["character_reference_urls"],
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
