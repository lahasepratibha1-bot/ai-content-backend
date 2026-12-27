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
    width: int = Field(default=576, ge=256, le=1024)
    height: int = Field(default=1024, ge=256, le=1536)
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

            # Build the two-person anchor from the SAME mother/daughter identity
            # images instead of generating a third unrelated pair of faces.
            mother_img = Image.open(io.BytesIO(base64.b64decode(references["mother"]))).convert("RGB")
            daughter_img = Image.open(io.BytesIO(base64.b64decode(references["daughter"]))).convert("RGB")
            mother_img = mother_img.resize((data.width, data.height), Image.Resampling.LANCZOS)
            daughter_img = daughter_img.resize((data.width, data.height), Image.Resampling.LANCZOS)
            duo_canvas = Image.new("RGB", (data.width * 2, data.height), (32, 32, 32))
            duo_canvas.paste(mother_img, (0, 0))
            duo_canvas.paste(daughter_img, (data.width, 0))
            duo_image = duo_canvas.resize((data.width, data.height), Image.Resampling.LANCZOS)
            duo_buffer = io.BytesIO()
            duo_image.save(duo_buffer, format="PNG")
            duo_bytes = duo_buffer.getvalue()
            references["duo"] = base64.b64encode(duo_bytes).decode("utf-8")
            job["character_reference_urls"]["duo"] = save_png(
                duo_bytes, f"{job_id}_reference_duo.png"
            )

        completed = 0
        for scene in job["scenes"]:
            scene["image_status"] = "processing"
            ids = set(scene.get("character_ids", []))
            if ids == {"mother", "daughter"} and "duo" in references:
                reference = references["duo"]
            elif "mother" in ids and "mother" in references:
                reference = references["mother"]
            elif "daughter" in ids and "daughter" in references:
                reference = references["daughter"]
            else:
                reference = None

            # Short, action-first prompts stay within SDXL's 77-token CLIP
            # context. Reusable references carry the clothing/identity details.
            action = scene.get("action", "")
            prompt_by_action = {
                "waiting": "One middle-aged Indian mother in a bottle-green cotton saree, alone, standing inside her home beside the open front door, looking out toward the empty lane, full-body candid cinematic photo, natural daylight, vertical 9:16.",
                "daughter_busy_growing_up": "One young adult Indian daughter in a light-blue cotton kurta and white dupatta, alone, walking toward camera on a quiet residential lane, full-body candid cinematic photo, natural daylight, vertical 9:16.",
                "welcoming_at_door": "Exactly two Indian women at a home doorway. The younger daughter in a light-blue kurta and white dupatta has just stepped inside; her middle-aged mother in a bottle-green saree welcomes her. Both faces visible, medium-wide candid photo, vertical 9:16.",
                "reunion_hug": "Exactly two Indian women, the middle-aged mother in a bottle-green saree and her adult daughter in a light-blue kurta with white dupatta, embracing tightly at the open home doorway, both faces partly visible, medium shot, vertical 9:16.",
                "reflective_mother": "Only one middle-aged Indian mother age about 50, not elderly, in a bottle-green cotton saree, alone beside her open doorway, looking toward the lane with a gentle emotional expression, hands empty, medium-wide candid photo, vertical 9:16.",
            }
            prompt = prompt_by_action.get(
                action,
                "Photorealistic candid live-action Indian family scene, natural expression and body language, medium-wide framing, vertical 9:16."
            )
            payload = {
                "prompt": prompt,
                "negative_prompt": "extra people, elderly woman, child, man, wedding, bride, ceremony, crowd, text, watermark, cartoon, deformed face, extra limbs",
                "width": data.width,
                "height": data.height,
                "steps": 4,
                "guidance_scale": 1.5,
                "seed": 20261202 + int(scene.get("scene_number", completed + 1)),
                "reference_image_base64": reference,
                "strength": min(data.strength, 0.55) if reference else data.strength,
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
            "strength": min(data.strength, 0.55),
            "model": "stabilityai/sdxl-turbo"
        }
        job["character_consistency_note"] = (
            "Reusable mother, daughter and duo reference images are generated first. "
            "Each scene is then conditioned on the matching reference using img2img. "
            "This improves visual continuity but does not guarantee exact face identity."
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
