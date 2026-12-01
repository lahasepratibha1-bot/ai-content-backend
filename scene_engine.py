import re
import uuid
from datetime import datetime, timezone
from typing import Dict, Any, List

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, field_validator


router = APIRouter(prefix="/api/scenes", tags=["AI Scene Engine"])
SCENE_JOBS: Dict[str, Dict[str, Any]] = {}


class SceneRequest(BaseModel):
    script: str = Field(min_length=1, max_length=50000)
    language: str = "hi"
    video_format: str = "shorts"
    character_description: str = ""
    visual_style: str = "cinematic realistic"
    target_duration: int = Field(default=60, ge=5, le=3600)

    @field_validator("script")
    @classmethod
    def validate_script(cls, value):
        value = value.strip()
        if not value:
            raise ValueError("Script cannot be empty.")
        return value

    @field_validator("language")
    @classmethod
    def validate_language(cls, value):
        value = value.lower().strip()
        if value not in ["hi", "mr", "en"]:
            raise ValueError("Supported languages: hi, mr, en")
        return value

    @field_validator("video_format")
    @classmethod
    def validate_video_format(cls, value):
        value = value.lower().strip()
        if value not in ["shorts", "landscape"]:
            raise ValueError("Format must be shorts or landscape")
        return value


def split_sentences(script: str) -> List[str]:
    parts = re.split(r"(?<=[.!?।॥])\s+|\n+", script.strip())
    return [part.strip() for part in parts if part.strip()]


def detect_characters(script: str, supplied_description: str) -> Dict[str, str]:
    """Conservative keyword-based character hints; not an LLM character detector."""
    s = script.lower()
    profiles: Dict[str, str] = {}
    base = supplied_description.strip()

    mother_terms = ["माँ", "मां", "माता", "आई", "mother", "mom"]
    daughter_terms = ["बेटी", "मुलगी", "daughter"]
    father_terms = ["पिता", "पापा", "बाबा", "वडील", "father", "dad"]
    son_terms = ["बेटा", "मुलगा", "son"]
    if any(term in s for term in mother_terms):
        profiles["mother"] = base or "A 48-52 year old contemporary Indian mother, mature face with subtle smile lines, dark hair tied in a simple low bun, wearing a plain everyday bottle-green cotton saree with a narrow border, minimal jewelry, no bridal styling"
    if any(term in s for term in daughter_terms):
        profiles["daughter"] = "A 22-25 year old contemporary Indian daughter, clearly younger than her mother, youthful face, long dark hair, wearing an everyday light-blue cotton kurta and simple white dupatta, minimal jewelry, no bridal styling"
    if any(term in s for term in father_terms):
        profiles["father"] = "Indian father; age, clothing and appearance are not specified by the script"
    if any(term in s for term in son_terms):
        profiles["son"] = "Son; age, clothing and appearance are not specified by the script"

    if not profiles:
        profiles["main_character"] = base or "A realistic Indian story character; appearance not specified"
    return profiles


def characters_for_scene(text: str, profiles: Dict[str, str]) -> List[str]:
    s = text.lower()
    aliases = {
        "mother": ["माँ", "मां", "माता", "आई", "mother", "mom"],
        "daughter": ["बेटी", "मुलगी", "daughter"],
        "father": ["पिता", "पापा", "बाबा", "वडील", "father", "dad"],
        "son": ["बेटा", "मुलगा", "son"],
    }
    found = [name for name, terms in aliases.items()
             if name in profiles and any(term in s for term in terms)]

    # Relationship actions often imply both people even if the sentence names only one.
    reunion_terms = ["गले लगा", "गले मिली", "लिपट", "मिलने", "लौटी", "लौटा",
                     "घर आई", "घर आया", "hug", "reunited", "returned home"]
    if any(term in s for term in reunion_terms):
        if "mother" in profiles and "daughter" in profiles:
            found = ["mother", "daughter"]

    if not found:
        found = list(profiles.keys())
    return found


def detect_emotion(text: str) -> str:
    s = text.lower()
    if any(x in s for x in ["खुशी के आंसू", "खुशी के आँसू", "खुशी", "मुस्कुर", "हैप्पी", "happy", "smile"]):
        return "happy"
    if any(x in s for x in ["रोई", "रोया", "दुख", "उदास", "आंसू", "आँसू", "sad", "cry", "रडली", "रडला"]):
        return "sad"
    if any(x in s for x in ["गुस्सा", "चिल्ला", "नाराज", "रागाव", "रागाने", "angry"]):
        return "angry"
    if any(x in s for x in ["डर", "घबर", "डरी", "डरा", "भीती", "scared"]):
        return "fear"
    if any(x in s for x in ["प्यार", "मां", "माँ", "आई", "बेटी", "गले लगा", "प्रेम", "love", "mother", "daughter"]):
        return "love"
    return "natural"


def detect_action(text: str) -> str:
    s = text.lower()
    rules = [
        ("reunion_hug", ["गले लगा", "गले मिली", "लिपट", "hug", "reunited", "गले लगकर"]),
        ("welcoming_at_door", ["लौटी", "लौटा", "घर आई", "घर आया", "घर लौटी", "घर लौटा", "returned home"]),
        ("waiting", ["इंतजार", "इंतज़ार", "प्रतीक्षा", "वाट पाह", "राह देख", "देखती थी", "देखती रहती", "दरवाज़े की तरफ", "दरवाजे की तरफ", "waiting"]),
        ("daughter_busy_growing_up", ["बड़ी हो गई", "बड़ी हो गयी", "अपनी दुनिया में व्यस्त", "busy with her own life"]),
        ("reflective_mother", ["बच्चे कभी बड़े नहीं होते", "कभी बड़े नहीं होते", "माँ के लिए बच्चे", "मां के लिए बच्चे"]),
        ("writing", ["पत्र लिख", "लिहिते", "writes a letter", "writing a letter"]),
        ("sitting", ["बैठी", "बैठता", "बैठकर", "बसली", "बसतो", "sits", "sitting"]),
        ("walking", ["चलती", "चला", "गई", "गया", "चालली", "गेली", "walking", "walks"]),
        ("waking_up", ["उठी", "उठा", "जागी", "जागा", "उठती"]),
        ("cooking", ["खाना बनाती", "खाना बनाता", "स्वयंपाक", "cooking"]),
        ("crying", ["रोई", "रोया", "रोने", "रडली", "रडला", "crying"]),
        ("smiling", ["मुस्कुर", "हंसी", "हँसी", "हसली", "हसला", "smile"]),
        ("speaking", ["बोली", "बोला", "कहा", "पूछा", "म्हणाली", "म्हणाला", "सांगितले"]),
        ("working", ["काम करती", "काम करता", "काम करते", "काम करत", "working"]),
    ]
    for action, words in rules:
        if any(word in s for word in words):
            return action
    return "natural_action"


def detect_location(text: str, action: str) -> str:
    s = text.lower()
    if any(x in s for x in ["दरवाजा", "दरवाज़ा", "घर लौटी", "घर लौटा", "घर आई", "घर आया", "door", "returned home"]):
        return "At the entrance of a modest Indian family home"
    if any(x in s for x in ["खिड़की", "खिडकी", "window", "बारिश", "पाऊस", "rain"]):
        return "Inside the family home beside a window"
    if any(x in s for x in ["बगीचा", "गार्डन", "garden", "पार्क", "park"]):
        return "A garden or park"
    if action == "waiting":
        return "Inside a modest Indian family home, beside the front doorway, looking out toward the lane"
    if action == "reunion_hug":
        return "At the entrance of the family home"
    if action == "daughter_busy_growing_up":
        return "A quiet urban street where the young adult daughter is walking"
    if action == "reflective_mother":
        return "Inside the family home, near the front doorway"
    return "A story-appropriate Indian home or environment; exact location is not specified"


def scene_composition(action: str, location: str):
    if action == "waiting":
        return (
            "ONE woman only: the middle-aged mother stands alone INSIDE her ordinary modest modern Indian home, "
            "beside the open front door, quietly looking out through the doorway toward the empty lane. "
            "Show the door frame, simple lived-in interior and some of her full body. Candid everyday moment, "
            "not a posed portrait. No other person is present."
        ), "Medium-wide eye-level shot, three-quarter view"
    if action == "daughter_busy_growing_up":
        return (
            "ONE young adult woman only: the daughter walks alone along an ordinary present-day Indian residential street, "
            "wearing a light-blue everyday kurta and white dupatta, carrying a simple shoulder bag, looking ahead, "
            "captured mid-stride in a full-body candid street photograph. Modern homes and parked scooters in background. "
            "No wedding clothes, no ceremony, no other people."
        ), "Three-quarter full-body street-level tracking shot"
    if action == "reflective_mother":
        return (
            "ONE woman only: the middle-aged mother in her plain bottle-green cotton saree stands alone just inside her home "
            "after the reunion, looking toward the doorway with a peaceful emotional smile. Show the open doorway and "
            "ordinary home interior in a medium-wide candid frame. No daughter or other person visible."
        ), "Medium-wide profile shot with doorway visible"
    if action == "welcoming_at_door":
        return (
            "EXACTLY TWO women, and no one else: the young adult daughter in a light-blue everyday kurta and white dupatta "
            "has just arrived from the lane and is stepping through the open front door; her middle-aged mother in a "
            "plain bottle-green cotton saree stands inside, turning toward her with a surprised welcoming expression. "
            "Show the doorway and both women from knees up. Contemporary ordinary Indian home, candid real-life moment."
        ), "Medium-wide two-person eye-level doorway shot"
    if action == "reunion_hug":
        return (
            "EXACTLY TWO women, and no one else: the middle-aged mother in a plain bottle-green cotton saree and her "
            "young adult daughter in a light-blue kurta and white dupatta are actually hugging tightly at the open home door. "
            "Both pairs of arms visibly wrap around each other; show the embrace clearly from a three-quarter side angle, "
            "both faces partly visible and upper bodies visible. This is an intimate everyday family reunion, not a ceremony."
        ), "Medium-wide two-person eye-level shot"
    if action == "walking":
        return (
            "Three-quarter or full-body environmental shot showing the subject walking, "
            "with natural posture, visible hands and relevant surroundings."
        ), "Three-quarter full-body tracking shot at eye level"
    if action == "writing":
        return (
            "Medium-wide seated composition at a table, both forearms and hands visible writing "
            "on a letter, with the tabletop and letter clearly visible."
        ), "Medium-wide seated shot, eye-level three-quarter angle"
    if action == "sitting":
        return (
            "Medium-wide seated composition with the subject and relevant room environment visible."
        ), "Medium-wide seated profile three-quarter shot"
    return (
        f"Medium-wide cinematic shot showing the relevant action in {location}; "
        "show head, shoulders and upper torso with realistic proportions and visible surroundings."
    ), "Cinematic medium-wide shot at eye level"


def create_scene_plan(data: SceneRequest):
    texts = split_sentences(data.script)
    if not texts:
        raise HTTPException(status_code=400, detail="No scenes could be created from the script.")

    job_id = str(uuid.uuid4())
    profiles = detect_characters(data.script, data.character_description)
    character_summary = "; ".join(f"{name}: {description}" for name, description in profiles.items())
    ratio = "9:16 vertical portrait" if data.video_format == "shorts" else "16:9 horizontal landscape"
    scenes = []

    for index, text in enumerate(texts, start=1):
        action = detect_action(text)
        emotion = detect_emotion(text)
        location = detect_location(text, action)
        scene_character_ids = characters_for_scene(text, profiles)
        scene_character_text = "; ".join(
            f"{name}: {profiles[name]}" for name in scene_character_ids
        )
        composition, camera_direction = scene_composition(action, location)

        prompt = (
            f"Photorealistic candid live-action photograph, contemporary everyday India, {ratio}. "
            f"Scene {index}. Main action: {action}. {composition} "
            f"People in frame: {scene_character_text}. "
            f"Setting: {location}. Story context: {text}. "
            "Natural documentary film still, ordinary present-day home or street, realistic practical lighting, "
            "natural skin texture, believable anatomy, unposed body language. "
            "Only show the people explicitly listed for this scene; do not add anyone else. "
            "No wedding, no bride, no groom, no mandap, no temple, no religious or family ceremony, "
            "no royal or historical costumes, no crowd, no children, no men unless explicitly listed, "
            "no heavy bridal jewelry, no poster, no typography, no text, no logo, no watermark."
        )

        motion_prompt = (
            f"Animate the scene naturally. Action: {action}. Emotion: {emotion}. "
            f"Location: {location}. Story context: {text}. "
            "Use natural eye movement, breathing, subtle gestures and controlled camera motion. "
            "Keep the same character identities and clothing throughout the story."
        )

        duration = max(3, min(10, round(len(text.split()) / 2.5)))
        scenes.append({
            "scene_id": str(uuid.uuid4()),
            "scene_number": index,
            "scene_text": text,
            "duration_seconds": duration,
            "characters": scene_character_text,
            "character_ids": scene_character_ids,
            "action": action,
            "emotion": emotion,
            "location": location,
            "camera_direction": camera_direction,
            "dialogue_or_voiceover": text,
            "image_prompt": prompt,
            "motion_prompt": motion_prompt,
            "image_status": "not_generated",
            "video_status": "not_generated",
            "image_url": None,
            "video_url": None
        })

    job = {
        "job_id": job_id,
        "status": "planned",
        "planner_type": "rule_based_v3_character_scene",
        "language": data.language,
        "video_format": data.video_format,
        "visual_style": data.visual_style,
        "target_duration": data.target_duration,
        "character_description": character_summary,
        "character_profiles": profiles,
        "total_scenes": len(scenes),
        "scenes": scenes,
        "created_at": datetime.now(timezone.utc).isoformat()
    }
    SCENE_JOBS[job_id] = job
    return {"success": True, "message": "Scene plan created successfully", "job": job}


@router.post("/plan")
def plan_scenes(data: SceneRequest):
    return create_scene_plan(data)


@router.get("/jobs")
def get_scene_jobs():
    return {"success": True, "total_jobs": len(SCENE_JOBS), "jobs": list(SCENE_JOBS.values())}


@router.get("/jobs/{job_id}")
def get_scene_job(job_id: str):
    job = SCENE_JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Scene job not found")
    return {"success": True, "job": job}
