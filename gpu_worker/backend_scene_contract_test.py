"""CPU-only contract tests for the rule-based scene planner."""
from scene_engine import SceneRequest, create_scene_plan


def test_mother_daughter_story_scene_actions_and_cast():
    script = (
        "एक माँ हर शाम दरवाज़े की तरफ़ देखती थी। "
        "उसे पता था कि बेटी बड़ी हो गई है और अपनी दुनिया में व्यस्त है। "
        "फिर एक दिन बेटी अचानक घर लौटी। "
        "माँ ने कुछ नहीं कहा, बस उसे कसकर गले लगा लिया। "
        "क्योंकि माँ के लिए बच्चे कभी बड़े नहीं होते।"
    )
    result = create_scene_plan(SceneRequest(script=script, language="hi", target_duration=60))
    scenes = result["job"]["scenes"]
    assert len(scenes) == 5, [s["scene_text"] for s in scenes]
    assert [s["action"] for s in scenes] == [
        "waiting",
        "daughter_busy_growing_up",
        "welcoming_at_door",
        "reunion_hug",
        "reflective_mother",
    ]
    assert scenes[0]["character_ids"] == ["mother"]
    assert scenes[1]["character_ids"] == ["daughter"]
    assert set(scenes[2]["character_ids"]) == {"mother", "daughter"}
    assert set(scenes[3]["character_ids"]) == {"mother", "daughter"}
    assert scenes[4]["character_ids"] == ["mother"]
    for scene in scenes:
        assert scene["image_prompt"]
        assert scene["motion_prompt"]
        assert scene["scene_number"] >= 1


def test_explicit_character_description_applies_to_mother_profile():
    result = create_scene_plan(
        SceneRequest(
            script="माँ दरवाज़े पर इंतज़ार कर रही थी।",
            character_description="Indian mother with short silver hair and a maroon saree",
        )
    )
    profile = result["job"]["character_profiles"]["mother"]
    assert "short silver hair" in profile
    assert "maroon saree" in profile
    assert "short silver hair" in result["job"]["scenes"][0]["image_prompt"]
    assert "maroon saree" in result["job"]["scenes"][0]["image_prompt"]


if __name__ == "__main__":
    test_mother_daughter_story_scene_actions_and_cast()
    test_explicit_character_description_applies_to_mother_profile()
    print("PASS: scene planner action, cast and character-description contracts")
