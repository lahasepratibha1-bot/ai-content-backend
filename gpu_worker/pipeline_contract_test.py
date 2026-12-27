"""CPU-only contract tests for prompt fitting and SDXL Turbo request handling."""
from types import SimpleNamespace

import main


class FakeTokenizer:
    model_max_length = 77

    def __call__(self, prompt, truncation, max_length, add_special_tokens):
        words = prompt.split()
        return SimpleNamespace(input_ids=words[:max_length])

    def decode(self, input_ids, skip_special_tokens=True):
        return " ".join(input_ids)


def test_prompt_is_explicitly_limited_to_77_tokens():
    pipe = SimpleNamespace(tokenizer=FakeTokenizer(), tokenizer_2=FakeTokenizer())
    prompt = " ".join(f"token{i}" for i in range(130))
    fitted = main.fit_prompt_to_sdxl(prompt, pipe)
    assert len(fitted.split()) == 77, len(fitted.split())
    assert fitted.split()[0] == "token0"
    assert fitted.split()[-1] == "token76"


def test_short_prompt_is_preserved():
    pipe = SimpleNamespace(tokenizer=FakeTokenizer(), tokenizer_2=FakeTokenizer())
    prompt = "Indian mother waiting at the front door"
    assert main.fit_prompt_to_sdxl(prompt, pipe) == prompt


def test_wan_video_request_rejects_invalid_frame_count_and_dimensions():
    from pydantic import ValidationError
    for kwargs in (
        {"num_frames": 34},
        {"width": 481, "height": 832},
    ):
        try:
            main.VideoRequest(prompt="A moving cinematic scene", **kwargs)
        except ValidationError:
            pass
        else:
            raise AssertionError(f"Invalid Wan request was accepted: {kwargs}")
    valid = main.VideoRequest(prompt="A moving cinematic scene", width=480, height=832, num_frames=33)
    assert valid.num_frames == 33


def test_health_reports_gpu_capability_separately_from_loaded_models():
    info = main.health()
    assert info["status"] == "healthy"
    assert "image_generation_supported" in info
    assert "video_generation_supported" in info
    assert info["video_generation_available"] is False
    assert info["video_model"] == main.VIDEO_MODEL_ID
    assert info["models_loaded"]["image"] is False
    assert info["models_loaded"]["video"] is False




if __name__ == "__main__":
    test_prompt_is_explicitly_limited_to_77_tokens()
    test_short_prompt_is_preserved()
    test_health_reports_gpu_capability_separately_from_loaded_models()
    test_wan_video_request_rejects_invalid_frame_count_and_dimensions()
    print("PASS: prompt context and worker health contract tests")
