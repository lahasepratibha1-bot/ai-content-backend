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



def test_final_mp4_validation_requires_audio_video_and_matching_duration():
    import tempfile
    from pathlib import Path
    from unittest.mock import patch

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "render.mp4"
        path.write_bytes(b"0000ftyp" + b"x" * 2048)
        details = (
            "Duration: 00:00:12.30, start: 0.000000, bitrate: 1000 kb/s\\n"
            "Stream #0:0: Video: h264, yuv420p\\n"
            "Stream #0:1: Audio: aac, 44100 Hz"
        )
        with patch("main.subprocess.run", return_value=SimpleNamespace(stderr=details, returncode=1)):
            result = main.validate_rendered_video(path, 12.3)
        assert result["has_video"] is True
        assert result["has_audio"] is True
        assert abs(result["duration_seconds"] - 12.3) < 0.01

        no_audio = details.replace("Stream #0:1: Audio: aac, 44100 Hz", "")
        with patch("main.subprocess.run", return_value=SimpleNamespace(stderr=no_audio, returncode=1)):
            try:
                main.validate_rendered_video(path, 12.3)
            except RuntimeError as exc:
                assert "no readable audio stream" in str(exc)
            else:
                raise AssertionError("A video without an audio stream was accepted.")

        with patch("main.subprocess.run", return_value=SimpleNamespace(stderr=details, returncode=1)):
            try:
                main.validate_rendered_video(path, 30.0)
            except RuntimeError as exc:
                assert "duration mismatch" in str(exc)
            else:
                raise AssertionError("A mismatched video duration was accepted.")


if __name__ == "__main__":
    test_prompt_is_explicitly_limited_to_77_tokens()
    test_short_prompt_is_preserved()
    test_health_reports_gpu_capability_separately_from_loaded_models()
    test_wan_video_request_rejects_invalid_frame_count_and_dimensions()
    test_final_mp4_validation_requires_audio_video_and_matching_duration()
    print("PASS: prompt context and worker health contract tests")
