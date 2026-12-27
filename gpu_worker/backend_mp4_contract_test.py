"""Test the backend MP4 validator without importing the full application."""
import ast
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

source_path = Path(sys.argv[1])
tree = ast.parse(source_path.read_text(encoding="utf-8"))
node = next(
    item for item in tree.body
    if isinstance(item, ast.FunctionDef) and item.name == "validate_rendered_video"
)
module = ast.Module(body=[node], type_ignores=[])
namespace = {
    "Path": Path,
    "re": re,
    "subprocess": subprocess,
    "FFMPEG": "ffmpeg",
}
exec(compile(module, str(source_path), "exec"), namespace)
validate = namespace["validate_rendered_video"]

with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "render.mp4"
    path.write_bytes(b"0000ftyp" + b"x" * 2048)
    details = (
        "Duration: 00:00:12.30, start: 0.000000, bitrate: 1000 kb/s\n"
        "Stream #0:0: Video: h264, yuv420p\n"
        "Stream #0:1: Audio: aac, 44100 Hz"
    )
    with patch("subprocess.run", return_value=SimpleNamespace(stderr=details, returncode=1)):
        result = validate(path, 12.3)
    assert result["has_video"] is True
    assert result["has_audio"] is True
    assert abs(result["duration_seconds"] - 12.3) < 0.01

    no_audio = details.replace("Stream #0:1: Audio: aac, 44100 Hz", "")
    with patch("subprocess.run", return_value=SimpleNamespace(stderr=no_audio, returncode=1)):
        try:
            validate(path, 12.3)
        except RuntimeError as exc:
            assert "no readable audio stream" in str(exc)
        else:
            raise AssertionError("A video without audio was accepted.")

    with patch("subprocess.run", return_value=SimpleNamespace(stderr=details, returncode=1)):
        try:
            validate(path, 30.0)
        except RuntimeError as exc:
            assert "duration mismatch" in str(exc)
        else:
            raise AssertionError("A mismatched video duration was accepted.")

print("PASS: backend final MP4 audio/video/duration validation")
