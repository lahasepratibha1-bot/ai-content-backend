"""Real-GPU smoke test for Wan2.1 T2V 1.3B on a portrait Shorts frame.

Run only after the GPU worker dependencies and model access are available:
    python gpu_video_smoke_test.py

This downloads the model on first run and may take considerable time.
"""
import gc
import time
from pathlib import Path

import numpy as np
import torch
from PIL import ImageChops

import main as worker


def main():
    if not torch.cuda.is_available():
        raise SystemExit("FAIL: Wan video smoke test requires a CUDA GPU.")

    info = worker.gpu_info()
    print("GPU capability:", info)
    if not info.get("video_generation_supported"):
        raise SystemExit("FAIL: GPU is below the configured Wan VRAM safety threshold.")

    started = time.time()
    worker.load_video_model()
    print(f"Wan pipeline loaded in {time.time() - started:.1f}s")

    generator = torch.Generator(device="cuda").manual_seed(20261227)
    prompt = (
        "Photorealistic live-action cinematic vertical portrait video, 9:16. "
        "An Indian mother in her early fifties wearing a bottle-green cotton saree "
        "stands at her home doorway and gently opens the door, then smiles with "
        "quiet emotion. Natural body movement, subtle hand movement, realistic face, "
        "warm natural evening light, one continuous shot, no cuts, no text."
    )
    started = time.time()
    with torch.inference_mode():
        result = worker.video_pipe(
            prompt=prompt,
            negative_prompt="cartoon, anime, still image, static, blurry, flicker, text, watermark",
            width=480,
            height=832,
            num_frames=33,
            num_inference_steps=8,
            guidance_scale=5.0,
            generator=generator,
            output_type="pil",
        )
    frames = result.frames[0]
    if len(frames) != 33:
        raise RuntimeError(f"Expected 33 frames, received {len(frames)}")
    if frames[0].size != (480, 832):
        raise RuntimeError(f"Unexpected portrait frame dimensions: {frames[0].size}")
    diffs = [
        np.asarray(ImageChops.difference(frames[0].convert("RGB"), frame.convert("RGB"))).mean()
        for frame in frames[1::8]
    ]
    if not diffs or max(diffs) < 0.5:
        raise RuntimeError("Generated frames appear static; motion validation failed.")

    output_dir = Path(__file__).resolve().parent
    output_path = output_dir / "wan_portrait_gpu_smoke_test.mp4"
    from diffusers.utils import export_to_video
    export_to_video(frames, str(output_path), fps=16)
    data = output_path.read_bytes()
    if len(data) < 10000 or data[4:8] != b"ftyp":
        raise RuntimeError("Wan output is not a valid MP4 file.")
    print(
        f"PASS: Wan generated moving portrait video {frames[0].size}, "
        f"{len(frames)} frames, {len(data)} bytes in {time.time() - started:.1f}s"
    )
    print(f"Frame motion differences: {[round(float(x), 2) for x in diffs]}")
    print(f"Output: {output_path}")
    del result, frames
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
