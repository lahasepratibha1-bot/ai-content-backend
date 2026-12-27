"""End-to-end CUDA smoke test for SDXL Turbo text-to-image AND image-to-image.

Run inside the GPU worker environment:
    python gpu_smoke_test.py

This intentionally requires a real CUDA GPU and writes two PNG files.
"""
import gc
import time
from pathlib import Path

import torch
from PIL import Image

import main as worker


def validate_image(image, label):
    if not isinstance(image, Image.Image):
        raise RuntimeError(f"{label}: pipeline did not return a PIL image")
    if image.width < 256 or image.height < 256:
        raise RuntimeError(f"{label}: image dimensions are unexpectedly small")
    return image


def main():
    if not torch.cuda.is_available():
        raise SystemExit("FAIL: CUDA GPU is not available; this test requires a real GPU.")

    props = torch.cuda.get_device_properties(0)
    free_before, total = torch.cuda.mem_get_info(0)
    print(f"GPU: {props.name}")
    print(f"VRAM total: {total / (1024 ** 3):.2f} GB")
    print(f"VRAM free before load: {free_before / (1024 ** 3):.2f} GB")
    print(f"Image model: {worker.IMAGE_MODEL_ID}")

    generator = torch.Generator(device="cuda").manual_seed(20261227)
    started = time.time()
    worker.load_image_models()
    with torch.inference_mode():
        base_result = worker.image_pipe(
            prompt="Photorealistic portrait of one Indian woman in a simple green cotton saree, neutral home background, natural light",
            width=512,
            height=768,
            num_inference_steps=4,
            guidance_scale=0.0,
            generator=generator,
        )
    base_image = validate_image(base_result.images[0], "text-to-image")
    base_path = Path(__file__).resolve().parent / "gpu_smoke_text2img.png"
    base_image.save(base_path, format="PNG")
    text_seconds = time.time() - started
    print(f"PASS: text-to-image generated {base_image.size} in {text_seconds:.1f}s")

    # Test the exact reference-conditioned path used by the API.
    started = time.time()
    worker.load_image_to_image_model()
    generator = torch.Generator(device="cuda").manual_seed(20261228)
    with torch.inference_mode():
        ref_result = worker.image_to_image_pipe(
            prompt="The same Indian woman in the same green cotton saree, standing beside an open doorway, photorealistic natural light",
            negative_prompt="extra people, text, watermark, cartoon",
            image=base_image.resize((512, 768)),
            strength=0.35,
            num_inference_steps=4,
            guidance_scale=0.0,
            generator=generator,
        )
    ref_image = validate_image(ref_result.images[0], "image-to-image")
    ref_path = Path(__file__).resolve().parent / "gpu_smoke_img2img.png"
    ref_image.save(ref_path, format="PNG")
    img2img_seconds = time.time() - started

    if not base_path.exists() or base_path.stat().st_size < 1024:
        raise RuntimeError("Text-to-image PNG missing or too small.")
    if not ref_path.exists() or ref_path.stat().st_size < 1024:
        raise RuntimeError("Image-to-image PNG missing or too small.")

    free_after, _ = torch.cuda.mem_get_info(0)
    print("PASS: text-to-image AND reference-conditioned image-to-image both generated valid PNGs.")
    print(f"Text-to-image: {text_seconds:.1f}s; image-to-image: {img2img_seconds:.1f}s")
    print(f"VRAM free after tests: {free_after / (1024 ** 3):.2f} GB")
    print(f"Outputs: {base_path}, {ref_path}")


if __name__ == "__main__":
    main()
