"""Evaluate Qwen3.5 small VLM variants (0.8B, 2B, 4B) on agriculture tests on a GPU.

Runs on Modal so we don't hit the local root-locked venv / MPS slowness.

Usage: modal run pipeline/eval_vlm_modal.py
"""

import modal

VOL = modal.Volume.from_name("agriworld-eval", create_if_missing=True)
MOUNT = "/eval"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch", "torchvision", "accelerate", "pillow", "num2words",
        # Qwen3.5 needs a very recent transformers (>=5.x for the Gated DeltaNet arch)
        "transformers>=5.14.1",
        # flash-linear-attention is the fast path for Qwen3.5 Gated DeltaNet
        # (CUDA only — Modal gives us a real GPU)
        "flash-linear-attention[cuda]",
    )
    # run_command for flash-linear-attention may need a CUDA-capable torch wheel; 
    # if the [cuda] extra fails, we fall back to the torch implementation which still runs.
)

app = modal.App("agriworld-vlm-eval")

TEXT_TESTS = [
    "What does GDD mean in agriculture, and what is it used for? Give the correct term.",
    "A maize crop is at ripening stage, soil is already at field capacity. Should you irrigate? Answer yes or no and say why.",
    "Why is water stress during flowering especially damaging to maize yield?",
    "If soil is at wilting point, what does that mean for the crop?",
    "It's week 5 after planting, soil is dry, no rain forecast, crop is at flowering. Is this a good time to irrigate?",
    "A maize leaf has long, cigar-shaped lesions along the veins. What disease is this most likely?",
]


@app.function(image=image, gpu="a10g", cpu=4, timeout=3600, volumes={MOUNT: VOL})
def eval_one(model_id, test_image_path):
    import torch
    from transformers import AutoProcessor, AutoModelForImageTextToText
    from PIL import Image

    print(f"\n{'='*60}\n{model_id}\n{'='*60}", flush=True)
    device = "cuda"
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForImageTextToText.from_pretrained(model_id).to(device)
    model.eval()

    # text tests
    for q in TEXT_TESTS:
        msgs = [{"role": "user", "content": [{"type": "text", "text": q}]}]
        prompt = processor.apply_chat_template(msgs, add_generation_prompt=True)
        inputs = {k: v.to(device) for k, v in processor(text=prompt, return_tensors="pt").items()}
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=80, do_sample=False)
        ans = processor.decode(out[0], skip_special_tokens=True).split("assistant")[-1].strip()
        print(f"Q: {q}\nA: {ans}\n{'-'*40}", flush=True)

    # vision test
    if test_image_path and __import__("os").path.exists(test_image_path):
        print("--- VISION TEST ---", flush=True)
        img = Image.open(test_image_path).convert("RGB")
        msgs = [{"role": "user", "content": [
            {"type": "image"}, {"type": "text", "text": "Is this maize leaf healthy or diseased? Name the disease if diseased."}
        ]}]
        prompt = processor.apply_chat_template(msgs, add_generation_prompt=True)
        inputs = {k: v.to(device) for k, v in processor(images=[img], text=prompt, return_tensors="pt").items()}
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=80, do_sample=False)
        ans = processor.decode(out[0], skip_special_tokens=True).split("assistant")[-1].strip()
        print(f"A: {ans}", flush=True)


@app.local_entrypoint()
def main():
    # mount a test image
    import os
    # upload one test image to the volume first (we'll use an existing maize image)
    img_local = "/Users/apple/Documents/code/python/pytorch-research/agriworld/data/images/img_0.jpg"
    vol_path = "/eval/test_leaf.jpg"
    with VOL.batch_upload() as b:
        if os.path.exists(img_local):
            b.put_file(img_local, "/test_leaf.jpg")

    for model_id in ["Qwen/Qwen3.5-0.8B", "Qwen/Qwen3.5-2B", "Qwen/Qwen3.5-4B"]:
        print(f"Evaluating {model_id} on GPU...", flush=True)
        eval_one.remote(model_id, vol_path)
