import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from transformers import AutoProcessor, AutoModelForImageTextToText

# The exact cases where SmolVLM2 failed earlier + our key agronomy knowledge tests
TEXT_TESTS = [
    # The SmolVLM2 failure: it defined GDD as "Grain Dilution Factor"
    "What does GDD mean in agriculture, and what is it used for? Give the correct term.",
    # SmolVLM2 failure: recommended irrigation at ripening stage
    "A maize crop is at ripening stage, soil is already at field capacity. Should you irrigate? Answer yes or no and say why.",
    # Core agronomy reasoning
    "Why is water stress during flowering especially damaging to maize yield?",
    "If soil is at wilting point, what does that mean for the crop?",
    # Decision reasoning
    "It's week 5 after planting, soil is dry, no rain forecast, crop is at flowering. Is this a good time to irrigate?",
    # Image-understanding test with a disease description (text-only now; image comes later)
    "A maize leaf has long, cigar-shaped lesions along the veins. What disease is this most likely?",
]


def eval_text(model, processor, device="cpu"):
    for q in TEXT_TESTS:
        messages = [{"role": "user", "content": [{"type": "text", "text": q}]}]
        prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
        inputs = processor(text=prompt, return_tensors="pt").to(device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=60, do_sample=False)
        ans = processor.decode(out[0], skip_special_tokens=True).split("assistant")[-1].strip()
        print(f"Q: {q}\nA: {ans}\n{'-'*40}", flush=True)


def eval_image(model, processor, device="cpu"):
    from PIL import Image
    img = Image.open("data/images/img_0.jpg") if os.path.exists("data/images/img_0.jpg") else None
    if img is None:
        print("(no test image found)")
        return
    print("\n--- VISION TEST (crop leaf image) ---")
    messages = [{"role": "user", "content": [
        {"type": "image"},
        {"type": "text", "text": "Is this maize leaf healthy or diseased? Name the disease if diseased."}
    ]}]
    prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
    inputs = processor(images=[img], text=prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=60, do_sample=False)
    ans = processor.decode(out[0], skip_special_tokens=True).split("assistant")[-1].strip()
    print(f"A: {ans}", flush=True)


def main():
    model_id = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen3.5-0.8B"
    device = "cpu"  # avoid MPS OOM on 4B
    print(f"\n{'='*60}\n{model_id}\n{'='*60}", flush=True)
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForImageTextToText.from_pretrained(model_id)
    model.to(device).eval()
    eval_text(model, processor, device)
    eval_image(model, processor, device)


if __name__ == "__main__":
    main()