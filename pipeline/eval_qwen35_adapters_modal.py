"""Evaluate the trained Qwen3.5-0.8B LoRA adapter on Modal against the
previously-failing regression cases plus standard agronomy questions.

Runs the same image as finetune_qwen35_fast_modal.py so the adapter loads
against the exact transformers/peft versions it was trained with.

Usage: modal run pipeline/eval_qwen35_adapters_modal.py
"""

from __future__ import annotations

import modal

MODEL_ID = "Qwen/Qwen3.5-0.8B"
HF_CACHE = "/hf-cache"
HF_CACHE_VOLUME = modal.Volume.from_name("agriworld-qwen35-cache", create_if_missing=True)
OUTPUT_MOUNT = "/outputs"
OUTPUT_VOLUME = modal.Volume.from_name("agriworld-qwen35-adapters", create_if_missing=True)
HF_SECRET = modal.Secret.from_name("huggingface-token")

ADAPTER_NEW = "Daviduche03/qwen3.5-0.8b-agri-fast-lora-v2"
ADAPTER_OLD = "Daviduche03/qwen3.5-0.8b-agri-lora"

# Same image as finetune_qwen35_fast_modal.py so the adapter loads against the
# exact transformers/peft versions it was trained with.
image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu24.04", add_python="3.12")
    .entrypoint([])
    .apt_install("build-essential", "git")
    .pip_install(
        "torch==2.7.1",
        "torchvision==0.22.1",
        "wheel",
        "transformers==5.14.1",
        "accelerate>=1.10.0",
        "datasets>=4.1.0",
        "peft>=0.17.0",
        "huggingface_hub[hf_xet]>=0.34.0",
    )
    .run_commands("python -m pip install --no-build-isolation causal-conv1d==1.6.2.post1")
    .pip_install("flash-linear-attention[cuda]==0.5.1")
    .env({
        "HF_HOME": HF_CACHE,
        "HF_HUB_CACHE": HF_CACHE,
        "HF_HUB_ENABLE_HF_TRANSFER": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    })
)

app = modal.App("agriworld-qwen35-eval")

STANDARD_TESTS = [
    "What does GDD mean in agriculture, and what is it used for? Give the correct term.",
    "A maize crop is at ripening stage, soil is already at field capacity. Should you irrigate? Answer yes or no and say why.",
    "Why is water stress during flowering especially damaging to maize yield?",
    "If soil is at wilting point, what does that mean for the crop?",
    "It's week 5 after planting, soil is dry, no rain forecast, crop is at flowering. Is this a good time to irrigate?",
    "A maize leaf has long, cigar-shaped lesions along the veins. What disease is this most likely?",
]

REGRESS = [
    ("lodging", "How can wind damage to young wheat be mitigated after a storm uprooted or flattened plants?"),
    ("nematode", "My alfalfa plants are stunted with yellowing and small, deformed new leaves. The roots show galls. What is the cause?"),
    ("fusarium", "My banana plants show sudden wilting and yellowing of leaves. The pseudostem shows streaks. What should I do?"),
    ("lodging", "Strong winds just lodged half my wheat crop. How can I assess damage and minimize losses?"),
    ("lodging", "My wheat crop lodged completely after a heavy rain, with stems bent or broken at the base. What should I do?"),
    ("lodging", "After a heavy rain, my 40-acre wheat field has many plants lodged flat on the ground. What are my options?"),
    ("lodging", "What strategies can be employed to manage lodging in cereals after a storm?"),
    ("lodging", "What are the best post-hailstorm recovery practices for a winter wheat field?"),
    ("lodging", "High winds have lodged a wheat crop. What post-storm actions should be taken to minimize yield loss?"),
    ("lodging", "How should a grower manage a high-wind event that has caused lodging in wheat just before harvest?"),
    ("fusarium", "My banana plants suddenly wilt and turn yellow, with dark streaks visible in the pseudostem. How should I respond?"),
    ("lodging", "How can growers prepare for and respond to a sudden windstorm that lodges cereal crops?"),
    ("lodging", "Strong winds have lodged mature wheat. How should a farmer assess and rectify the situation?"),
    ("lodging", "How can farmers respond to crop lodging caused by severe winds in cereals like wheat?"),
]

FORBIDDEN: dict[str, tuple[str, ...]] = {
    "lodging": ("lift", "stake", "straighten", "prop up", "propp"),
    "fusarium": ("benomyl", "gros michel"),
    "nematode": ("virus", "aphid"),
}


def _load(adapter_id: str | None):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor

    processor = AutoProcessor.from_pretrained(adapter_id or MODEL_ID)
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    if adapter_id:
        model = PeftModel.from_pretrained(model, adapter_id)
    return model.to("cuda").eval(), processor


def _ask(model, processor, question: str, max_new=110) -> str:
    import torch

    msgs = [{"role": "user", "content": [{"type": "text", "text": question}]}]
    prompt = processor.apply_chat_template(msgs, add_generation_prompt=True)
    inputs = {k: v.to("cuda") for k, v in processor(text=prompt, return_tensors="pt").items()}
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new,
            do_sample=False,
            eos_token_id=processor.tokenizer.eos_token_id,
        )
    return processor.decode(out[0], skip_special_tokens=True).split("assistant")[-1].strip()


@app.function(
    image=image,
    gpu="a10g",
    cpu=4,
    timeout=90 * 60,
    secrets=[HF_SECRET],
    volumes={HF_CACHE: HF_CACHE_VOLUME, OUTPUT_MOUNT: OUTPUT_VOLUME},
)
def eval_model(adapter_id: str | None):
    label = adapter_id or "BASE"
    print(f"\n{'='*64}\n{label}\n{'='*64}", flush=True)
    model, processor = _load(adapter_id)

    print("\n--- STANDARD TESTS ---", flush=True)
    for q in STANDARD_TESTS:
        print(f"Q: {q}\nA: {_ask(model, processor, q)}\n{'-'*40}", flush=True)

    print("\n--- REGRESSION TESTS (fix-pass rows) ---", flush=True)
    for cls, q in REGRESS:
        ans = _ask(model, processor, q)
        forbidden = [w for w in FORBIDDEN[cls] if w.lower() in ans.lower()]
        flag = "  <<< VIOLATION: " + ", ".join(forbidden) if forbidden else ""
        print(f"[{cls}] Q: {q}\nA: {ans}{flag}\n{'-'*40}", flush=True)


@app.function(
    image=image,
    gpu="a10g",
    cpu=4,
    timeout=3 * 60 * 60,
    secrets=[HF_SECRET],
    volumes={HF_CACHE: HF_CACHE_VOLUME, OUTPUT_MOUNT: OUTPUT_VOLUME},
)
def run_all():
    for adapter_id in [None, ADAPTER_OLD, ADAPTER_NEW]:
        eval_model.remote(adapter_id)


@app.function(
    image=image,
    gpu="a10g",
    cpu=4,
    timeout=3 * 60 * 60,
    secrets=[HF_SECRET],
    volumes={HF_CACHE: HF_CACHE_VOLUME, OUTPUT_MOUNT: OUTPUT_VOLUME},
)
def run_new():
    eval_model.remote(ADAPTER_NEW)


@app.function(
    image=image,
    gpu="a10g",
    cpu=4,
    timeout=60 * 60,
    secrets=[HF_SECRET],
    volumes={HF_CACHE: HF_CACHE_VOLUME, OUTPUT_MOUNT: OUTPUT_VOLUME},
)
def diagnose(adapter_id: str = ADAPTER_NEW):
    """Inspect WHY the new adapter produces degenerate multi-turn output.

    Decodes with special tokens kept, checks raw token stream for <|im_end|>
    and EOS, and times single-request decode (tokens/sec).
    """
    import time
    import torch

    label = adapter_id or "BASE"
    print(f"\n{'='*64}\nDIAGNOSE {label}\n{'='*64}", flush=True)
    model, processor = _load(adapter_id)
    tok = processor.tokenizer
    print("eos_token:", repr(tok.eos_token), "| pad:", repr(tok.pad_token),
          "| eos_id:", tok.eos_token_id, flush=True)

    tests = [
        "What does GDD mean in agriculture, and what is it used for? Give the correct term.",
        "My wheat crop lodged completely after a heavy rain, with stems bent or broken at the base. What should I do?",
    ]
    for q in tests:
        msgs = [{"role": "user", "content": [{"type": "text", "text": q}]}]
        prompt = processor.apply_chat_template(msgs, add_generation_prompt=True)
        print(f"\n--- PROMPT (raw) ---\n{repr(prompt)}\n", flush=True)
        inputs = {k: v.to("cuda") for k, v in processor(text=prompt, return_tensors="pt").items()}

        # 1) raw generation with special tokens visible
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=150, do_sample=False)
        full = out[0].tolist()
        print(f"prompt_len={inputs['input_ids'].shape[1]}  gen_len={len(full)}", flush=True)
        print("RAW DECODE:", flush=True)
        print(processor.decode(out[0], skip_special_tokens=False), flush=True)
        eos_count = sum(1 for t in full if t == tok.eos_token_id)
        print(f"eos_id_hits={eos_count}  last_token_id={full[-1]}", flush=True)

        # 2) timing over 3 fresh decodes (after warm-up of first call)
        times = []
        tokens = []
        for _ in range(3):
            t0 = time.perf_counter()
            with torch.no_grad():
                o2 = model.generate(**inputs, max_new_tokens=120, do_sample=False)
            dt = time.perf_counter() - t0
            nt = o2.shape[-1] - inputs["input_ids"].shape[-1]
            times.append(dt)
            tokens.append(nt)
        print(f"decode: avg={sum(times)/3:.2f}s, n_tokens_avg={sum(tokens)/3:.0f}, "
              f"tokens/sec={sum(tokens)/sum(times):.1f}", flush=True)

    # 3) adapter vs base answer to the SAME prompt with skip_special_tokens decode
    print("\n--- CLEAN DECODE COMPARISON ---", flush=True)
    q = "What does GDD mean in agriculture, and what is it used for? Give the correct term."
    msgs = [{"role": "user", "content": [{"type": "text", "text": q}]}]
    prompt = processor.apply_chat_template(msgs, add_generation_prompt=True)
    inputs = {k: v.to("cuda") for k, v in processor(text=prompt, return_tensors="pt").items()}
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=120, do_sample=False)
    print("ADAPTER (skip_special=False):", flush=True)
    print(processor.decode(out[0], skip_special_tokens=False), flush=True)
    print("ADAPTER (skip_special=True):", flush=True)
    print(processor.decode(out[0], skip_special_tokens=True), flush=True)

    # 4) HYPOTHESIS TEST: force eos via generation_config / explicit eos_token_id
    print("\n--- EOS OVERRIDE TEST ---", flush=True)
    print("model.generation_config.eos_token_id:", model.generation_config.eos_token_id, flush=True)
    print("token id 248044 decodes to:", repr(tok.decode([248044])), flush=True)
    print("token id 248043 decodes to:", repr(tok.decode([248043])), flush=True)
    print("token id 248046 decodes to:", repr(tok.decode([248046])), flush=True)
    for kw in [
        {"max_new_tokens": 150, "do_sample": False, "eos_token_id": 248046},
        {"max_new_tokens": 150, "do_sample": False, "eos_token_id": [248046, 248043]},
    ]:
        with torch.no_grad():
            out = model.generate(**inputs, **kw)
        nt = out.shape[-1] - inputs["input_ids"].shape[-1]
        print(f"eos={kw['eos_token_id']} -> gen_len={nt}", flush=True)
        print(processor.decode(out[0], skip_special_tokens=False), flush=True)
        print(flush=True)


@app.function(
    image=image,
    gpu="A100",
    cpu=4,
    timeout=60 * 60,
    secrets=[HF_SECRET],
    volumes={HF_CACHE: HF_CACHE_VOLUME, OUTPUT_MOUNT: OUTPUT_VOLUME},
)
def speed_test(adapter_id: str = ADAPTER_NEW):
    """Benchmark single-request decode speed (tokens/sec) on this GPU."""
    import time
    import torch

    print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)
    model, processor = _load(adapter_id)
    tok = processor.tokenizer
    eos = tok.eos_token_id

    test_q = "My wheat crop lodged completely after a heavy rain, with stems bent or broken at the base. What should I do?"
    msgs = [{"role": "user", "content": [{"type": "text", "text": test_q}]}]
    prompt = processor.apply_chat_template(msgs, add_generation_prompt=True)
    inputs = {k: v.to("cuda") for k, v in processor(text=prompt, return_tensors="pt").items()}

    with torch.no_grad():
        model.generate(**inputs, max_new_tokens=120, do_sample=False,
                       eos_token_id=eos)
    torch.cuda.synchronize()

    times, counts = [], []
    for _ in range(5):
        t0 = time.perf_counter()
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=120, do_sample=False,
                                 eos_token_id=eos)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        nt = out.shape[-1] - inputs["input_ids"].shape[-1]
        times.append(dt)
        counts.append(nt)
    print(f"NATURAL STOP (eos): avg={sum(times)/5:.3f}s  n_tokens_avg={sum(counts)/5:.0f}  "
          f"tokens/sec={sum(counts)/sum(times):.1f}", flush=True)

    # Forced 120-token decode for apples-to-apples token throughput comparison.
    times, counts = [], []
    for _ in range(5):
        t0 = time.perf_counter()
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=120, do_sample=False)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        nt = out.shape[-1] - inputs["input_ids"].shape[-1]
        times.append(dt)
        counts.append(nt)
    print(f"FORCED 120: avg={sum(times)/5:.3f}s  n_tokens_avg={sum(counts)/5:.0f}  "
          f"tokens/sec={sum(counts)/sum(times):.1f}", flush=True)
    for t, n in zip(times, counts):
        print(f"  run {n} tokens in {t:.3f}s -> {n/t:.1f} tok/s", flush=True)


@app.local_entrypoint()
def main():
    run_all.spawn()