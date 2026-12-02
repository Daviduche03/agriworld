"""Kernel-verified, cost-conscious LoRA fine-tuning for Qwen3.5-0.8B.

This is intentionally separate from ``finetune_vlm_modal.py``.  It fixes the
Qwen3.5 Gated DeltaNet performance trap: without *both* FLA and causal-conv1d,
Transformers silently uses a much slower PyTorch fallback.

Run a cheap, non-training smoke benchmark first:

    modal run pipeline/finetune_qwen35_fast_modal.py --mode benchmark

Only run the actual fine-tune after reviewing the reported kernel status,
tokens/second, and projected time:

    modal run pipeline/finetune_qwen35_fast_modal.py --mode train --epochs 1

The training data is text-only, so this fine-tunes the language adapter only;
it does not pretend that the text QA rows are image supervision.
"""

from __future__ import annotations

import modal


APP_NAME = "agriworld-qwen35-fast-lora"
MODEL_ID = "Qwen/Qwen3.5-0.8B"
DATASET_ID = "Daviduche03/agriworld-qa"
HF_CACHE = "/hf-cache"
OUTPUT_MOUNT = "/outputs"
HF_SECRET = modal.Secret.from_name("huggingface-token")
HF_CACHE_VOLUME = modal.Volume.from_name("agriworld-qwen35-cache", create_if_missing=True)
OUTPUT_VOLUME = modal.Volume.from_name("agriworld-qwen35-adapters", create_if_missing=True)

# FLA 0.5 requires torch >= 2.7 and Triton >= 3.3.  The ``conv1d`` extra
# supplies causal-conv1d, which is separately required by Qwen3.5's fast path.
# A CUDA development image is deliberate: it lets causal-conv1d build/load its
# CUDA extension instead of silently degrading to the Python/Torch fallback.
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
    # Do this in a later image layer, after the exact CUDA Torch is installed.
    # Build isolation otherwise starts a second enormous torch download and can
    # build against the wrong ABI.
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

app = modal.App(APP_NAME)


def _kernel_status() -> dict[str, str | bool]:
    """Fail closed if the Qwen3.5 CUDA kernels are not active."""
    import torch
    from transformers.utils import (
        is_causal_conv1d_available,
        is_flash_linear_attention_available,
    )
    import transformers.models.qwen3_5.modeling_qwen3_5 as qwen35

    status: dict[str, str | bool] = {
        "cuda_available": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
        "torch": torch.__version__,
        "flash_linear_attention": is_flash_linear_attention_available(),
        "causal_conv1d": is_causal_conv1d_available(),
        "qwen_fast_path": bool(getattr(qwen35, "is_fast_path_available", False)),
    }
    print(f"QWEN35_KERNEL_STATUS={status}", flush=True)
    if not (status["cuda_available"] and status["qwen_fast_path"]):
        raise RuntimeError(
            "Qwen3.5 fast DeltaNet path is unavailable. Refusing to benchmark or "
            "train at fallback speed; inspect QWEN35_KERNEL_STATUS above."
        )
    return status


def _load_model(model_id: str):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForImageTextToText.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).to("cuda")
    return model, processor


def _encode_text(processor, question: str, answer: str, seq_len: int) -> dict[str, list[int]]:
    """Make a single text-only SFT row with prompt tokens masked from loss."""
    prompt = processor.apply_chat_template(
        [{"role": "user", "content": [{"type": "text", "text": question}]}],
        tokenize=False,
        add_generation_prompt=True,
    )
    tokenizer = processor.tokenizer
    full_ids = tokenizer(
        prompt + answer + tokenizer.eos_token,
        add_special_tokens=False,
        truncation=True,
        max_length=seq_len,
    )["input_ids"]
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    prompt_length = min(len(prompt_ids), len(full_ids))
    return {"input_ids": full_ids, "labels": [-100] * prompt_length + full_ids[prompt_length:]}


def _collator(processor):
    import torch

    pad_id = processor.tokenizer.pad_token_id
    if pad_id is None:
        pad_id = processor.tokenizer.eos_token_id

    def collate(rows):
        length = max(len(row["input_ids"]) for row in rows)
        ids, labels, mask = [], [], []
        for row in rows:
            padding = length - len(row["input_ids"])
            ids.append(row["input_ids"] + [pad_id] * padding)
            labels.append(row["labels"] + [-100] * padding)
            mask.append([1] * len(row["input_ids"]) + [0] * padding)
        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "attention_mask": torch.tensor(mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    return collate


@app.function(
    image=image,
    gpu="L4",
    cpu=4,
    timeout=20 * 60,
    secrets=[HF_SECRET],
    volumes={HF_CACHE: HF_CACHE_VOLUME},
)
def benchmark(model_id: str = MODEL_ID, batch_size: int = 8, seq_len: int = 256) -> None:
    """Small GPU-only proof: validates kernels and measures forward/backward speed.

    This performs 12 synthetic LoRA steps. It never opens the dataset, saves a
    checkpoint, uploads an adapter, or performs a full fine-tuning run.
    """
    import time
    import torch
    from peft import LoraConfig, get_peft_model

    status = _kernel_status()
    model, processor = _load_model(model_id)
    lora = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
            "in_proj_qkv", "in_proj_a", "in_proj_b", "in_proj_z", "out_proj",
        ],
    )
    model = get_peft_model(model, lora)
    model.train()
    model.config.use_cache = False
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, fused=True)

    row = _encode_text(
        processor,
        "When should young maize in sandy soil be irrigated?",
        # Fill the requested sequence length; a 40-token sample would make a
        # 128/256-token benchmark look much faster than the real workload.
        "Irrigate when the root zone begins to dry because sandy soil drains quickly. " * seq_len,
        seq_len,
    )
    batch = _collator(processor)([row] * batch_size)
    batch = {key: value.to("cuda") for key, value in batch.items()}

    # Warm-up compiles Triton kernels. Do not include it in the measurement.
    for _ in range(2):
        optimizer.zero_grad(set_to_none=True)
        model(**batch).loss.backward()
        optimizer.step()
    torch.cuda.synchronize()
    start = time.perf_counter()
    steps = 10
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        model(**batch).loss.backward()
        optimizer.step()
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    tokens_per_second = batch["attention_mask"].sum().item() * steps / seconds

    # Separately measure the user's actual pain point: warm, single-request
    # decoding for a 40-token reply. The warm-up absorbs Triton compilation.
    model.eval()
    model.config.use_cache = True
    prompt = processor.apply_chat_template(
        [{"role": "user", "content": [{"type": "text", "text": "When should maize be irrigated?"}]}],
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    ).to("cuda")
    with torch.inference_mode():
        model.generate(**prompt, max_new_tokens=4, do_sample=False)
    torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.inference_mode():
        generated = model.generate(**prompt, max_new_tokens=40, do_sample=False)
    torch.cuda.synchronize()
    decode_seconds = time.perf_counter() - start
    generated_tokens = generated.shape[-1] - prompt["input_ids"].shape[-1]
    result = {
        **status,
        "batch_size": batch_size,
        "sequence_length": int(batch["input_ids"].shape[1]),
        "steps": steps,
        "seconds": round(seconds, 3),
        "train_tokens_per_second": round(tokens_per_second, 1),
        "warm_40_token_decode_seconds": round(decode_seconds, 3),
        "warm_decode_tokens_per_second": round(generated_tokens / decode_seconds, 1),
        "peak_memory_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
    }
    print(f"QWEN35_BENCHMARK={result}", flush=True)


@app.function(
    image=image,
    gpu="L4",
    cpu=8,
    timeout=6 * 60 * 60,
    secrets=[HF_SECRET],
    volumes={HF_CACHE: HF_CACHE_VOLUME, OUTPUT_MOUNT: OUTPUT_VOLUME},
)
def train(
    epochs: int,
    batch_size: int,
    seq_len: int,
    learning_rate: float,
    max_rows: int,
    model_id: str,
    dataset_id: str,
    output_dir: str,
    out_repo: str,
) -> None:
    """Full run, intentionally callable only through --mode train."""
    from datasets import load_dataset
    from peft import LoraConfig, get_peft_model
    from transformers import Trainer, TrainingArguments

    _kernel_status()
    model, processor = _load_model(model_id)
    model.config.use_cache = False
    lora = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
            "in_proj_qkv", "in_proj_a", "in_proj_b", "in_proj_z", "out_proj",
        ],
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    dataset = load_dataset(dataset_id, split="train", token=True)
    if max_rows:
        dataset = dataset.select(range(min(max_rows, len(dataset))))
    dataset = dataset.map(
        lambda rows: {
            "encoded": [_encode_text(processor, q, a, seq_len) for q, a in zip(rows["question"], rows["answer"])]
        },
        batched=True,
        remove_columns=dataset.column_names,
        desc="Tokenizing training data",
    )
    dataset = dataset.map(lambda row: row["encoded"], remove_columns=["encoded"])

    args = TrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=1,
        num_train_epochs=epochs,
        learning_rate=learning_rate,
        bf16=True,
        tf32=True,
        optim="adamw_torch_fused",
        gradient_checkpointing=False,
        logging_steps=20,
        save_strategy="epoch",
        report_to=[],
    )
    trainer = Trainer(model=model, args=args, train_dataset=dataset, data_collator=_collator(processor))
    trainer.train()
    trainer.save_model(output_dir)
    processor.save_pretrained(output_dir)
    OUTPUT_VOLUME.commit()
    print(f"Saved adapter persistently in Modal Volume: {output_dir}", flush=True)
    if out_repo:
        from huggingface_hub import HfApi

        api = HfApi(token=True)
        api.create_repo(repo_id=out_repo, repo_type="model", exist_ok=True, private=True)
        api.upload_folder(folder_path=output_dir, repo_id=out_repo, repo_type="model")
        print(f"Uploaded adapter to Hugging Face: {out_repo}", flush=True)


@app.local_entrypoint()
def main(
    mode: str = "benchmark",
    epochs: int = 1,
    batch_size: int = 8,
    seq_len: int = 512,
    learning_rate: float = 2e-4,
    max_rows: int = 0,
    model_id: str = MODEL_ID,
    dataset_id: str = DATASET_ID,
    output_dir: str = f"{OUTPUT_MOUNT}/qwen35-0.8b-agri-lora",
    out_repo: str = "Daviduche03/qwen3.5-0.8b-agri-fast-lora-v2",
):
    if mode == "benchmark":
        print("Running only the 12-step kernel/performance benchmark; no dataset or model upload.")
        benchmark.remote(model_id=model_id, batch_size=batch_size, seq_len=min(seq_len, 256))
        return
    if mode != "train":
        raise ValueError("mode must be 'benchmark' or 'train'")
    print("Starting a full fine-tune run.")
    train.remote(
        epochs, batch_size, seq_len, learning_rate, max_rows, model_id, dataset_id, output_dir, out_repo
    )
