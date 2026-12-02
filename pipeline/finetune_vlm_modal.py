"""LoRA fine-tune Qwen3.5-0.8B on agriculture QA (loaded from HuggingFace).

Runs on Modal GPU (brimink profile). Loads the merged dataset from HF repo
Daviduche03/agriworld-qa, fine-tunes the 0.8B VLM with LoRA, saves the adapter.

Usage:
    modal run pipeline/finetune_vlm_modal.py --epochs 1 --model Qwen/Qwen3.5-0.8B
"""

import modal

HF_SECRET = modal.Secret.from_name("huggingface-token")

# Working kernel recipe (verified in finetune_qwen35_fast_modal.py):
# CUDA *devel* base (has nvcc + newer glibc), torch pinned to 2.7.1 so FLA 0.5
# works, causal-conv1d built AFTER torch with --no-build-isolation so it links the
# right ABI, then FLA. Without all of these, Qwen3.5 falls back to a slow path.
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
        "pillow", "num2words",
    )
    .run_commands("python -m pip install --no-build-isolation causal-conv1d==1.6.2.post1")
    .pip_install("flash-linear-attention[cuda]==0.5.1")
    .env({
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "TOKENIZERS_PARALLELISM": "false",
    })
)

app = modal.App("agriworld-vlm-finetune-08b")


def _kernel_status():
    """Fail closed if the Qwen3.5 CUDA kernels are not active."""
    import torch
    from transformers.utils import (
        is_causal_conv1d_available,
        is_flash_linear_attention_available,
    )
    import transformers.models.qwen3_5.modeling_qwen3_5 as qwen35

    status = {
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
            "Qwen3.5 fast DeltaNet path is unavailable. Refusing to train at fallback speed."
        )
    return status


@app.function(image=image, gpu="L4", cpu=8, timeout=3600 * 6, secrets=[HF_SECRET])
def finetune(epochs: int, lora_r: int, lora_alpha: int, lr: float, bs: int,
             seq_len: int, model_id: str, hf_repo: str, out_repo: str, max_rows: int = 0):
    import os
    import torch
    from datasets import load_dataset
    from transformers import AutoProcessor, AutoModelForImageTextToText, TrainingArguments, Trainer
    from peft import LoraConfig, get_peft_model

    _kernel_status()
    token = os.environ["HF_TOKEN"]
    device = "cuda"
    print(f"Loading {model_id}...", flush=True)
    processor = AutoProcessor.from_pretrained(model_id, token=token)
    model = AutoModelForImageTextToText.from_pretrained(
        model_id, token=token, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(device)

    # LoRA targets for Qwen3.5 (gated attention + Gated DeltaNet + MLP)
    lora = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
            "in_proj_qkv", "in_proj_a", "in_proj_b", "in_proj_z", "out_proj",
        ],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()
    model.config.use_cache = False
    model.gradient_checkpointing_enable()

    # Load dataset from HF
    ds = load_dataset(hf_repo, split="train", token=token)
    if max_rows > 0:
        ds = ds.select(range(min(max_rows, len(ds))))
    print(f"dataset rows: {len(ds)}", flush=True)

    # Build chat-format training examples with prompt-masking
    def build_example(ex):
        q = str(ex["question"]).strip()
        a = str(ex["answer"]).strip()
        prompt = processor.apply_chat_template(
            [{"role": "user", "content": [{"type": "text", "text": q}]}],
            tokenize=False, add_generation_prompt=True,
        )
        full = prompt + a + processor.tokenizer.eos_token
        prompt_ids = processor.tokenizer(prompt, add_special_tokens=False)["input_ids"]
        full_ids = processor.tokenizer(full, add_special_tokens=False,
                                       truncation=True, max_length=seq_len)["input_ids"]
        n = min(len(prompt_ids), len(full_ids))
        labels = [-100] * n + full_ids[n:]
        return {"input_ids": full_ids, "labels": labels}

    train_ds = ds.map(build_example, remove_columns=ds.column_names)

    pad_id = processor.tokenizer.pad_token_id or 0

    def collate(batch):
        maxlen = max(len(b["input_ids"]) for b in batch)
        input_ids, labels = [], []
        for b in batch:
            pad = maxlen - len(b["input_ids"])
            input_ids.append(b["input_ids"] + [pad_id] * pad)
            labels.append(b["labels"] + [-100] * pad)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    args = TrainingArguments(
        output_dir="/tmp/ckpt",
        per_device_train_batch_size=bs,
        gradient_accumulation_steps=8,
        num_train_epochs=epochs,
        learning_rate=lr,
        logging_steps=50,
        save_steps=500,
        bf16=True,
        tf32=True,
        optim="adamw_torch_fused",
        warmup_ratio=0.03,
        report_to=[],
    )
    trainer = Trainer(model=model, args=args, train_dataset=train_ds, data_collator=collate)
    trainer.train()

    # Save adapter to local tmp then push to HF
    save_dir = "/tmp/vlm_agri_lora"
    model.save_pretrained(save_dir)
    processor.save_pretrained(save_dir)
    from huggingface_hub import HfApi
    api = HfApi(token=token)
    api.create_repo(repo_id=out_repo, repo_type="model", exist_ok=True, private=True)
    api.upload_folder(folder_path=save_dir, repo_id=out_repo, repo_type="model")
    print(f"pushed adapter to {out_repo}", flush=True)


@app.local_entrypoint()
def main(epochs: int = 1, lora_r: int = 16, lora_alpha: int = 32, lr: float = 2e-4,
         bs: int = 2, seq_len: int = 512, model: str = "Qwen/Qwen3.5-0.8B",
         hf_repo: str = "Daviduche03/agriworld-qa",
         out_repo: str = "Daviduche03/qwen3.5-0.8b-agri-lora-v2",
         max_rows: int = 0):
    print(f"Starting fine-tune: {model} on {hf_repo}", flush=True)
    finetune.remote(epochs, lora_r, lora_alpha, lr, bs, seq_len, model, hf_repo, out_repo, max_rows)