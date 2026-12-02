"""Run the curated VLM eval on Modal across adapters and produce a scored report.

Two-stage scoring:
  1. Deterministic peg rubric   -> pass/fail (all required pegs hit, no forbidden).
  2. LLM judge                  -> arbitrates quality/correctness for every item
     (grade: correct / partial / wrong) and flags rubric/LLM disagreements.

Results go to the agriworld-eval volume at /eval/vlm_eval_report.md and the
full per-item JSON at /eval/vlm_eval_results.json.

Usage:
    modal deploy pipeline/eval_curated_modal.py
    then trigger run_curated via Function.from_name(...).spawn() (detached, like training)
"""

from __future__ import annotations

import json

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
    .add_local_file("pipeline/providers.py", remote_path="/root/providers.py")
)

EVAL_MOUNT = "/eval"
EVAL_VOLUME = modal.Volume.from_name("agriworld-eval", create_if_missing=True)
AGRI_KEYS = modal.Secret.from_name("agri-keys")
GROQ_KEYS = modal.Secret.from_name("groq-keys-b")

EVAL_PATH = "/eval/curated/eval_curated.jsonl"

app = modal.App("agriworld-vlm-curated-eval")


def _load_eval(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def _peg_hit(text: str, peg) -> bool:
    """A peg may be a plain substring or a tuple/list of OR alternatives (any hit)."""
    keys = peg if isinstance(peg, (tuple, list)) else (peg,)
    t = text.lower()
    return any(k.lower() in t for k in keys)


def _rubric_score(item, answer: str) -> dict:
    missed = [p for p in item["required"] if not _peg_hit(answer, p)]
    hit_forbidden = [f for f in item["forbidden"] if _peg_hit(answer, f)]
    passed = not missed and not hit_forbidden
    return {
        "pass": passed,
        "missed_required": missed,
        "hit_forbidden": hit_forbidden,
    }


def _ask(model, processor, question: str, max_new=160):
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


def _llm_judge(question: str, reference: str, answer: str) -> tuple[str, str]:
    """Grade an answer against the reference. Returns (grade, note).

    grade in {correct, partial, wrong}. Uses Groq->Mistral/Gemini via the
    existing round-robin provider client. Deterministic grading prompt.
    """
    from providers import chat, gemini, mistral
    import os

    system = (
        "You are a strict but fair agricultural science grader. Grade the farmer-facing "
        "answer against the reference answer. Respond with EXACTLY one line:\n"
        "GRADE: correct|partial|wrong\n"
        "NOTE: <one sentence>"
    )
    user = f"QUESTION: {question}\n\nREFERENCE (what a correct answer says):\n{reference}\n\n"
    user += f"MODEL ANSWER:\n{answer}\n\nGrade the model answer."
    endpoints = []
    keys = {
        "mistral": os.environ.get("MISTRAL_KEY"),
        "gemini": os.environ.get("GEMINI_KEY"),
    }
    if keys["mistral"]:
        endpoints.append((mistral(keys["mistral"]), "mistral-small-latest"))
    if keys["gemini"]:
        endpoints.append((gemini(keys["gemini"]), "gemini-flash-lite-latest"))
    if not endpoints:
        return "wrong", "no judge provider available"
    err = None
    for provider, model in endpoints:
        try:
            out = chat(provider, model, [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ], max_tokens=160, temperature=0.0)
            lines = [l.strip() for l in out.strip().splitlines() if l.strip()]
            grade = "wrong"
            note = out
            for l in lines:
                if l.lower().startswith("grade:"):
                    g = l.split(":", 1)[1].strip().lower()
                    if g in ("correct", "partial", "wrong"):
                        grade = g
                elif l.lower().startswith("note:"):
                    note = l.split(":", 1)[1].strip()
            return grade, note
        except Exception as e:
            err = e
    return "wrong", f"judge failed: {err}"


@app.function(
    image=image,
    gpu="a10g",
    cpu=4,
    timeout=60 * 60,
    secrets=[HF_SECRET, AGRI_KEYS, GROQ_KEYS, modal.Secret.from_name("huggingface-token")],
    volumes={EVAL_MOUNT: EVAL_VOLUME, HF_CACHE: HF_CACHE_VOLUME, OUTPUT_MOUNT: OUTPUT_VOLUME},
)
def run_curated(adapter_id: str):
    """Run the whole curated eval for one adapter; returns summary dict."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor

    label = adapter_id or "BASE"
    print(f"\n{'='*70}\nCURATED EVAL :: {label}\n{'='*70}", flush=True)

    items = _load_eval(EVAL_PATH)
    print(f"loaded {len(items)} curated items", flush=True)

    processor = AutoProcessor.from_pretrained(adapter_id or MODEL_ID)
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    if adapter_id:
        model = PeftModel.from_pretrained(model, adapter_id)
    model = model.to("cuda").eval()

    out = []
    for it in items:
        answer = _ask(model, processor, it["question"])
        rub = _rubric_score(it, answer)
        grade, note = _llm_judge(it["question"], it["reference"], answer)
        if rub["pass"]:
            verdict = "PASS"
        elif grade == "correct":
            verdict = "PASS(judge)"  # rubric missed but judge says correct
        elif grade == "partial":
            verdict = "PARTIAL"
        else:
            verdict = "FAIL"
        row = {
            "topic": it["topic"],
            "question": it["question"],
            "answer": answer,
            "rubric_pass": rub["pass"],
            "missed_required": rub["missed_required"],
            "hit_forbidden": rub["hit_forbidden"],
            "judge_grade": grade,
            "judge_note": note,
            "verdict": verdict,
        }
        out.append(row)
        print(f"[{row['verdict']}] {it['topic']}: {it['question'][:60]}",
              flush=True)

    # aggregate
    total = len(out)
    by_verdict = {}
    for r in out:
        by_verdict[r["verdict"]] = by_verdict.get(r["verdict"], 0) + 1
    by_topic = {}
    for r in out:
        t = r["topic"]
        by_topic.setdefault(t, {"n": 0, "pass": 0})
        by_topic[t]["n"] += 1
        if r["verdict"] in ("PASS", "PASS(judge)"):
            by_topic[t]["pass"] += 1
    summary = {
        "label": label,
        "total": total,
        "by_verdict": by_verdict,
        "by_topic": {  # pass counts per topic
            t: {"n": d["n"], "pass": d["pass"]} for t, d in sorted(by_topic.items())
        },
        "accuracy": {
            t: round(d["pass"] / d["n"] * 100, 1) for t, d in sorted(by_topic.items())
        },
        "overall": round(sum(r["verdict"] in ("PASS", "PASS(judge)") for r in out) / total * 100, 1),
    }
    print(f"\nRESULT {json.dumps(summary)}", flush=True)

    import os
    os.makedirs(f"{EVAL_MOUNT}/results", exist_ok=True)
    with open(f"{EVAL_MOUNT}/results/eval_{label.replace('/','_')}.json", "w") as f:
        json.dump({"summary": summary, "rows": out}, f, indent=2)
    EVAL_VOLUME.commit()
    return summary


@app.function(
    image=image,
    cpu=2,
    timeout=20 * 60,
    secrets=[],  # no secrets needed for report writing
    volumes={EVAL_MOUNT: EVAL_VOLUME},
)
def write_report(results: list):
    """Render a compact markdown report from per-model result JSON files."""
    import os

    files = sorted(os.listdir(f"{EVAL_MOUNT}/results"))
    data = {}
    for fn in files:
        with open(f"{EVAL_MOUNT}/results/{fn}") as f:
            d = json.load(f)
            data[d["summary"]["label"]] = d

    lines = ["# AgriWorld VLM Curated Eval Report", ""]
    lines.append("## Summary")
    header = f"{'model':<45}{'pass':>8}{'fail':>6}{'partial':>9}{'score':>8}"
    lines.append("```")
    lines.append(header)
    for label, d in data.items():
        bv = d["summary"]["by_verdict"]
        lines.append(
            f"{label:<45}{bv.get('PASS',0)+bv.get('PASS(judge)',0):>8}"
            f"{bv.get('FAIL',0):>6}{bv.get('PARTIAL',0):>9}{d['summary']['overall']:>7}%"
        )
    lines.append("```")
    lines.append("")
    for label, d in data.items():
        lines.append(f"## {label}")
        lines.append("| topic | n | pass | rate |")
        lines.append("|---|---|---|---|")
        bt = d["summary"]["by_topic"]
        for t in bt:
            lines.append(f"| {t} | {bt[t]['n']} | {bt[t]['pass']} | "
                         f"{d['summary']['accuracy'][t]}% |")
    # per-item failures list
    for label, d in data.items():
        lines.append(f"\n## Failures: {label}")
        for r in d["rows"]:
            if r["verdict"] == "FAIL" or r["verdict"] == "PARTIAL":
                lines.append(f"- **[{r['verdict']}]** ({r['topic']}) {r['question']}")
                lines.append(f"  - model: {r['answer'][:180]}")
                if r.get("missed_required"):
                    lines.append(f"  - missed: {r['missed_required']}")
                if r.get("hit_forbidden"):
                    lines.append(f"  - forbidden-hit: {r['hit_forbidden']}")
                lines.append(f"  - judge: {r['judge_grade']} — {r['judge_note']}")
    lines.append("")
    report = "\n".join(lines)
    with open(f"{EVAL_MOUNT}/vlm_eval_report.md", "w") as f:
        f.write(report)
    EVAL_VOLUME.commit()
    print("wrote /eval/vlm_eval_report.md", flush=True)
    print(report, flush=True)


@app.function(
    image=image,
    gpu="a10g",
    cpu=4,
    timeout=4 * 60 * 60,
    secrets=[HF_SECRET, AGRI_KEYS, GROQ_KEYS],
    volumes={EVAL_MOUNT: EVAL_VOLUME, HF_CACHE: HF_CACHE_VOLUME, OUTPUT_MOUNT: OUTPUT_VOLUME},
)
def run_all_and_report():
    """Evaluate base, old adapter, new adapter, then render the report."""
    results = []
    for adapter_id in [None, ADAPTER_OLD, ADAPTER_NEW]:
        r = run_curated.remote(adapter_id)
        results.append(r)
    write_report.remote(results)


@app.local_entrypoint()
def main():
    run_all_and_report.spawn()