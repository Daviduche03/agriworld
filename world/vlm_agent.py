import glob
import os
import sys

# The root-locked venv cannot accept new packages; num2words (needed by SmolVLM
# processor) is installed to a local deps dir.
_PYDEPS = "/var/folders/38/pdgh04b14338wjbvmspdhzp00000gn/T/opencode/pydeps"
if os.path.isdir(_PYDEPS) and _PYDEPS not in sys.path:
    sys.path.insert(0, _PYDEPS)

import torch
from transformers import AutoProcessor, AutoModelForImageTextToText

MODEL_ID = "HuggingFaceTB/SmolVLM2-256M-Video-Instruct"


def _snapshot_path(model_id=MODEL_ID):
    hits = glob.glob(os.path.join(
        os.path.expanduser("~"), ".cache", "huggingface", "hub",
        "models--" + model_id.replace("/", "--"), "snapshots", "*",
    ))
    return sorted(hits)[0] if hits else None


class VLMAgent:
    """A small vision-language model that can see farm imagery, reason over
    structured state, hold a conversation, and produce decisions.

    Uses the cached SmolVLM2-256M (256M params) — small enough to run on-device
    and deploy to edge, but able to converse and reason (unlike a bare CLIP).
    """

    def __init__(self, device=None, max_new_tokens=128):
        self.device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        snap = _snapshot_path()
        if snap:
            self.processor = AutoProcessor.from_pretrained(snap, local_files_only=True)
            self.model = AutoModelForImageTextToText.from_pretrained(snap, local_files_only=True)
        else:
            self.processor = AutoProcessor.from_pretrained(MODEL_ID)
            self.model = AutoModelForImageTextToText.from_pretrained(MODEL_ID)
        self.model.to(self.device).eval()
        self.max_new_tokens = max_new_tokens

    def _messages_to_inputs(self, messages, images):
        prompt = self.processor.apply_chat_template(messages, add_generation_prompt=True)
        if images:
            return self.processor(images=images, text=prompt, return_tensors="pt")
        return self.processor(images=None, text=prompt, return_tensors="pt")

    @torch.no_grad()
    def chat(self, text, images=None):
        """Single-turn conversation. text: user message string.
        images: optional PIL image or list. Returns assistant text."""
        if images is not None and not isinstance(images, (list, tuple)):
            images = [images]
        content = []
        if images:
            content.append({"type": "image"})
        content.append({"type": "text", "text": text})
        messages = [{"role": "user", "content": content}]
        inputs = self._messages_to_inputs(messages, images)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens)
        return self.processor.decode(out[0], skip_special_tokens=True).split("assistant")[-1].strip()

    def perceive_and_reason(self, state_text, images=None, question=None):
        """Reason over the structured world-model state (+ optional imagery).
        state_text: human-readable farm state. Returns the model's analysis & decision."""
        prompt = (
            "You are an expert agronomist operating a precision irrigation system.\n"
            f"Current field state:\n{state_text}\n\n"
            f"Question: {question or 'Assess crop stress and recommend irrigation for today.'}"
        )
        return self.chat(prompt, images)


if __name__ == "__main__":
    agent = VLMAgent()
    print("VLM loaded.")
    ans = agent.chat("What agronomic factors influence maize water stress? Give a one-line answer.")
    print("Q: What agronomic factors influence maize water stress?")
    print("A:", ans)