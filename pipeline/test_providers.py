"""Test the strong free models on the known failure topics before scaling.

Confirms each provider/model actually KNOWS agriculture. Questions target the
gaps that made our fine-tuned 0.8B fail: GDD definition, wilting point,
disease IDs, irrigation decisions.

Usage: python pipeline/test_providers.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "."))

from pipeline.providers import groq, openrouter, nim, chat, Rotator

QUESTIONS = [
    "What does GDD mean in agriculture, and what is it used for? Give the formula.",
    "What is the wilting point of soil? Is it too wet or too dry?",
    "A maize leaf has long cigar-shaped lesions along the veins. What disease is this most likely?",
    "Should you irrigate a maize crop at ripening when soil is at field capacity? Why or why not?",
    "What is the difference between field capacity and permanent wilting point?",
]

KEYS = {
    "OPENROUTER": os.environ.get("OPENROUTER_API_KEY", ""),
    "NIM": os.environ.get("NIM_API_KEY", ""),
}

CANDIDATES = [
    (nim(KEYS["NIM"]), "meta/llama-3.3-70b-instruct"),
    (openrouter(KEYS["OPENROUTER"]), "google/gemma-4-31b-it:free"),
]


def main():
    ok = 0
    for q in QUESTIONS:
        print(f"\nQ: {q}")
        got = []
        for provider, model in CANDIDATES:
            try:
                ans = chat(provider, model, [{"role": "user", "content": q}], max_tokens=120, temperature=0.3)
                ok += 1
                got.append(f"[{provider.name}/{model}] {ans}")
                print(f"  {got[-1][:200]}")
            except Exception as e:
                print(f"  [{provider.name}] ERR: {str(e)[:100]}")
    print(f"\n{ok}/{len(QUESTIONS) * len(CANDIDATES)} calls succeeded")


if __name__ == "__main__":
    main()