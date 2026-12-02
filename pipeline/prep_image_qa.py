import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datasets import load_dataset

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")

CLASS_NAMES = {
    0: "Northern Corn Leaf Blight",
    1: "Common Rust",
    2: "Gray Leaf Spot",
    3: "Healthy",
}
# prompts the model should learn to answer
QUESTION_TEMPLATES = [
    "What disease is affecting this maize leaf?",
    "Identify the condition shown in this maize leaf image.",
    "Is this maize leaf healthy or diseased? If diseased, name it.",
    "What is wrong with this corn leaf?",
]
HEALTHY_NOTE = {
    3: " The leaf shows no disease symptoms and appears healthy.",  # add detail for healthy
}
DISEASE_NOTE = {
    0: " It causes elongated, cigar-shaped lesions along the leaf veins.",
    1: " It appears as small, powdery, reddish-brown pustules on the leaf surface.",
    2: " It forms rectangular to rectangular-elongated lesions bounded by leaf veins.",
}


def build():
    ds = load_dataset("aquib1011/maize-leaf-disease", split="train")
    records = []
    for i in range(len(ds)):
        img = ds[i]["image"]
        label = int(ds[i]["label"])
        name = CLASS_NAMES[label]
        note = DISEASE_NOTE.get(label, "") if label != 3 else HEALTHY_NOTE.get(3, "")
        # a few QA variants per image, resized for storage later
        for q in QUESTION_TEMPLATES[:2]:
            answer = "This maize leaf has {}.".format(name) + note
            records.append({
                "image": img,  # PIL object; serialized with a custom encoder below
                "question": q,
                "answer": answer,
            })
        # also a pure classification-style pair
        records.append({
            "image": img,
            "question": "Classify this leaf as one of: Northern Corn Leaf Blight, Common Rust, Gray Leaf Spot, or Healthy.",
            "answer": name,
        })
    print(f"raw image-QA records: {len(records)} (from {len(ds)} images)")

    # Save images to disk + a JSONL index with paths (so we don't embed binary in json)
    os.makedirs(os.path.join(DATA_DIR, "images"), exist_ok=True)
    with open(os.path.join(DATA_DIR, "crop_image_qa.jsonl"), "w") as f:
        for idx, r in enumerate(records):
            img_path = os.path.join(DATA_DIR, "images", f"img_{idx}.jpg")
            r["image"].convert("RGB").save(img_path, "JPEG", quality=92)
            f.write(json.dumps({"image_path": img_path, "question": r["question"], "answer": r["answer"]}) + "\n")
    print(f"saved {len(records)} image-QA pairs to {DATA_DIR}/crop_image_qa.jsonl")


if __name__ == "__main__":
    build()