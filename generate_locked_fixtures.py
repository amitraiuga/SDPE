# scripts/generate_locked_fixtures.py
import json
import os
import random
import torch


def generate_locked_fixtures(
    tokens_path: str = "data/fineweb_edu_10B/ctx512/train_tokens_ctx512.pt",
    output_path: str = "eval_fixtures_locked.json",
    seed: int = 9901,
):
  print(f"[+] Generating locked evaluation fixtures with seed {seed}...")
  random.seed(seed)
  torch.manual_seed(seed)

  if not os.path.exists(tokens_path):
    if os.path.exists("data/fineweb_edu_chunked/train_tokens.pt"):
      tokens_path = "data/fineweb_edu_chunked/train_tokens.pt"
    elif os.path.exists("data/fineweb_edu_10B/train_tokens.pt"):
      tokens_path = "data/fineweb_edu_10B/train_tokens.pt"

  # 1. Generate 200 Locked Validation Documents (1536 tokens each)
  print(f"[+] Loading dataset tokens from: {tokens_path}")
  tokens = torch.load(tokens_path, map_location="cpu", mmap=True)
  total_tokens = len(tokens)
  doc_length = 1537  # 1536 targets + 1 shifted token

  candidate_starts = list(range(0, total_tokens - doc_length + 1, doc_length))

  if len(candidate_starts) < 200:
    raise ValueError(
        f"Not enough tokens for 200 validation windows: "
        f"available={len(candidate_starts)}"
    )

  starts = random.sample(candidate_starts, 200)

  val_docs = []
  for s in starts:
    doc_tokens = tokens[s : s + doc_length].tolist()
    val_docs.append(doc_tokens)

  print(f"[✓] Extracted 200 locked validation document token windows.")

  # 2. Generate 25 Locked NIAH Background Documents with 4 Needles Each
  niah_backgrounds = []
  sample_topics = [
      "computing systems and deep learning research",
      "membrane filtration and hollow fiber configurations",
      "aerodynamic fluidic propulsion and Coanda hoop dynamics",
      "precision jewelry design and diamond price structures",
      "river corridor sediment engineering and circular economy",
      "anaerobic digester slurry systems and biogas upgrading",
  ]

  for doc_id in range(25):
    topic = sample_topics[doc_id % len(sample_topics)]
    bg_text = (
        f"The University of Georgia conducts research on {topic}. "
        "Large-scale distributed systems require precise parameter tracking"
        " and optimization. "
    ) * 40

    needles_4 = []
    for needle_idx in range(4):
      passkey = f"{random.randint(100000, 999999)}"
      key_id = f"document_{doc_id}_needle_{needle_idx}"
      needles_4.append({"key": key_id, "value": passkey})

    niah_backgrounds.append({
        "doc_id": doc_id,
        "background_text": bg_text,
        "needles_4": needles_4,
    })

  print(f"[✓] Generated 25 locked NIAH background documents with 4 needles each.")

  # 3. Construct Complete Fixture Structure with Locked Depths
  fixtures_dict = {
      "fixture_version": "1.0",
      "bootstrap_seed": seed,
      "num_validation_documents": len(val_docs),
      "validation_documents_200": val_docs,
      "num_niah_documents": len(niah_backgrounds),
      "niah_background_documents_25": niah_backgrounds,
      "depths": [10, 25, 50, 75, 90],
  }

  with open(output_path, "w", encoding="utf-8") as f:
    json.dump(fixtures_dict, f, indent=2)

  print(f"[✓] Successfully wrote locked evaluation fixtures to: {output_path}")


if __name__ == "__main__":
  generate_locked_fixtures()