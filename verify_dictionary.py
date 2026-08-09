from pathlib import Path
import torch
from transformers import AutoTokenizer


def verify_dictionary(
    path: str,
    vocab_size: int,
    valid_vocab_mask: torch.Tensor,
    expected_size: int | None = None,
    forbidden_ids: torch.Tensor | None = None,
):
  p = Path(path)
  if not p.exists():
    raise FileNotFoundError(f"Dictionary not found: {p}")

  tensor = torch.load(p, map_location="cpu", weights_only=True)

  assert tensor.ndim == 1, f"{p.name} must be 1D"
  assert tensor.dtype in (torch.int32, torch.int64), (
      f"{p.name} must be integer dtype"
  )
  assert tensor.numel() > 0, f"{p.name} cannot be empty"
  assert not torch.any(tensor < 0), f"{p.name} contains negative IDs"  # Non-negativity check
  assert not torch.any(tensor >= vocab_size), (
      f"{p.name} contains out-of-range IDs"
  )
  assert torch.unique(tensor).numel() == tensor.numel(), (
      f"{p.name} contains duplicates"
  )
  assert torch.all(valid_vocab_mask[tensor.long()]), (
      f"{p.name} has IDs outside tokenizer vocab"
  )

  if forbidden_ids is not None:
    assert not torch.any(
        torch.isin(tensor.long(), forbidden_ids.long())
    ), f"{p.name} overlaps with structural token IDs"

  if expected_size:
    assert tensor.numel() == expected_size, (
        f"{p.name} size does not match expected structural size"
    )

  print(f"[✓] Dictionary integrity verified: {p.name} ({tensor.numel():,} tokens)")


# Execute verification against config paths using the pipeline tokenizer identifier
tokenizer = AutoTokenizer.from_pretrained(
    "openai-community/gpt2",
    revision="11c5a3d5811f50298f278a704980280950aedb10",
)
vocab_ids = sorted(set(tokenizer.get_vocab().values()))
padded_vocab_size = max(vocab_ids) + 1
valid_vocab_mask = torch.zeros(padded_vocab_size, dtype=torch.bool)
valid_vocab_mask[torch.tensor(vocab_ids, dtype=torch.long)] = True

struct_path = "configs/dictionaries/structural_token_ids.pt"
struct_tensor = torch.load(struct_path, map_location="cpu", weights_only=True)
struct_size = struct_tensor.numel()

verify_dictionary(
    struct_path,
    padded_vocab_size,
    valid_vocab_mask,
)

verify_dictionary(
    "configs/dictionaries/s_freq_random.pt",
    padded_vocab_size,
    valid_vocab_mask,
    expected_size=struct_size,
    forbidden_ids=struct_tensor,
)

verify_dictionary(
    "configs/dictionaries/s_occ_random.pt",
    padded_vocab_size,
    valid_vocab_mask,
    expected_size=struct_size,
    forbidden_ids=struct_tensor,
)