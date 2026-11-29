"""Model loading helpers shared across experiment phases.

Loads a causal language model in NF4 4-bit quantization via
``bitsandbytes`` and ``transformers``.  Centralizes the quantization
config so every phase uses identical settings.
"""

from __future__ import annotations

import os
from typing import Tuple

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)

# Default 4-bit NF4 configuration (matches the experimental setup).
DEFAULT_BNB_CONFIG = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)


def configure_hf_cache(
    hf_home: str | os.PathLike[str] | None = None,
    transformers_cache: str | os.PathLike[str] | None = None,
) -> None:
    """Set HuggingFace cache environment variables before model loading."""
    if hf_home is not None:
        os.environ["HF_HOME"] = str(hf_home)
    if transformers_cache is not None:
        os.environ["TRANSFORMERS_CACHE"] = str(transformers_cache)


def load_model(
    model_id: str,
    *,
    device_map: str = "cuda:0",
    torch_dtype: torch.dtype = torch.float16,
    trust_remote_code: bool = True,
    bnb_config: BitsAndBytesConfig | None = None,
) -> Tuple[AutoTokenizer, AutoModelForCausalLM]:
    """Load a causal LM in NF4 4-bit quantization.

    Parameters
    ----------
    model_id:
        HuggingFace model identifier.
    device_map:
        Device placement passed to ``from_pretrained``.
    torch_dtype:
        Compute dtype for the quantized model.
    trust_remote_code:
        Whether to trust remote code in the model repository.
    bnb_config:
        Optional custom ``BitsAndBytesConfig``.  If omitted, the default
        NF4 4-bit config is used.

    Returns
    -------
    (tokenizer, model)
    """
    if bnb_config is None:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch_dtype,
            bnb_4bit_use_double_quant=True,
        )

    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        trust_remote_code=trust_remote_code,
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map=device_map,
        trust_remote_code=trust_remote_code,
    )
    model.eval()

    return tokenizer, model


def vram_allocated_gb(device: int = 0) -> float:
    """Return currently allocated VRAM in GB for the given CUDA device."""
    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.memory_allocated(device) / 1e9
