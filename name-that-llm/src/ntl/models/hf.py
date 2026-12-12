"""Thin helpers around Hugging Face loading so the rest of the code never repeats the details."""

from __future__ import annotations

from typing import Sequence

import torch
import transformers
from torch import nn
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

_DTYPE_KW = "dtype" if int(transformers.__version__.split(".")[0]) >= 5 else "torch_dtype"

# Hub name -> local directory. Kaggle notebooks run offline, so every backbone named in the config
# has to resolve to an attached dataset there; see `model_map` in configs/kaggle.yaml.
_MODEL_MAP: dict[str, str] = {}


def set_model_map(mapping: dict | None) -> None:
    _MODEL_MAP.clear()
    _MODEL_MAP.update({str(k): str(v) for k, v in (mapping or {}).items()})


def model_path(name: str) -> str:
    return _MODEL_MAP.get(name, name)


def pick_device(device: str | None = None) -> str:
    if device and device != "auto":
        return device
    return "cuda" if torch.cuda.is_available() else "cpu"


def pick_dtype(dtype: str, device: str) -> torch.dtype:
    """`auto` means bf16 on GPUs that support it, fp16 on those that do not (e.g. T4), fp32 on CPU."""
    if dtype in (None, "auto"):
        if not device.startswith("cuda"):
            return torch.float32
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return {"float32": torch.float32, "fp32": torch.float32, "float16": torch.float16,
            "fp16": torch.float16, "bfloat16": torch.bfloat16, "bf16": torch.bfloat16}[dtype]


def load_tokenizer(name: str):
    tok = AutoTokenizer.from_pretrained(model_path(name))
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token or tok.unk_token
    tok.padding_side = "right"  # pooling is mask-aware, so the side only has to be consistent
    return tok


def _quant_kwargs(load_in_4bit: bool) -> dict:
    if not load_in_4bit:
        return {}
    from transformers import BitsAndBytesConfig

    return {"quantization_config": BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
    )}


def load_causal_lm(name: str, dtype: str = "auto", device: str = "cpu", load_in_4bit: bool = False):
    kwargs = {_DTYPE_KW: pick_dtype(dtype, device), **_quant_kwargs(load_in_4bit)}
    model = AutoModelForCausalLM.from_pretrained(model_path(name), **kwargs)
    return model if load_in_4bit else model.to(device)


def load_backbone(name: str, dtype: str = "auto", device: str = "cpu", load_in_4bit: bool = False):
    """The bare transformer (no LM head) for either an encoder or a decoder checkpoint."""
    kwargs = {_DTYPE_KW: pick_dtype(dtype, device), **_quant_kwargs(load_in_4bit)}
    model = AutoModel.from_pretrained(model_path(name), **kwargs)
    return model if load_in_4bit else model.to(device)


def resolve_layers(spec: Sequence[float | int], n_layers: int) -> list[int]:
    """Turn a layer spec into indices of `hidden_states` (0 = embeddings, n_layers = last block).

    Floats in (0, 1] are fractions of depth; ints are taken literally (negative counts from the end).
    """
    out: list[int] = []
    for item in spec:
        if isinstance(item, float):
            idx = max(1, round(item * n_layers))
        else:
            idx = int(item) if int(item) >= 0 else n_layers + 1 + int(item)
        idx = min(max(idx, 0), n_layers)
        if idx not in out:
            out.append(idx)
    return out


_LAYER_PATHS = ("layers", "encoder.layer", "encoder.layers", "h", "transformer.h", "model.layers")


def truncate_layers(model: nn.Module, keep: int) -> int:
    """Drop every transformer block after the first `keep`. Returns the resulting depth.

    Authorship signal sits in the early and middle blocks, so cutting the top of a large
    decoder costs little accuracy and makes training and inference proportionally cheaper.
    """
    for path in _LAYER_PATHS:
        parent, ok = model, True
        parts = path.split(".")
        for part in parts[:-1]:
            if not hasattr(parent, part):
                ok = False
                break
            parent = getattr(parent, part)
        if not ok or not hasattr(parent, parts[-1]):
            continue
        blocks = getattr(parent, parts[-1])
        if isinstance(blocks, nn.ModuleList):
            keep = min(int(keep), len(blocks))
            setattr(parent, parts[-1], nn.ModuleList(list(blocks)[:keep]))
            model.config.num_hidden_layers = keep
            return keep
    raise ValueError(f"could not locate the transformer blocks of {type(model).__name__}")


def prepare_backbone(mcfg: dict, device: str) -> tuple[nn.Module, list[int]]:
    """Load a backbone the way a neural member asks for it. Returns it with the hidden-state indices to read.

    Shared by both pathways, so the fixed head and the option reader always sit on an identically
    prepared transformer: same truncation, same LoRA adapters, same precision.
    """
    lora = mcfg.get("lora")
    four_bit = bool(mcfg.get("load_in_4bit"))
    # full fine-tuning keeps fp32 weights and relies on autocast; LoRA can keep the frozen base in half precision
    backbone = load_backbone(mcfg["backbone"], mcfg.get("dtype", "auto" if lora else "float32"), device, four_bit)
    if mcfg.get("keep_layers"):
        truncate_layers(backbone, int(mcfg["keep_layers"]))
    layers = resolve_layers(mcfg.get("layers", [1.0]), int(backbone.config.num_hidden_layers))
    if mcfg.get("gradient_checkpointing"):
        # transformers 5 renamed the switch; older releases only have the first name
        enable = getattr(backbone, "activation_checkpointing_enable", None) or backbone.gradient_checkpointing_enable
        enable()
    if lora:
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

        if four_bit:
            backbone = prepare_model_for_kbit_training(
                backbone, use_gradient_checkpointing=bool(mcfg.get("gradient_checkpointing")))
        backbone = get_peft_model(backbone, LoraConfig(
            r=int(lora.get("r", 16)), lora_alpha=int(lora.get("alpha", 32)),
            lora_dropout=float(lora.get("dropout", 0.05)), bias="none",
            target_modules=lora.get("target_modules", "all-linear"),
        ))
    elif mcfg.get("freeze_backbone"):
        for p in backbone.parameters():
            p.requires_grad_(False)
    return backbone, layers
