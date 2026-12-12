"""Shared fixtures for the wiring tests.

These tests check shapes, bookkeeping and that every code path runs. They build 2-3 layer
transformers with random weights and a few dozen toy sentences on the fly: no download, no real
data, and nothing a score could be read from.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ntl.taxonomy import Taxonomy

REPO = Path(__file__).resolve().parents[1]
FILLER = ("the of and to in is that it was for on are as with they be at one have this from or had by but "
          "some what there we can out other were all your when up use word how said an each she which do "
          "their time if will way about many then them would write like so these her long make thing see "
          "him two has look more day could go come did my sound no most number who over know water than").split()


@pytest.fixture(scope="session")
def tax() -> Taxonomy:
    return Taxonomy.from_yaml(REPO / "configs" / "taxonomy.yaml")


def toy_passage(label: int, prompt: int, rng: np.random.Generator, n_words: int = 40) -> str:
    """Filler words plus a few label- and prompt-specific tokens, with some punctuation."""
    words = list(rng.choice(FILLER, size=n_words))
    for k in rng.choice(n_words, size=6, replace=False):
        words[k] = f"sig{label}x{rng.integers(3)}"
    for k in rng.choice(n_words, size=3, replace=False):
        words[k] = f"topic{prompt}"
    text = " ".join(words)
    cut = len(text) // 2
    return text[:cut].capitalize() + ". " + text[cut:].strip().capitalize() + ("!" if label % 2 else ".")


def toy_frame(tax: Taxonomy, n_prompts: int, seed: int = 0, prefix: str = "p") -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for prompt in range(n_prompts):
        for label, name in enumerate(tax.models):
            rows.append({"id": f"{prefix}{prompt}_{label}", "prompt_id": f"{prefix}{prompt}",
                         "text": toy_passage(label, prompt + 100 * seed, rng), "model": name})
    return pd.DataFrame(rows)


def _corpus(tax: Taxonomy) -> list[str]:
    from ntl.models.reader import DEFAULT_NONE_LABEL, DEFAULT_QUESTIONS

    texts = list(toy_frame(tax, 4, seed=7)["text"])
    texts += list(tax.models) + list(tax.providers) + list(DEFAULT_QUESTIONS.values()) + [DEFAULT_NONE_LABEL]
    return texts + ["Passage:\n\n- ; | \n"]


@pytest.fixture(scope="session")
def tiny_encoder(tmp_path_factory, tax) -> str:
    """A random 2-layer BERT with a WordPiece tokenizer that has [CLS], [SEP] and [MASK]."""
    from tokenizers import Tokenizer, models, pre_tokenizers, processors, trainers
    from transformers import BertConfig, BertModel, PreTrainedTokenizerFast

    path = tmp_path_factory.mktemp("tiny_encoder")
    specials = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
    tok = Tokenizer(models.WordPiece(unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    tok.train_from_iterator(_corpus(tax), trainers.WordPieceTrainer(vocab_size=600, special_tokens=specials))
    tok.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", pair="[CLS] $A [SEP] $B [SEP]",
        special_tokens=[("[CLS]", tok.token_to_id("[CLS]")), ("[SEP]", tok.token_to_id("[SEP]"))])
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="[UNK]", pad_token="[PAD]", cls_token="[CLS]",
                                   sep_token="[SEP]", mask_token="[MASK]")
    fast.save_pretrained(path)
    BertModel(BertConfig(vocab_size=len(fast), hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
                         intermediate_size=64, max_position_embeddings=1024)).save_pretrained(path)
    return str(path)


@pytest.fixture(scope="session")
def tiny_decoder(tmp_path_factory, tax) -> str:
    """A random 3-layer Llama-style causal LM with a byte-level BPE tokenizer (no [MASK], no [CLS])."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    path = tmp_path_factory.mktemp("tiny_decoder")
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(_corpus(tax), trainers.BpeTrainer(
        vocab_size=700, special_tokens=["<|endoftext|>"], initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="<|endoftext|>")
    fast.save_pretrained(path)
    LlamaForCausalLM(LlamaConfig(vocab_size=len(fast), hidden_size=32, intermediate_size=64, num_hidden_layers=3,
                                 num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=1024,
                                 bos_token_id=None, eos_token_id=0, pad_token_id=0)).save_pretrained(path)
    return str(path)
