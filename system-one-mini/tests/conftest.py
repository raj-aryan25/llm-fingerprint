"""Fixtures for the wiring tests: a random 2-layer encoder and a few dozen toy sentences.

Nothing is downloaded and nothing meaningful is learned; the tests check shapes, bookkeeping and
that each code path runs.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from s1mini.schema import Schema

REPO = Path(__file__).resolve().parents[1]
FILLER = ("the of and to in is that it was for on are as with they be at one have this from or had by but "
          "some what there we can out other were all your when up use word how said an each she which do").split()


@pytest.fixture(scope="session")
def schema() -> Schema:
    """4 parents, 10 leaves; "other" appears under two parents and "spam" is an only child."""
    return Schema.from_yaml(REPO / "tasks" / "example_support_routing.yaml")


def toy_frame(schema: Schema, n_groups: int, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for group in range(n_groups):
        for leaf, (parent, child) in enumerate(schema.decode(range(schema.n_leaves))):
            words = list(rng.choice(FILLER, size=24))
            for k in rng.choice(24, size=5, replace=False):
                words[k] = f"sig{leaf}"
            rows.append({"message": " ".join(words).capitalize() + ".", "department": parent, "queue": child,
                         "ticket": f"g{seed}_{group}"})
    return pd.DataFrame(rows)


COLUMNS = {"state": "message", "step2": "queue", "step1": "department", "group": "ticket"}


@pytest.fixture(scope="session")
def tiny_encoder(tmp_path_factory, schema) -> str:
    from tokenizers import Tokenizer, models, pre_tokenizers, processors, trainers
    from transformers import BertConfig, BertModel, PreTrainedTokenizerFast

    from s1mini.codec import Layout

    path = tmp_path_factory.mktemp("tiny_encoder")
    layout = Layout(schema)
    corpus = list(toy_frame(schema, 3, seed=5)["message"]) + [q.text for q in layout.questions] + [s.text for s in layout.slots]
    specials = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
    tok = Tokenizer(models.WordPiece(unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    tok.train_from_iterator(corpus, trainers.WordPieceTrainer(vocab_size=500, special_tokens=specials))
    tok.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", pair="[CLS] $A [SEP] $B [SEP]",
        special_tokens=[("[CLS]", tok.token_to_id("[CLS]")), ("[SEP]", tok.token_to_id("[SEP]"))])
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="[UNK]", pad_token="[PAD]", cls_token="[CLS]",
                                   sep_token="[SEP]", mask_token="[MASK]")
    fast.save_pretrained(path)
    BertModel(BertConfig(vocab_size=len(fast), hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
                         intermediate_size=64, max_position_embeddings=512)).save_pretrained(path)
    return str(path)
