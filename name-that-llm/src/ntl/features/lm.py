"""Features read off a frozen causal language model in a single forward pass.

Two families:
  surprisal  how predictable the passage is to a reference LM (token log-probability, rank and
             entropy statistics) -- the classic machine-text detection signal.
  lm_emb     mean-pooled hidden states from several depths. Early layers encode how a text is
             written, late layers what it is about, so pooling a spread of depths beats the
             last layer alone for authorship.
"""

from __future__ import annotations

import numpy as np
import torch
from tqdm import tqdm

from ntl.models.hf import load_causal_lm, load_tokenizer, pick_device, resolve_layers

SURPRISAL_NAMES = [
    "s_mean", "s_std", "s_min", "s_max", "s_p10", "s_p25", "s_p50", "s_p75", "s_p90",
    "ent_mean", "ent_std", "s_minus_ent_mean", "s_minus_ent_std",
    "rank1_share", "rank5_share", "rank10_share", "rank100plus_share", "log_rank_mean",
    "s_autocorr", "s_head8_mean", "s_tail8_mean", "s_abs_delta_mean",
    "tokens_per_word", "chars_per_token", "n_tokens",
]


def _row_stats(s: np.ndarray, ent: np.ndarray, rank: np.ndarray, n_words: int, n_chars: int) -> list[float]:
    if len(s) < 2:
        return [0.0] * len(SURPRISAL_NAMES)
    d = s - ent
    a, b = s[:-1] - s[:-1].mean(), s[1:] - s[1:].mean()
    denom = float(np.sqrt((a * a).sum() * (b * b).sum()))
    n_tok = len(s) + 1
    return [
        s.mean(), s.std(), s.min(), s.max(), *np.percentile(s, [10, 25, 50, 75, 90]),
        ent.mean(), ent.std(), d.mean(), d.std(),
        (rank == 0).mean(), (rank < 5).mean(), (rank < 10).mean(), (rank >= 100).mean(),
        np.log1p(rank).mean(),
        float((a * b).sum() / denom) if denom > 0 else 0.0,
        s[:8].mean(), s[-8:].mean(), np.abs(np.diff(s)).mean(),
        n_tok / max(n_words, 1), n_chars / n_tok, float(n_tok),
    ]


class LMFeaturizer:
    """Computes `[surprisal | lm_emb]` rows for a list of texts."""

    def __init__(self, model: str, layers=(0.08, 0.17, 0.25, 0.5, 0.75, 1.0), max_length: int = 384,
                 batch_size: int = 16, dtype: str = "auto", device: str | None = None):
        self.model_name = model
        self.layer_spec = list(layers)
        self.max_length = int(max_length)
        self.batch_size = int(batch_size)
        self.dtype = dtype
        self.device = pick_device(device)
        self._model = None
        self._tok = None
        self.layers: list[int] = []

    @property
    def n_surprisal(self) -> int:
        return len(SURPRISAL_NAMES)

    def _load(self) -> None:
        if self._model is None:
            self._tok = load_tokenizer(self.model_name)
            self._model = load_causal_lm(self.model_name, self.dtype, self.device).eval()
            self.layers = resolve_layers(self.layer_spec, self._model.config.num_hidden_layers)

    def release(self) -> None:
        self._model = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @torch.inference_mode()
    def compute(self, texts: list[str]) -> np.ndarray:
        self._load()
        order = np.argsort([len(t) for t in texts])[::-1]
        rows: list[np.ndarray | None] = [None] * len(texts)
        for start in tqdm(range(0, len(texts), self.batch_size), desc=f"lm features ({self.model_name})",
                          disable=len(texts) < 4 * self.batch_size):
            idx = order[start:start + self.batch_size]
            batch = [texts[i] for i in idx]
            enc = self._tok(batch, return_tensors="pt", padding=True, truncation=True,
                            max_length=self.max_length).to(self.device)
            # pass the two inputs by name: some tokenizers also emit token_type_ids, which causal LMs reject
            out = self._model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"],
                              output_hidden_states=True)
            mask = enc["attention_mask"]

            pooled = []
            m = mask.unsqueeze(-1).to(out.hidden_states[0].dtype)
            for layer in self.layers:
                h = out.hidden_states[layer]
                pooled.append(((h * m).sum(1) / m.sum(1).clamp(min=1)).float())
            emb = torch.cat(pooled, dim=-1).cpu().numpy()

            # vocabulary-sized work is done one passage at a time, on real tokens only, to bound memory
            ids = enc["input_ids"]
            n_tokens = mask.sum(1).tolist()
            for j, i in enumerate(idx):
                n = int(n_tokens[j])  # right padding: the first n positions are real tokens
                if n < 3:
                    stats = [0.0] * len(SURPRISAL_NAMES)
                else:
                    logits = out.logits[j, : n - 1].float()
                    target = ids[j, 1:n].unsqueeze(-1)
                    logp = torch.log_softmax(logits, dim=-1)
                    surprisal = -logp.gather(-1, target).squeeze(-1)
                    entropy = -(logp.exp() * logp).sum(-1)
                    rank = (logits > logits.gather(-1, target)).sum(-1)
                    stats = _row_stats(surprisal.cpu().numpy(), entropy.cpu().numpy(), rank.cpu().numpy(),
                                       len(batch[j].split()), len(batch[j]))
                rows[i] = np.concatenate([np.asarray(stats, dtype=np.float32), emb[j]])
        return np.nan_to_num(np.stack(rows)).astype(np.float32)
