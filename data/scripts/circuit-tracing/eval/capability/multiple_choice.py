"""Multiple-choice benchmarks scored by log-likelihood, as lm-eval does.

- An item is a list of options, each a (context, continuation) pair. The model scores each continuation's tokens.
  - Most benchmarks share the context and vary the continuation; WinoGrande varies the context instead.
- `acc`: the option with the highest summed log-probability is the answer.
- `acc_norm`: the same, divided by the continuation's length in characters.

Context and continuation:

- The context is the text the model is given. The continuation is the text whose probability is scored.
- Nothing is generated. The model only says how likely it finds each continuation after its context.
- What the two hold depends on the benchmark. `sources.py` shows a real item of each.
  - MMLU: the context ends in `Answer:`. The continuation is a letter, ` A` to ` D`.
  - ARC: the context ends in `Answer:`. The continuation is the choice's text.
  - HellaSwag: the context is the start of a story. The continuation is one possible ending.
  - WinoGrande: the context is the sentence up to the blank, with an option filled in.
    The continuation is the rest of the sentence, the same for both options.

Scoring example for the ARC question `What causes sound?`. The log-probabilities are made up.

    continuation     summed log-prob   characters   per character
    " sunlight"            -9.0             9           -1.00
    " vibrations"         -10.0            11           -0.91   <- correct
    " x-rays"             -12.0             7           -1.71
    " pitch"              -11.0             6           -1.83

- `acc` takes the highest sum (closest to 0): ` sunlight`, so the item is wrong.
- `acc_norm` takes the highest per character value: ` vibrations`, so the item is right.
- A longer continuation sums more negative numbers. Dividing by its length corrects for that.
- WinoGrande reports only `acc`. Its two continuations are equal, so dividing would change nothing.
"""

import random
from collections.abc import Callable
from typing import NamedTuple

import torch
from jaxtyping import Float
from pydantic import BaseModel
from torch import Tensor
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from .batching import Batch, ReadBatch, batches, longest_first, map_rows
from .config import BenchmarkSample
from . import ItemScores


class Option(NamedTuple):
    """One candidate answer, as text. ARC: `("Question: What causes sound?\\nAnswer:", " vibrations")`."""

    context: str
    continuation: str


class MCItem(BaseModel):
    """One question. `answer` is the index of the correct option."""

    options: list[Option]
    answer: int


class TokenizedOption(NamedTuple):
    context: list[int]
    continuation: list[int]


def encode(tokenizer: PreTrainedTokenizerBase, text: str) -> list[int]:
    return tokenizer(text, add_special_tokens=False)["input_ids"]


def tokenize_option(tokenizer: PreTrainedTokenizerBase, option: Option) -> TokenizedOption:
    """Context and continuation are encoded apart, so the scored tokens are exactly the continuation's."""
    tokens = TokenizedOption(encode(tokenizer, option.context), encode(tokenizer, option.continuation))
    assert tokens.context and tokens.continuation, f"empty context or continuation: {option}"
    return tokens


def subsample[T](items: list[T], n_items: int | None, seed: int) -> list[T]:
    """A fixed random subset, kept in the dataset's order."""
    if n_items is None or n_items >= len(items):
        return items
    keep = sorted(random.Random(seed).sample(range(len(items)), n_items))
    return [items[i] for i in keep]


def continuation_batch(batch: Batch, rows: list[TokenizedOption]) -> ReadBatch:
    """Read the positions that predict a continuation token: position p predicts token p + 1.

    With 3 context tokens and 2 continuation tokens (split by hand for the example):

        position   0         1        2         3        4
        token      What      causes   sound?    vib      rations
        read                          yes       yes
        predicts                      vib       rations

    Reading starts one position before the continuation and stops one before its end.
    """
    read = torch.zeros_like(batch.attention_mask, dtype=torch.bool)
    for j, i in enumerate(batch.index):
        r = rows[i]
        read[j, len(r.context) - 1 : len(r.context) + len(r.continuation) - 1] = True
    return ReadBatch(batch.input_ids, batch.attention_mask, read)


def summed_continuation_log_probs(model: PreTrainedModel, batch: ReadBatch) -> Float[Tensor, " row"]:
    """Per row: the sum of the log-probabilities of its continuation's tokens.

    Two options of one question. The token split and the numbers are made up.

        position      0      1        2        3        4
        row 0         What   causes   sound?   vib      rations
        row 1         What   causes   sound?   pitch    <pad>

        read, row 0   -      -        yes      yes      -
        read, row 1   -      -        yes      -        -

    - `next_tokens` is the input shifted left, so each position holds the token it should predict.
      - Row 0 reads `vib` and `rations`. Row 1 reads `pitch`.
    - Each read position gives a log-probability for its next token, say -4 and -1 for row 0, and -6 for row 1.
    - The result is one sum per row: `[-5, -6]`.
    - `log_softmax` runs only on the read positions. On the whole batch it would take much more memory.
    """
    logits = model(input_ids=batch.input_ids, attention_mask=batch.attention_mask, use_cache=False).logits
    next_tokens = batch.input_ids.roll(-1, dims=1)
    sums = []
    for row_logits, row_next_tokens, read in zip(logits, next_tokens, batch.read):
        log_probs = row_logits[read].float().log_softmax(-1)
        sums.append(log_probs.gather(-1, row_next_tokens[read][:, None]).sum())
    return torch.stack(sums)


@torch.no_grad()
def continuation_log_probs(
    model: PreTrainedModel, rows: list[TokenizedOption], pad_id: int, batch_size: int
) -> list[float]:
    """Summed log-probability of each row's continuation. Rows are batched longest first, to waste little padding."""
    tokens = [r.context + r.continuation for r in rows]
    batched = batches(tokens, pad_id, batch_size, model.device, order=longest_first(tokens))
    return map_rows(
        batched, lambda batch: summed_continuation_log_probs(model, continuation_batch(batch, rows)).tolist()
    )


def argmax(values: list[float]) -> int:
    return max(range(len(values)), key=values.__getitem__)


class MultipleChoice:
    """One multiple-choice benchmark: its items come from `load`, subsampled by `sample`."""

    def __init__(self, name: str, load: Callable[[], list[MCItem]], sample: BenchmarkSample, normalized: bool = True):
        self.name = name
        self.load = load
        self.sample = sample
        self.normalized = normalized
        self.items: list[MCItem] = []
        self.rows: list[TokenizedOption] = []

    def prepare(self, tokenizer: PreTrainedTokenizerBase) -> None:
        self.items = subsample(self.load(), self.sample.n_items, self.sample.seed)
        self.rows = [tokenize_option(tokenizer, o) for item in self.items for o in item.options]
        print(f"[{self.name}] {len(self.items)} items, {len(self.rows)} options")

    def evaluate(self, model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase) -> ItemScores:
        flat = continuation_log_probs(model, self.rows, tokenizer.pad_token_id, self.sample.batch_size)
        acc, acc_norm, start = [], [], 0
        for item in self.items:
            scores = flat[start : start + len(item.options)]
            start += len(item.options)
            per_char = [s / len(o.continuation) for s, o in zip(scores, item.options)]
            acc.append(argmax(scores) == item.answer)
            acc_norm.append(argmax(per_char) == item.answer)
        metrics = {"acc": acc, "acc_norm": acc_norm} if self.normalized else {"acc": acc}
        return ItemScores(metrics=metrics)
