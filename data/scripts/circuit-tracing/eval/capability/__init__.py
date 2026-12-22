"""Capability benchmarks, scored per item, on whatever model they are handed: intact, or with its MLPs replaced.

From https://github.com/narang99/ranges (commit c97af5d, `src/ranges/benchmarks`), by the same author. Only the
imports change (the settings classes are in `config.py`, the batching helpers in `batching.py`), and the code is
formatted with ruff at 120 columns.
eval/capability_benchmarks.py runs them on Gemma 2 2B with every MLP replaced by the neuron baseline.

- `Benchmark` is the protocol. A benchmark never knows about ablation: the driver wraps `evaluate` in an ablation.
  - `prepare` loads, subsamples and tokenizes once. `evaluate` runs the model and scores every item.
- Two kinds:
  - multiple choice (`multiple_choice`): MMLU, ARC, HellaSwag, WinoGrande, scored by log-likelihood;
  - generation (`gsm8k`): GSM8K, greedy decoding and answer extraction.
- Prompts are raw few-shot text, no chat template, as in Goodfire's log-likelihood suite (lm-eval formats).
- A new benchmark is a config class in the `BenchmarkConfig` union and one case in `benchmark_for`.
"""

from typing import Protocol

from pydantic import BaseModel
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from .config import Arc, BenchmarkConfig, Gsm8k, HellaSwag, HumanEval, Mmlu, WinoGrande


class ItemScores(BaseModel):
    """Per-item correctness for each metric, in item order, so arms can be compared item by item."""

    metrics: dict[str, list[bool]]
    samples: list[str] = []
    """Generated text per item, for generation benchmarks."""


class Benchmark(Protocol):
    name: str

    def prepare(self, tokenizer: PreTrainedTokenizerBase) -> None: ...

    def evaluate(self, model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase) -> ItemScores: ...


def benchmark_for(cfg: BenchmarkConfig) -> Benchmark:
    from . import sources
    from .gsm8k import Gsm8kBenchmark
    from .humaneval import HumanEvalBenchmark
    from .multiple_choice import MultipleChoice

    match cfg:
        case Mmlu(shots=shots):
            return MultipleChoice("mmlu", lambda: sources.mmlu(shots), cfg)
        case Arc(subset=subset):
            return MultipleChoice(f"arc_{subset}", lambda: sources.arc(subset), cfg)
        case HellaSwag():
            return MultipleChoice("hellaswag", sources.hellaswag, cfg)
        case WinoGrande():
            return MultipleChoice("winogrande", sources.winogrande, cfg, normalized=False)
        case Gsm8k():
            return Gsm8kBenchmark(cfg)
        case HumanEval():
            return HumanEvalBenchmark(cfg)
