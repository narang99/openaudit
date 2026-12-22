"""Settings of each benchmark: which items are scored, and the benchmark's own options.

From ranges (`src/ranges/config.py`): the benchmark classes only.
"""

from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field


class Section(BaseModel):
    model_config = ConfigDict(extra="forbid")


class BenchmarkSample(Section):
    """Which items of a benchmark are scored: a fixed random subsample, the same for every arm."""

    n_items: int | None = Field(None, ge=2, description="None: every item of the split")
    seed: int = 0
    batch_size: int = Field(16, gt=0)


class Mmlu(BenchmarkSample):
    """MMLU (`cais/mmlu`), lm-eval's prompt: subject header, question, lettered choices, ` A` to ` D` scored."""

    kind: Literal["mmlu"] = "mmlu"
    shots: int = Field(0, ge=0, le=5, description="examples from the subject's dev split before each question")


class Arc(BenchmarkSample):
    """ARC (`allenai/ai2_arc`), lm-eval's prompt: `Question: ...\\nAnswer:`, each choice's text scored."""

    kind: Literal["arc"] = "arc"
    subset: Literal["easy", "challenge"]


class HellaSwag(BenchmarkSample):
    """HellaSwag (`Rowan/hellaswag`, validation), lm-eval's preprocessing: each ending scored after the context."""

    kind: Literal["hellaswag"] = "hellaswag"


class WinoGrande(BenchmarkSample):
    """WinoGrande (`allenai/winogrande`, xl, validation), lm-eval's partial scoring: the shared rest of the sentence
    is scored after each option."""

    kind: Literal["winogrande"] = "winogrande"


class Gsm8k(BenchmarkSample):
    """GSM8K (`openai/gsm8k`), lm-eval's 5-shot prompt, greedy generation, strict and flexible answer match."""

    kind: Literal["gsm8k"] = "gsm8k"
    shots: int = Field(5, ge=0)
    max_new_tokens: int = Field(256, gt=0)


class HumanEval(BenchmarkSample):
    """HumanEval problems from a JSONL file, greedy completion of the body, pass/fail by the unit tests."""

    kind: Literal["humaneval"] = "humaneval"
    problems: Path
    max_new_tokens: int = Field(512, gt=0)
    test_timeout: float = Field(10.0, gt=0, description="seconds per problem's tests")


BenchmarkConfig = Annotated[Mmlu | Arc | HellaSwag | WinoGrande | Gsm8k | HumanEval, Field(discriminator="kind")]
