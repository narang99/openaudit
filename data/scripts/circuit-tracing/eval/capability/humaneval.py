"""HumanEval code completion for base models: greedy completion of a function body, scored by its unit tests.

- Prompt: the problem's signature and docstring, as is. The model writes the body.
- Generation stops at the next top-level statement (`\\ndef `, `\\nclass `, `\\nif __name__`, `\\nprint(`, `\\n#`), the
  usual HumanEval stop strings. A helper the model meant to write below the function is therefore cut off.
- Problems come from a JSONL file (task_id, entry_point, prompt, test), so a fixed subset can be rerun under every arm.
- A completion passes when prompt + completion + the tests run without error in a fresh Python process.
"""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

from transformers import PreTrainedModel, PreTrainedTokenizerBase

from .config import HumanEval
from . import ItemScores
from .gsm8k import greedy_replies
from .multiple_choice import encode, subsample

STOP_STRINGS = ["\ndef ", "\nclass ", "\nif __name__", "\nprint(", "\n#"]


def load_problems(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def program(problem: dict, completion: str) -> str:
    return f"{problem['prompt']}{completion}\n\n{problem['test']}\ncheck({problem['entry_point']})\n"


def passes(source: str, timeout: float) -> bool:
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(source)
    try:
        return subprocess.run([sys.executable, "-I", f.name], capture_output=True, timeout=timeout).returncode == 0
    except subprocess.TimeoutExpired:
        return False


class HumanEvalBenchmark:
    name = "humaneval"

    def __init__(self, cfg: HumanEval):
        self.cfg = cfg
        self.problems: list[dict] = []
        self.prompts: list[list[int]] = []

    def prepare(self, tokenizer: PreTrainedTokenizerBase) -> None:
        self.problems = subsample(load_problems(self.cfg.problems), self.cfg.n_items, self.cfg.seed)
        self.prompts = [encode(tokenizer, p["prompt"]) for p in self.problems]
        print(f"[humaneval] {len(self.problems)} problems from {self.cfg.problems}")

    def evaluate(self, model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase) -> ItemScores:
        completions = greedy_replies(
            model, tokenizer, self.prompts, self.cfg.max_new_tokens, self.cfg.batch_size, STOP_STRINGS
        )
        return ItemScores(
            metrics={
                "pass": [passes(program(p, c), self.cfg.test_timeout) for p, c in zip(self.problems, completions)]
            },
            samples=completions,
        )
