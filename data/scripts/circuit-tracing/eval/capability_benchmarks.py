"""Capability benchmarks on Gemma 2 2B with every MLP replaced by the neuron baseline.

The benchmarks are in eval/capability/ (from https://github.com/narang99/ranges, commit c97af5d): lm-eval's prompts
and scoring, and a paired standard error per arm.

  .venv/bin/python eval/capability_benchmarks.py --runs runs --group mc --out runs/benchmarks   # MMLU, ARC, HellaSwag, WinoGrande
  .venv/bin/python eval/capability_benchmarks.py --runs runs --group gen --out runs/benchmarks  # GSM8K, HumanEval

The gen group runs code that the model writes (HumanEval). Run it on a machine without secrets.
About 40 min per group on one RTX PRO 6000.

Arms: intact; neurons (top 64, no correction); recon, skip, recon_skip, linear (least squares); recon-kl,
recon_skip-kl, linear-kl (KL-trained). All arms answer the same items. Each arm's KL to the intact model is measured
first on error_stats.py's 32 Pile windows, and must equal the known value (within 5%). This checks that ReplacedMlp
computes what neurons.py computes.

Every prompt starts with BOS, which Gemma needs (the ranges code was written for Qwen, which has none).

The model is Hugging Face's Gemma, not the eval's. The eval loads Gemma through llamascopium, whose loader keeps
TransformerLens's center_unembed on (TransformerLens's own from_pretrained turns it off for a logit cap). It centres
the logits before Gemma's final softcap, which changes the probabilities: the KL of the intact models is 0.10 between
the two. Both KLs are printed.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import torch
from datasets import load_dataset
from jaxtyping import Bool, Float, Int
from safetensors.torch import load_file
from torch import Tensor, nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from capability import Benchmark, benchmark_for
from capability.config import Arc, BenchmarkConfig, Gsm8k, HellaSwag, HumanEval, Mmlu, WinoGrande
from capability.multiple_choice import TokenizedOption
from capability.stats import paired_change

LEAST_SQUARES, KL_TRAINED = "neuron-fits-k64-fixed", "neuron-kl-k64-fixed"
ARMS = {
    "neurons": None,
    "recon": f"{LEAST_SQUARES}/recon",
    "skip": f"{LEAST_SQUARES}/skip",
    "recon_skip": f"{LEAST_SQUARES}/recon_skip",
    "linear": f"{LEAST_SQUARES}/linear",
    "recon-kl": f"{KL_TRAINED}/recon",
    "recon_skip-kl": f"{KL_TRAINED}/recon_skip",
    "linear-kl": f"{KL_TRAINED}/linear",
}
"""Each arm's correction folder under --runs. `neurons` has no correction."""

KNOWN_KL = {
    "neurons": 6.821,
    "recon": 4.326,
    "skip": 1.705,
    "recon_skip": 1.575,
    "linear": 4.529,
    "recon-kl": 0.541,
    "recon_skip-kl": 0.354,
    "linear-kl": 1.191,
}
"""error_stats.py's substitution KL of each arm (TransformerLens), which the port must reproduce."""

Hidden = Float[Tensor, "batch pos d_model"]


# --- The replaced MLP, on Hugging Face's Gemma ---------------------------------------------------------------


class ReplacedMlp(nn.Module):
    """One layer's pre-norm, MLP and post-norm as one map, in float32: neurons.py's forward pass.

    Top-k neurons by |activation| (k = 64), the fixed post-norm scale, then the correction
    out = y W_recon + x W_skip + b. `linear` arms have no neurons: out = x W_skip + b.
    """

    def __init__(self, layer: nn.Module, correction: dict[str, Tensor] | None, scale: float, linear: bool, k: int = 64):
        super().__init__()
        self.mlp, self.pre_norm, self.post_norm = (
            layer.mlp,
            layer.pre_feedforward_layernorm,
            layer.post_feedforward_layernorm,
        )
        self.correction, self.scale, self.linear, self.k = correction, scale, linear, k

    def forward(self, hidden: Hidden) -> Hidden:
        x = hidden.float()
        x = x / (x.pow(2).mean(-1, keepdim=True) + self.pre_norm.eps).sqrt()
        out = 0
        if not self.linear:
            out = self.neuron_output(x * (1 + self.pre_norm.weight.float()))
            if self.correction:
                out = out @ self.correction["W_recon"]
        if self.correction:
            out = out + x @ self.correction["W_skip"] + self.correction["b"]
        return out.to(hidden.dtype)

    def neuron_output(self, z: Hidden) -> Hidden:
        """The top-k neurons through the down projection and the post-norm (with its fixed scale)."""
        activations = self.mlp.act_fn(z @ self.mlp.gate_proj.weight.float().T) * (z @ self.mlp.up_proj.weight.float().T)
        top = activations.abs().topk(self.k, -1).indices
        activations = torch.zeros_like(activations).scatter_(-1, top, activations.gather(-1, top))
        return (activations @ self.mlp.down_proj.weight.float().T) * self.scale * (1 + self.post_norm.weight.float())


Swap = list[tuple[nn.Module, nn.Module, nn.Module]]
"""Per layer: the modules in the pre-norm, MLP and post-norm slots."""


def replaced_layers(model: Any, runs: Path, arm: str) -> Swap:
    """The modules that replace every layer's MLP for `arm`. The norms become identities: ReplacedMlp applies them."""
    scale = load_file(str(runs / "neuron-post-scale.safetensors"))["scale"]
    swap = []
    for index, layer in enumerate(model.model.layers):
        correction = None
        if ARMS[arm]:
            tensors = load_file(str(runs / ARMS[arm] / f"layer_{index:02d}.safetensors"))
            correction = {name: t.float().to(model.device) for name, t in tensors.items()}
        replaced = ReplacedMlp(layer, correction, float(scale[index]), linear=arm.startswith("linear"))
        swap.append((nn.Identity(), replaced, nn.Identity()))
    return swap


def mlp_slots(model: Any) -> Swap:
    return [(l.pre_feedforward_layernorm, l.mlp, l.post_feedforward_layernorm) for l in model.model.layers]


def fill_mlp_slots(model: Any, modules: Swap) -> None:
    for layer, (pre_norm, mlp, post_norm) in zip(model.model.layers, modules):
        layer.pre_feedforward_layernorm, layer.mlp, layer.post_feedforward_layernorm = pre_norm, mlp, post_norm


@contextmanager
def swapped(model: Any, modules: Swap | None) -> Iterator[None]:
    """The model runs with `modules` in its MLP slots while the context is open. None: the intact model."""
    if modules is None:
        yield
        return
    intact = mlp_slots(model)
    fill_mlp_slots(model, modules)
    try:
        yield
    finally:
        fill_mlp_slots(model, intact)


# --- KL check of the port -----------------------------------------------------------------------------------


def pile_windows(tokenizer: Any, n: int = 32, ctx: int = 1024) -> Int[Tensor, "window pos"]:
    """error_stats.py's windows: Pile val documents joined with BOS, cut into windows that start with BOS."""
    stream, windows = [], []
    val = load_dataset("monology/pile-uncopyrighted", data_files={"val": "val.jsonl.zst"}, split="val", streaming=True)
    for doc in val:
        stream += [tokenizer.bos_token_id] + tokenizer(doc["text"], add_special_tokens=False)["input_ids"]
        while len(stream) >= ctx - 1 and len(windows) < n:
            windows.append([tokenizer.bos_token_id] + stream[: ctx - 1])
            stream = stream[ctx - 1 :]
        if len(windows) >= n:
            return torch.tensor(windows)
    raise ValueError(f"the Pile val split has fewer than {n} windows of {ctx} tokens")


def next_token_log_probs(model: Any, tokens: Int[Tensor, "1 pos"], scored: Bool[Tensor, " pos"]) -> list[Tensor]:
    """Next-token log-probs as Gemma computes them, and as OpenAudit's evals do.

    The evals' model (llamascopium's TransformerLens loader, with center_unembed) subtracts the mean over the vocabulary
    from the logits. That is harmless before a softmax, but Gemma caps its logits with a tanh first, so the
    probabilities change.
    """
    hidden = model.model(input_ids=tokens, use_cache=False).last_hidden_state[0, :-1][scored]
    logits, cap = hidden.float() @ model.lm_head.weight.float().T, model.config.final_logit_softcapping
    centred = logits - logits.mean(-1, keepdim=True)
    return [(cap * torch.tanh(x / cap)).log_softmax(-1) for x in (logits, centred)]


@torch.no_grad()
def substitution_kl(model: Any, modules: Swap, windows: Tensor, bos: int) -> dict[str, float]:
    """KL and top-1 agreement to the intact model, on Gemma's own output and on OpenAudit's (centred) output."""
    totals, n = torch.zeros(4), 0
    for tokens in windows.split(1):
        tokens = tokens.to(model.device)
        scored = tokens[0, 1:].ne(bos)
        intact = next_token_log_probs(model, tokens, scored)
        with swapped(model, modules):
            replaced = next_token_log_probs(model, tokens, scored)
        per_window = []
        for p, q in zip(intact, replaced):
            per_window += [float((p.exp() * (p - q)).sum()), float((p.argmax(-1) == q.argmax(-1)).sum())]
        totals += torch.tensor(per_window)
        n += int(scored.sum())
    kl, top1, kl_openaudit, top1_openaudit = (totals / n).tolist()
    return {"kl": kl, "top1": top1, "kl_openaudit": kl_openaudit, "top1_openaudit": top1_openaudit}


def check_port(arm: str, measured: dict[str, float]) -> None:
    known = KNOWN_KL.get(arm)
    print(
        f"[check] {arm} KL {measured['kl_openaudit']:.3f} (known {known}), top-1 {measured['top1_openaudit']:.3f}; "
        f"with Gemma's own output: KL {measured['kl']:.3f}, top-1 {measured['top1']:.3f}",
        flush=True,
    )
    assert known is None or abs(measured["kl_openaudit"] - known) < 0.05 * known + 0.01, (
        f"{arm}: the port does not reproduce the known KL"
    )


# --- Benchmarks ---------------------------------------------------------------------------------------------


def benchmark_configs(group: str, limit: int | None, out: Path) -> list[BenchmarkConfig]:
    """The items of each benchmark: all of them for ARC and WinoGrande, a fixed subsample for the rest."""

    def n(items: int) -> int:
        return min(items, limit) if limit else items

    if group == "mc":
        return [
            Mmlu(n_items=n(4000), batch_size=16),
            Arc(subset="easy", n_items=n(2376), batch_size=64),
            Arc(subset="challenge", n_items=n(1172), batch_size=64),
            HellaSwag(n_items=n(2000), batch_size=32),
            WinoGrande(n_items=n(1267), batch_size=64),
        ]
    problems = out / "humaneval.jsonl"
    rows = load_dataset("openai/openai_humaneval", split="test")
    problems.write_text("".join(json.dumps(dict(r)) + "\n" for r in rows))
    return [Gsm8k(n_items=n(500), batch_size=64), HumanEval(problems=problems, n_items=n(164), batch_size=64)]


def prepared_with_bos(config: BenchmarkConfig, tokenizer: Any) -> Benchmark:
    """Load and tokenize a benchmark, then start every prompt with BOS."""
    benchmark = benchmark_for(config)
    benchmark.prepare(tokenizer)
    bos = tokenizer.bos_token_id
    if hasattr(benchmark, "rows"):  # multiple choice
        benchmark.rows = [TokenizedOption([bos] + row.context, row.continuation) for row in benchmark.rows]
    else:  # generation
        benchmark.prompts = [[bos] + prompt for prompt in benchmark.prompts]
    return benchmark


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--runs", type=Path, required=True, help="Folder with the correction folders and the post-norm scale"
    )
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--group", choices=["mc", "gen"], required=True)
    ap.add_argument("--limit", type=int, help="At most this many items per benchmark (for a quick check)")
    ap.add_argument("--model", default="google/gemma-2-2b", help="Name, or a local folder")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    # Gemma 2 needs eager attention: the other implementations skip its attention softcap.
    model = (
        AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, attn_implementation="eager")
        .cuda()
        .eval()
    )
    benchmarks = [
        prepared_with_bos(config, tokenizer) for config in benchmark_configs(args.group, args.limit, args.out)
    ]
    windows = pile_windows(tokenizer)

    results: dict[str, dict] = {"kl_check": {}, "benchmarks": {}}
    item_scores: dict[str, dict] = {b.name: {} for b in benchmarks}
    for arm in ["intact", *ARMS]:
        modules = None if arm == "intact" else replaced_layers(model, args.runs, arm)
        if modules is not None:
            measured = substitution_kl(model, modules, windows, tokenizer.bos_token_id)
            results["kl_check"][arm] = measured | {"known_kl": KNOWN_KL.get(arm)}
            check_port(arm, measured)
        for benchmark in benchmarks:
            t0 = time.time()
            with swapped(model, modules):
                scores = benchmark.evaluate(model, tokenizer)
            item_scores[benchmark.name][arm] = scores.model_dump()
            intact = item_scores[benchmark.name]["intact"]["metrics"]
            changes = {
                metric: paired_change(intact[metric], items).model_dump() for metric, items in scores.metrics.items()
            }
            results["benchmarks"].setdefault(benchmark.name, {})[arm] = changes
            summary = ", ".join(
                f"{m} {c['ablated']:.1f}% ({c['change']:+.1f} ± {1.96 * c['sem']:.1f})" for m, c in changes.items()
            )
            print(f"[bench] {benchmark.name} {arm}: {summary} {time.time() - t0:.0f}s", flush=True)
            (args.out / f"{benchmark.name}_items.json").write_text(json.dumps(item_scores[benchmark.name]))
            (args.out / f"benchmarks_{args.group}.json").write_text(json.dumps(results, indent=2))
    print("[bench] done", flush=True)


if __name__ == "__main__":
    main()
