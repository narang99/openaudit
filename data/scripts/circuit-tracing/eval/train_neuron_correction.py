#!/usr/bin/env python
"""Train the neuron baseline's linear correction on reconstruction plus the KL of the model's output.

fit_neuron_correction.py fits each layer alone, by least squares, on the real model's activations. This
trainer adds the paper's KL term (arXiv 2610.24521, App. A.1): every MLP is replaced at once, and the loss is

  FVU + kl_weight * (FVU / KL).detach() * KL

- FVU: the mean over layers of each layer's fraction of variance unexplained, on the real model's inputs
  (as in the graph's error nodes and in recon_ev.py).
- KL: KL(real model || model with every MLP replaced) of the next-token distribution, per token.
- The scale follows Karvonen 2025 (arXiv 2503.17272), which the paper cites: a ratio, recomputed on every
  batch and detached, that makes the KL term the size of the reconstruction term. The paper gives no formula.
  We use FVU in the ratio, as its footnote says ("scaled to match the FVU loss"). Karvonen uses raw MSE and an
  overall factor of 0.5, which Adam and Muon ignore.

--kl-weight 0 trains on FVU alone: the control for "more training" against "the KL term".
Modes are those of fit_neuron_correction.py. `linear` has no neurons: if it does as well as the others, the
neurons are not what lowers the KL.

Like the paper: Muon for the matrices, Adam for the bias, a short warmup. Unlike the paper:
- starts from the least-squares fit (--init); the paper starts from the identity;
- trains on the Pile file that the fit uses; the paper uses FineWeb;
- uses windows of 1,024 tokens (the paper: 128) and decays the learning rate to 0.
The default learning rate, 3e-3, is from 150-step pilots of `recon` (1e-4 to 1e-2): 1e-2 had a lower KL but
spiked more and had a higher FVU.

Writes OUT/layer_XX.safetensors, which `--replacement neurons:OUT` loads, and OUT/train.jsonl. The saved step
is the one with the lowest validation KL, on Pile windows that error_stats.py does not score.
Needs the fixed post-MLP norm scale on models that have that norm (see neurons.py, POST_SCALE).

  export NEURON_POST_SCALE=fixed NEURON_FIXED_SCALE=runs/neuron-post-scale.safetensors
  .venv/bin/python eval/train_neuron_correction.py --autocast --mode recon --init runs/neuron-fits-k64-fixed/recon \\
      --fvu-tokens 1024 --out runs/neuron-kl-k64-fixed/recon

Our runs used --fvu-tokens 1024: the FVU term on a random 1,024 of the ~4,096 tokens of each forward pass (the KL
term always uses all of them). The default is every token, as in the paper. With it, 2,000 steps (33M tokens) took
about 1.7 h on one RTX PRO 6000 with --autocast, at 38 GB.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from jaxtyping import Bool, Float, Int
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

MlpInput = Float[Tensor, "*tokens d_model"]
MlpOutput = Float[Tensor, "*tokens d_model"]
Residual = Float[Tensor, "batch pos d_model"]
Tokens = Int[Tensor, "batch pos"]
Positions = Bool[Tensor, "batch pos"]
Autocast = Callable[[], AbstractContextManager]

# The correction's parameters that each mode trains. Correction.all_tensors gives the fixed values of the others.
TRAINED = {
    "recon": ("W_recon", "b"),
    "recon_skip": ("W_recon", "W_skip", "b"),
    "skip": ("W_skip", "b"),
    "linear": ("W_skip", "b"),
}


# --- The replaced MLP ---------------------------------------------------------------------------------------


class Correction(nn.Module):
    """One layer's linear correction: out = y W_recon + x W_skip + b, with y the neuron output and x the MLP input.

    Holds only the parameters that `mode` trains. The others have fixed values: `skip` keeps y as it is (W_recon is
    the identity), `recon` has no skip term, and `linear` has no neurons.
    """

    def __init__(self, mode: str, start: dict[str, Tensor], device: str | torch.device = "cuda"):
        super().__init__()
        self.mode = mode
        for name in TRAINED[mode]:
            self.register_parameter(name, nn.Parameter(start[name].float().to(device).clone()))

    def forward(self, neuron_output: MlpOutput | None, mlp_input: MlpInput) -> MlpOutput:
        y, x = neuron_output, mlp_input
        match self.mode:
            case "recon":
                return self.b + y @ self.W_recon
            case "recon_skip":
                return self.b + y @ self.W_recon + x @ self.W_skip
            case "skip":
                return self.b + y + x @ self.W_skip
            case "linear":
                return self.b + x @ self.W_skip
        raise ValueError(f"unknown mode {self.mode}")

    def all_tensors(self, d_model: int) -> dict[str, Tensor]:
        """W_recon, W_skip and b, trained or fixed, as fit_neuron_correction.py writes them."""
        tensors = {
            "W_recon": torch.eye(d_model) if self.mode == "skip" else torch.zeros(d_model, d_model),
            "W_skip": torch.zeros(d_model, d_model),
        }
        tensors |= {name: p.detach().float().cpu() for name, p in self.named_parameters()}
        return {name: tensors[name].contiguous() for name in ("W_recon", "W_skip", "b")}


@dataclass
class NeuronWeights:
    """One layer's weights for the top-k neuron output: the model's own MLP, its norms, and k.

    The tensors are references to the model's weights, in its dtype. sparse_neuron_output computes in float32.
    """

    W_gate: Float[Tensor, "d_model d_mlp"]
    W_in: Float[Tensor, "d_model d_mlp"]
    b_in: Float[Tensor, " d_mlp"]
    W_out: Float[Tensor, "d_mlp d_model"]
    act_fn: Callable[[Tensor], Tensor]
    ln_in_w: Float[Tensor, " d_model"] | None
    """The pre-MLP norm's weight. None if it is folded into W_gate and W_in."""
    fixed_scale: float | None
    """The post-MLP norm's 1/rms, as a fixed number per layer (neurons.py, POST_SCALE). None: no post-MLP norm."""
    ln_post_w: Float[Tensor, " d_model"] | None
    """The post-MLP norm's weight. None: no post-MLP norm, or it is folded in."""
    k: int

    @classmethod
    def from_replacement(cls, neurons: Any) -> NeuronWeights:
        """Read the weights from neurons.py's NeuronReplacement, so that both use the same norms and scale."""
        if neurons.post_norm:
            assert neurons.fixed_scale is not None, "set NEURON_POST_SCALE=fixed and NEURON_FIXED_SCALE"
        mlp = neurons.mlp
        return cls(
            W_gate=mlp.W_gate,
            W_in=mlp.W_in,
            b_in=mlp.b_in,
            W_out=mlp.W_out,
            act_fn=neurons.act_fn,
            ln_in_w=neurons.ln_in_w,
            fixed_scale=neurons.fixed_scale if neurons.post_norm else None,
            ln_post_w=neurons.ln_post_w,
            k=min(neurons.cfg.top_k, neurons.d_mlp),
        )


def neuron_weights(model: Any, top_k: int) -> list[NeuronWeights]:
    from neurons import NeuronReplacement

    return [
        NeuronWeights.from_replacement(NeuronReplacement(model, layer, top_k=top_k))
        for layer in range(model.cfg.n_layers)
    ]


def sparse_neuron_output(weights: NeuronWeights, mlp_input: MlpInput) -> MlpOutput:
    """The top-k neuron reconstruction before the correction, with the true gradient.

    Same value as NeuronReplacement's decode(encode(x)) without a correction. NeuronReplacement's own gradient is
    made for attribution (it splits the gate-times-up product between the two), so training cannot use it.
    """
    x = mlp_input.float()
    if weights.ln_in_w is not None:
        x = x * weights.ln_in_w.float()
    activations = weights.act_fn(x @ weights.W_gate.float()) * (x @ weights.W_in.float()) + weights.b_in.float()
    in_top_k = torch.zeros_like(activations, dtype=torch.bool)
    in_top_k.scatter_(-1, activations.detach().abs().topk(weights.k, dim=-1).indices, True)
    y = (activations * in_top_k) @ weights.W_out.float()
    if weights.fixed_scale is not None:
        y = y * weights.fixed_scale
    if weights.ln_post_w is not None:
        y = y * weights.ln_post_w.float()
    return y


def corrected_output(weights: NeuronWeights, correction: Correction, mlp_input: MlpInput) -> MlpOutput:
    """The replaced MLP: top-k neurons, then the correction. The post-MLP norm is included."""
    x = mlp_input.float()
    neuron_output = None if correction.mode == "linear" else sparse_neuron_output(weights, x)
    return correction(neuron_output, x)


def replaced_mlp(weights: NeuronWeights, correction: Correction, x: MlpInput) -> MlpOutput:
    return corrected_output(weights, correction, x).to(x.dtype)


@contextmanager
def replaced_mlps(model: Any, neurons: list[NeuronWeights], corrections: list[Correction], recompute: bool = False):
    """Every MLP (with its post-norm) computes its replacement while the context is open.

    The blocks' methods are replaced on the objects themselves: an instance attribute hides the class method, and
    deleting it on exit brings the class method back. The exit runs even on an error, so the model is never left
    replaced.

    apply_mlp receives ln2's output, which is multiplied by ln2's weight. NeuronWeights applies that weight itself
    (the eval and the FVU term read ln2.hook_normalized, before it), so ln2 is swapped for the same norm without its
    weight. Hooks added inside the context do not reach the swapped norms.

    recompute: checkpoint each block. It needs far less memory and one more forward pass.
    """
    from transformer_lens.components import RMSNormPre

    norms = [block.ln2 for block in model.blocks]
    for block, weights, correction in zip(model.blocks, neurons, corrections):
        block.ln2 = RMSNormPre(block.ln2.cfg)
        block.apply_mlp = partial(replaced_mlp, weights, correction)
        if recompute:
            # Checkpoint the block's original forward (the class's), not block.forward, which is this wrapper.
            original_forward = partial(type(block).forward, block)
            block.forward = partial(checkpoint, original_forward, use_reentrant=False)
    try:
        yield
    finally:
        for block, norm in zip(model.blocks, norms):
            block.ln2 = norm
            del block.apply_mlp
            if recompute:
                del block.forward


# --- KL of the replaced model -------------------------------------------------------------------------------


def next_token_log_probs(model: Any, residual: Residual) -> Float[Tensor, "batch pos vocab"]:
    """Gemma's output head: final norm, unembedding, logit softcap, log-softmax."""
    logits = model.unembed(model.ln_final(residual)).float()
    cap = model.cfg.output_logits_soft_cap
    return F.log_softmax(cap * torch.tanh(logits / cap) if cap > 0 else logits, -1)


def chunk_kl(model: Any, clean: Residual, replaced: Residual, scored: Positions) -> Tensor:
    """Sum over the scored positions of KL(clean || replaced), for one chunk of positions."""
    with torch.no_grad():
        p = next_token_log_probs(model, clean)
    q = next_token_log_probs(model, replaced)
    # F.kl_div(input, target) is KL(target || input): the replaced model goes first.
    return (F.kl_div(q, p, log_target=True, reduction="none").sum(-1) * scored).sum()


def kl_sum(model: Any, clean: Residual, replaced: Residual, scored: Positions, chunk: int = 256) -> Tensor:
    """Sum over scored positions of KL(clean || replaced), from the two final residual streams.

    The full-vocabulary tensors are large (256k entries per position), so the KL runs in chunks of positions,
    each checkpointed: autograd keeps only the chunk's inputs, and recomputes the chunk's output head in the
    backward pass. Peak memory is one chunk's, for one more pass through the head.
    """
    total = replaced.new_zeros((), dtype=torch.float32)
    for start in range(0, replaced.shape[1], chunk):
        positions = slice(start, start + chunk)
        chunk_inputs = (clean[:, positions], replaced[:, positions], scored[:, positions])
        total = total + checkpoint(chunk_kl, model, *chunk_inputs, use_reentrant=False)
    return total


def scored_positions(tokens: Tokens, bos: int) -> Positions:
    """Positions whose next token is not BOS, as in error_stats.py."""
    return F.pad(tokens[:, 1:].ne(bos), (0, 1), value=False)


@torch.no_grad()
def validation_kl(
    model: Any, neurons: list[NeuronWeights], corrections: list[Correction], windows: Tokens, batch: int
) -> float:
    """Mean KL per scored position over the validation windows."""
    total = n = 0.0
    n_layers = model.cfg.n_layers
    for i in range(0, len(windows), batch):
        tokens = windows[i : i + batch].cuda()
        scored = scored_positions(tokens, model.tokenizer.bos_token_id)
        clean = model(tokens, stop_at_layer=n_layers)
        with replaced_mlps(model, neurons, corrections):
            total += float(kl_sum(model, clean, model(tokens, stop_at_layer=n_layers), scored))
        n += float(scored.sum())
    return total / n


# --- One training step --------------------------------------------------------------------------------------


def fvu_sample(tokens: Tokens, bos: int, n_tokens: int) -> Positions:
    """Real (non-BOS) tokens for the per-layer error: all of them (n_tokens = 0), or `n_tokens` at random."""
    real = tokens.ne(bos)
    if not n_tokens:
        return real
    picked = real.flatten().nonzero()[:, 0]
    picked = picked[torch.randperm(len(picked), device=picked.device)[:n_tokens]]
    return torch.zeros_like(real).flatten().index_fill_(0, picked, True).view_as(real)


def layer_fvu(out: MlpOutput, target: MlpOutput) -> Tensor:
    """Fraction of variance unexplained: squared error over the target's variance around its mean, over tokens."""
    return (out.float() - target).pow(2).sum() / (target - target.mean(0)).pow(2).sum()


def backward_reconstruction_loss(
    neurons: list[NeuronWeights],
    corrections: list[Correction],
    mlp_inputs: list[MlpInput],
    mlp_outputs: list[MlpOutput],
    scale: float,
    autocast: Autocast,
) -> float:
    """Backpropagate the mean per-layer FVU on the real model's MLP inputs, times `scale`. Returns the mean FVU.

    The layers do not interact here (each sees the real model's input), so each layer's graph is freed after its
    own backward pass.
    """
    n_layers = len(neurons)
    fvu = 0.0
    for layer_neurons, correction, mlp_input, target in zip(neurons, corrections, mlp_inputs, mlp_outputs):
        with autocast():
            out = corrected_output(layer_neurons, correction, mlp_input)
        mean_share = layer_fvu(out, target.float()) / n_layers
        (mean_share * scale).backward()
        fvu += float(mean_share)
    return fvu


def backward_kl_loss(
    model: Any,
    neurons: list[NeuronWeights],
    corrections: list[Correction],
    tokens: Tokens,
    clean: Residual,
    fvu: float,
    kl_weight: float,
    scale: float,
    autocast: Autocast,
    recompute: bool,
) -> float:
    """Backpropagate the KL term, sized to this batch's FVU (module docstring), times `scale`. Returns the mean KL."""
    scored = scored_positions(tokens, model.tokenizer.bos_token_id)
    with replaced_mlps(model, neurons, corrections, recompute):
        with autocast():
            replaced = model(tokens, stop_at_layer=model.cfg.n_layers)
        kl = kl_sum(model, clean, replaced, scored) / scored.sum()
        # The KL term's weight, sized so the term equals kl_weight * FVU.
        # A constant: fvu and float(kl) are Python numbers, so it is not in the gradient path.
        # If it were, FVU / KL * KL would be FVU, and the KL's gradient would cancel out.
        kl_scale = kl_weight * fvu / max(float(kl), 1e-6)
        (kl_scale * kl * scale).backward()
    return float(kl)


def learning_rate(step: int, peak: float, warmup: int, total_steps: int) -> float:
    """Linear warmup to `peak`, then cosine decay to 0 at `total_steps` (warmup included)."""
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = (step - warmup) / max(1, total_steps - warmup)  # 0 at the end of warmup, 1 at the last step
    return peak * 0.5 * (1 + math.cos(math.pi * progress))


# --- Setup and saving ---------------------------------------------------------------------------------------


def start_corrections(init: Path | None, mode: str, n_layers: int, d_model: int) -> list[Correction]:
    """The least-squares fit in `init`, or W_recon = identity, W_skip = 0, b = 0."""
    from neurons import correction_file, load_tensors

    default = {"W_recon": torch.eye(d_model), "W_skip": torch.zeros(d_model, d_model), "b": torch.zeros(d_model)}
    return [
        Correction(mode, load_tensors(correction_file(init, layer)) if init else default) for layer in range(n_layers)
    ]


def optimizers(params: list[nn.Parameter], lr: float) -> list[torch.optim.Optimizer]:
    """Muon for the matrices and Adam for the biases, as in the paper (the usual split for Muon)."""
    return [
        torch.optim.Muon([p for p in params if p.ndim == 2], lr=lr, weight_decay=0.0),
        torch.optim.Adam([p for p in params if p.ndim == 1], lr=lr),
    ]


def training_windows(tokenizer: Any, ctx: int, batch: int) -> Iterator[Tokens]:
    """Packed windows from the Pile file that fit_neuron_correction.py uses."""
    from train import packed_windows

    return iter(
        packed_windows(
            {
                "dataset": {
                    "path": "monology/pile-uncopyrighted",
                    "split": "train",
                    "text_column": "text",
                    "data_files": {"train": "train/29.jsonl.zst"},
                },
                "context_size": ctx,
                "model_batch_size": batch,
                "num_workers": 1,
            },
            tokenizer,
        )
    )


def validation_windows(tokenizer: Any) -> Tokens:
    """Eight Pile val windows of 1,024 tokens. error_stats.py scores the first 32; these come after them."""
    from recon_ev import val_batches

    return val_batches(tokenizer, 40, 1024)[32:]


def save(out: Path, corrections: list[Correction], d_model: int, metadata: dict[str, str]) -> None:
    from safetensors.torch import save_file

    out.mkdir(parents=True, exist_ok=True)
    for layer, correction in enumerate(corrections):
        save_file(correction.all_tensors(d_model), str(out / f"layer_{layer:02d}.safetensors"), metadata=metadata)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--mode", choices=sorted(TRAINED), required=True)
    ap.add_argument("--init", type=Path, help="Correction dir to start from (default: W_recon = identity, W_skip = 0)")
    ap.add_argument("--model", default="google/gemma-2-2b")
    ap.add_argument("--top-k", type=int, default=64)
    ap.add_argument("--kl-weight", type=float, default=1.0)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--ctx", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=4, help="Windows per forward pass")
    ap.add_argument("--accum", type=int, default=4, help="Forward passes per step")
    ap.add_argument(
        "--fvu-tokens",
        type=int,
        default=0,
        help="Compute the FVU term on this many random tokens per forward pass, not all of them (default 0: all). "
        "Our runs used 1024",
    )
    ap.add_argument(
        "--autocast", action="store_true", help="Neurons in bfloat16 in training (validation stays in float32)"
    )
    ap.add_argument("--recompute", action="store_true", help="Checkpoint each block: less memory, slower")
    ap.add_argument("--val-every", type=int, default=100)
    ap.add_argument("--no-save", action="store_true", help="Only log (learning rate pilots)")
    return ap.parse_args()


# --- Main loop ---------------------------------------------------------------------------------------------


@dataclass
class Training:
    """What every training step uses: the model, its neurons, and the corrections with their optimizers."""

    model: Any
    neurons: list[NeuronWeights]
    corrections: list[Correction]
    optimizers: list[torch.optim.Optimizer]
    autocast: Autocast

    @property
    def params(self) -> list[nn.Parameter]:
        return trained_params(self.corrections)


def trained_params(corrections: list[Correction]) -> list[nn.Parameter]:
    return [p for correction in corrections for p in correction.parameters()]


def frozen_model(name: str) -> Any:
    """Gemma in TransformerLens, in bfloat16, with no gradients for its own weights."""
    from llamascopium import LanguageModelConfig, load_model

    model = load_model(
        LanguageModelConfig(model_name=name, device="cuda", dtype=torch.bfloat16, backend="transformer_lens")
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def start_training(args: argparse.Namespace) -> Training:
    model = frozen_model(args.model)
    n_layers, d_model = model.cfg.n_layers, model.cfg.d_model
    neurons = neuron_weights(model, args.top_k)
    corrections = start_corrections(args.init, args.mode, n_layers, d_model)
    autocast = partial(torch.autocast, "cuda", dtype=torch.bfloat16, enabled=args.autocast)
    return Training(model, neurons, corrections, optimizers(trained_params(corrections), args.lr), autocast)


@torch.no_grad()
def mlp_activations(model: Any, tokens: Tokens) -> tuple[Residual, list[MlpInput], list[MlpOutput]]:
    """One forward pass of the real model: the final residual stream, and every layer's MLP input and output."""
    n_layers = model.cfg.n_layers
    input_hooks = [f"blocks.{layer}.ln2.hook_normalized" for layer in range(n_layers)]
    output_hooks = [f"blocks.{layer}.hook_mlp_out" for layer in range(n_layers)]
    caught: dict[str, Tensor] = {}

    def catch(value: Tensor, hook: Any) -> None:
        caught[hook.name] = value

    clean = model.run_with_hooks(
        tokens, stop_at_layer=n_layers, fwd_hooks=[(h, catch) for h in input_hooks + output_hooks]
    )
    return clean, [caught[h] for h in input_hooks], [caught[h] for h in output_hooks]


def backward_micro_batch(training: Training, tokens: Tokens, args: argparse.Namespace) -> tuple[float, float]:
    """Accumulate one forward pass's share of the step's gradient. Returns its FVU and KL."""
    model, scale = training.model, 1 / args.accum
    clean, mlp_inputs, mlp_outputs = mlp_activations(model, tokens)
    # The FVU term runs on a random sample of tokens with --fvu-tokens N, not on every token: cheaper, and an average
    # over tokens needs only a sample. By default (0) it uses every real token. The KL term always uses all tokens.
    sample = fvu_sample(tokens, model.tokenizer.bos_token_id, args.fvu_tokens)
    mlp_inputs = [x[sample] for x in mlp_inputs]
    mlp_outputs = [y[sample] for y in mlp_outputs]
    fvu = backward_reconstruction_loss(
        training.neurons, training.corrections, mlp_inputs, mlp_outputs, scale, training.autocast
    )
    del mlp_inputs, mlp_outputs
    if not args.kl_weight:
        return fvu, 0.0
    kl = backward_kl_loss(
        model,
        training.neurons,
        training.corrections,
        tokens,
        clean,
        fvu,
        args.kl_weight,
        scale,
        training.autocast,
        args.recompute,
    )
    return fvu, kl


def train_step(training: Training, data: Iterator[Tokens], step: int, args: argparse.Namespace) -> dict[str, float]:
    """Set the learning rate, accumulate --accum forward passes, update the corrections. Returns the log row."""
    lr = learning_rate(step, args.lr, args.warmup, args.steps)
    for opt in training.optimizers:
        for group in opt.param_groups:
            group["lr"] = lr
    fvu_step = kl_step = 0.0
    n_tokens = 0
    for _ in range(args.accum):
        tokens = next(data).cuda()
        n_tokens += int(tokens.ne(training.model.tokenizer.bos_token_id).sum())
        fvu, kl = backward_micro_batch(training, tokens, args)
        fvu_step += fvu / args.accum
        kl_step += kl / args.accum

    grad_norm = float(torch.nn.utils.get_total_norm([p.grad for p in training.params]))
    assert math.isfinite(grad_norm), f"gradient is not finite at step {step}"
    for opt in training.optimizers:
        opt.step()
        opt.zero_grad(set_to_none=True)
    return {"step": step, "new_tokens": n_tokens, "fvu": fvu_step, "kl": kl_step, "grad_norm": grad_norm, "lr": lr}


class TrainLog:
    """train.jsonl in the output folder (every row), and progress lines on stdout."""

    def __init__(self, out: Path):
        out.mkdir(parents=True, exist_ok=True)
        self.file = (out / "train.jsonl").open("w")
        self.t0 = time.time()
        self.tokens = 0

    def validation(self, step: int, val_kl: float) -> None:
        row = {
            "step": step,
            "tokens": self.tokens,
            "val_kl": val_kl,
            "s": round(time.time() - self.t0, 1),
            "gib": round(torch.cuda.max_memory_allocated() / 2**30, 1),
        }
        print(f"[val] {json.dumps(row)}", flush=True)
        self.write(row)

    def train(self, row: dict[str, float]) -> None:
        self.tokens += row.pop("new_tokens")
        row = {"step": row["step"], "tokens": self.tokens} | row
        self.write(row)
        if row["step"] % 10 == 0:
            print(
                f"[train] step {row['step']} fvu {row['fvu']:.4f} kl {row['kl']:.4f} |g| {row['grad_norm']:.3g} "
                f"{time.time() - self.t0:.0f}s",
                flush=True,
            )

    def write(self, row: dict[str, float]) -> None:
        self.file.write(json.dumps(row) + "\n")
        self.file.flush()

    def close(self, steps: int, out: Path) -> None:
        self.file.close()
        print(f"[train] done: {steps} steps, {self.tokens:,} tokens, {time.time() - self.t0:.0f}s -> {out}", flush=True)


def main() -> None:
    args = parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(0)
    training = start_training(args)
    tokenizer, d_model = training.model.tokenizer, training.model.cfg.d_model
    val = validation_windows(tokenizer)
    data = training_windows(tokenizer, args.ctx, args.batch)
    metadata = {k: str(v) for k, v in vars(args).items()} | {"trainer": "train_neuron_correction.py"}
    log = TrainLog(args.out)
    best_val_kl = math.inf

    for step in range(args.steps + 1):
        if step % args.val_every == 0 or step == args.steps:
            val_kl = validation_kl(training.model, training.neurons, training.corrections, val, args.batch)
            log.validation(step, val_kl)
            # Keep the step with the lowest validation KL: at high learning rates the KL can spike. Step 0 counts,
            # so OUT always holds a correction.
            if val_kl < best_val_kl and not args.no_save:
                best_val_kl = val_kl
                save(
                    args.out,
                    training.corrections,
                    d_model,
                    metadata | {"step": str(step), "tokens": str(log.tokens), "val_kl": str(val_kl)},
                )
        if step < args.steps:
            log.train(train_step(training, data, step, args))

    log.close(args.steps, args.out)


if __name__ == "__main__":
    main()
