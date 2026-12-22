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
      --out runs/neuron-kl-k64-fixed/recon

2,000 steps (33M tokens) take about 1.7 h on one RTX PRO 6000 with --autocast, at 38 GB.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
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
        out = self.b
        if self.mode != "linear":
            out = out + (neuron_output if self.mode == "skip" else neuron_output @ self.W_recon)
        if self.mode != "recon":
            out = out + mlp_input @ self.W_skip
        return out

    def all_tensors(self, d_model: int) -> dict[str, Tensor]:
        """W_recon, W_skip and b, trained or fixed, as fit_neuron_correction.py writes them."""
        tensors = {
            "W_recon": torch.eye(d_model) if self.mode == "skip" else torch.zeros(d_model, d_model),
            "W_skip": torch.zeros(d_model, d_model),
        }
        tensors |= {name: p.detach().float().cpu() for name, p in self.named_parameters()}
        return {name: tensors[name].contiguous() for name in ("W_recon", "W_skip", "b")}


def sparse_neuron_output(neurons: Any, mlp_input: MlpInput) -> MlpOutput:
    """The top-k neuron reconstruction before the correction, with the true gradient.

    Same value as NeuronReplacement's decode(encode(x)) without a correction. NeuronReplacement's own gradient is
    made for attribution (it splits the gate-times-up product between the two), so training cannot use it.
    """
    mlp = neurons.mlp
    x = mlp_input.float()
    if neurons.ln_in_w is not None:
        x = x * neurons.ln_in_w.float()
    activations = neurons.act_fn(x @ mlp.W_gate.float()) * (x @ mlp.W_in.float()) + mlp.b_in.float()
    k = min(neurons.cfg.top_k, neurons.d_mlp)
    in_top_k = torch.zeros_like(activations, dtype=torch.bool)
    in_top_k.scatter_(-1, activations.detach().abs().topk(k, dim=-1).indices, True)
    y = (activations * in_top_k) @ mlp.W_out.float()
    if neurons.post_norm:
        y = y * neurons.fixed_scale
    return y * neurons.ln_post_w.float() if neurons.ln_post_w is not None else y


def corrected_output(neurons: Any, correction: Correction, mlp_input: MlpInput) -> MlpOutput:
    """The replaced MLP: top-k neurons, then the correction. The post-MLP norm is included."""
    x = mlp_input.float()
    neuron_output = None if correction.mode == "linear" else sparse_neuron_output(neurons, x)
    return correction(neuron_output, x)


@contextmanager
def replaced_mlps(model: Any, neurons: list[Any], corrections: list[Correction], recompute: bool = False):
    """Every MLP (with its post-norm) computes its replacement while the context is open.

    recompute: checkpoint each block. It needs far less memory and one more forward pass.
    """
    for block, layer_neurons, correction in zip(model.blocks, neurons, corrections):
        # Instance attributes shadow the class methods. Deleting them on exit restores the model.
        block.apply_mlp = lambda x, n=layer_neurons, c=correction: corrected_output(n, c, x).to(x.dtype)
        if recompute:
            block.forward = lambda *a, f=type(block).forward, b=block, **k: checkpoint(f, b, *a, use_reentrant=False, **k)
    try:
        yield
    finally:
        for block in model.blocks:
            del block.apply_mlp
            if recompute:
                del block.forward


# --- KL of the replaced model -------------------------------------------------------------------------------


def next_token_log_probs(model: Any, residual: Residual) -> Float[Tensor, "batch pos vocab"]:
    """Gemma's output head: final norm, unembedding, logit softcap, log-softmax."""
    logits = model.unembed(model.ln_final(residual)).float()
    cap = model.cfg.output_logits_soft_cap
    return F.log_softmax(cap * torch.tanh(logits / cap) if cap > 0 else logits, -1)


def kl_sum(model: Any, clean: Residual, replaced: Residual, scored: Positions, chunk: int = 256) -> Tensor:
    """Sum over scored positions of KL(clean || replaced), from the two final residual streams.

    The full-vocabulary tensors are large (256k entries per position), so the KL runs in chunks of positions.
    Each chunk's gradient is taken here and handed to `replaced` through a surrogate term: it is zero in value
    and has the KL's gradient, so one backward pass later reaches every layer.
    """
    total = replaced.new_zeros((), dtype=torch.float32)
    grad = torch.zeros_like(replaced)
    for start in range(0, replaced.shape[1], chunk):
        positions = slice(start, start + chunk)
        with torch.no_grad():
            p = next_token_log_probs(model, clean[:, positions])
        replaced_chunk = replaced[:, positions].detach().requires_grad_(replaced.requires_grad)
        q = next_token_log_probs(model, replaced_chunk)
        kl = ((p.exp() * (p - q)).sum(-1) * scored[:, positions]).sum()
        if replaced.requires_grad:
            (grad[:, positions],) = torch.autograd.grad(kl, replaced_chunk)
        total = total + kl.detach()
    if not replaced.requires_grad:
        return total
    surrogate = (replaced.float() * grad.float()).sum()
    return total + surrogate - surrogate.detach()


def scored_positions(tokens: Tokens, bos: int) -> Positions:
    """Positions whose next token is not BOS, as in error_stats.py."""
    return F.pad(tokens[:, 1:].ne(bos), (0, 1), value=False)


@torch.no_grad()
def validation_kl(model: Any, neurons: list[Any], corrections: list[Correction], windows: Tokens, batch: int) -> float:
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
    neurons: list[Any],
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
    neurons: list[Any],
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
        (kl_weight * fvu / max(float(kl), 1e-6) * kl * scale).backward()
    return float(kl)


def learning_rate(step: int, peak: float, warmup: int, steps: int) -> float:
    """Linear warmup to `peak`, then cosine decay to 0 at `steps`."""
    if step < warmup:
        return peak * (step + 1) / warmup
    return peak * 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup)))


# --- Setup and saving ---------------------------------------------------------------------------------------


def start_corrections(init: Path | None, mode: str, n_layers: int, d_model: int) -> list[Correction]:
    """The least-squares fit in `init`, or W_recon = identity, W_skip = 0, b = 0."""
    from neurons import correction_file, load_tensors

    default = {"W_recon": torch.eye(d_model), "W_skip": torch.zeros(d_model, d_model), "b": torch.zeros(d_model)}
    return [Correction(mode, load_tensors(correction_file(init, layer)) if init else default) for layer in range(n_layers)]


def optimizers(params: list[nn.Parameter], lr: float) -> list[torch.optim.Optimizer]:
    """Muon for the matrices and Adam for the biases, as in the paper (the usual split for Muon)."""
    return [
        torch.optim.Muon([p for p in params if p.ndim == 2], lr=lr, weight_decay=0.0),
        torch.optim.Adam([p for p in params if p.ndim == 1], lr=lr),
    ]


def training_windows(tokenizer: Any, ctx: int, batch: int) -> Iterator[Tokens]:
    """Packed windows from the Pile file that fit_neuron_correction.py uses."""
    from train import packed_windows

    return iter(packed_windows({
        "dataset": {"path": "monology/pile-uncopyrighted", "split": "train", "text_column": "text",
                    "data_files": {"train": "train/29.jsonl.zst"}},
        "context_size": ctx, "model_batch_size": batch, "num_workers": 1}, tokenizer))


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
    ap.add_argument("--fvu-tokens", type=int, default=1024, help="Tokens per forward pass for the per-layer error (0: all)")
    ap.add_argument("--autocast", action="store_true", help="Neurons in bfloat16 in training (validation stays in float32)")
    ap.add_argument("--recompute", action="store_true", help="Checkpoint each block: less memory, slower")
    ap.add_argument("--val-every", type=int, default=100)
    ap.add_argument("--no-save", action="store_true", help="Only log (learning rate pilots)")
    return ap.parse_args()


# --- Main loop ----------------------------------------------------------------------------------------------


def main() -> None:
    args = parse_args()

    from llamascopium import LanguageModelConfig, load_model
    from neurons import NeuronReplacement

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(0)
    model = load_model(LanguageModelConfig(model_name=args.model, device="cuda", dtype=torch.bfloat16,
                                           backend="transformer_lens"))
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    n_layers, d_model, bos = model.cfg.n_layers, model.cfg.d_model, model.tokenizer.bos_token_id
    neurons = [NeuronReplacement(model, layer, top_k=args.top_k) for layer in range(n_layers)]
    assert all(n.fixed_scale is not None for n in neurons if n.post_norm), "set NEURON_POST_SCALE=fixed and NEURON_FIXED_SCALE"

    corrections = start_corrections(args.init, args.mode, n_layers, d_model)
    params = [p for correction in corrections for p in correction.parameters()]
    opts = optimizers(params, args.lr)
    val = validation_windows(model.tokenizer)
    data = training_windows(model.tokenizer, args.ctx, args.batch)
    input_hooks = [f"blocks.{layer}.ln2.hook_normalized" for layer in range(n_layers)]
    output_hooks = [f"blocks.{layer}.hook_mlp_out" for layer in range(n_layers)]

    def autocast() -> AbstractContextManager:
        return torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.autocast)

    metadata = {k: str(v) for k, v in vars(args).items()} | {"trainer": "train_neuron_correction.py"}
    args.out.mkdir(parents=True, exist_ok=True)
    log = (args.out / "train.jsonl").open("w")
    tokens_seen, t0, best_val_kl = 0, time.time(), math.inf

    for step in range(args.steps + 1):
        if step % args.val_every == 0 or step == args.steps:
            row = {"step": step, "tokens": tokens_seen, "val_kl": validation_kl(model, neurons, corrections, val, args.batch),
                   "s": round(time.time() - t0, 1), "gib": round(torch.cuda.max_memory_allocated() / 2**30, 1)}
            print(f"[val] {json.dumps(row)}", flush=True)
            log.write(json.dumps(row) + "\n")
            log.flush()
            # Keep the step with the lowest validation KL: at high learning rates the KL can spike. Step 0 counts,
            # so OUT always holds a correction.
            if row["val_kl"] < best_val_kl and not args.no_save:
                best_val_kl = row["val_kl"]
                save(args.out, corrections, d_model,
                     metadata | {"step": str(step), "tokens": str(tokens_seen), "val_kl": str(best_val_kl)})
        if step == args.steps:
            break

        lr = learning_rate(step, args.lr, args.warmup, args.steps)
        for opt in opts:
            for group in opt.param_groups:
                group["lr"] = lr
        fvu_step = kl_step = 0.0
        for _ in range(args.accum):
            tokens = next(data).cuda()
            activations: dict[str, Tensor] = {}
            with torch.no_grad():
                clean = model.run_with_hooks(tokens, stop_at_layer=n_layers, fwd_hooks=[
                    (h, lambda v, hook: activations.__setitem__(hook.name, v)) for h in input_hooks + output_hooks])
            tokens_seen += int(tokens.ne(bos).sum())
            sample = fvu_sample(tokens, bos, args.fvu_tokens)
            mlp_inputs = [activations.pop(h)[sample] for h in input_hooks]
            mlp_outputs = [activations.pop(h)[sample] for h in output_hooks]
            fvu = backward_reconstruction_loss(neurons, corrections, mlp_inputs, mlp_outputs, 1 / args.accum, autocast)
            del mlp_inputs, mlp_outputs
            if args.kl_weight:
                kl = backward_kl_loss(model, neurons, corrections, tokens, clean, fvu, args.kl_weight,
                                      1 / args.accum, autocast, args.recompute)
                kl_step += kl / args.accum
            fvu_step += fvu / args.accum

        grad_norm = float(torch.nn.utils.get_total_norm([p.grad for p in params]))
        assert math.isfinite(grad_norm), f"gradient is not finite at step {step}"
        for opt in opts:
            opt.step()
            opt.zero_grad(set_to_none=True)
        row = {"step": step, "tokens": tokens_seen, "fvu": fvu_step, "kl": kl_step, "grad_norm": grad_norm, "lr": lr}
        log.write(json.dumps(row) + "\n")
        if step % 10 == 0:
            print(f"[train] step {step} fvu {fvu_step:.4f} kl {kl_step:.4f} |g| {grad_norm:.3g} {time.time() - t0:.0f}s", flush=True)

    log.close()
    print(f"[train] done: {args.steps} steps, {tokens_seen:,} tokens, {time.time() - t0:.0f}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
