#!/usr/bin/env python
"""Train the neuron baseline's linear correction on reconstruction plus the KL of the model's output.

fit_neuron_correction.py fits each layer alone, on the real model's activations. This adds the paper's
KL term (arXiv 2610.24521, App. A.1): every MLP is replaced at once, and the loss is

  FVU + kl_weight * (FVU / KL).detach() * KL

  FVU: the mean over layers of each layer's fraction of variance unexplained, on the real model's inputs
       (as in the graph's error nodes and in recon_ev.py).
  KL:  KL(real model || model with every MLP replaced) of the next-token distribution, per token.
  The scale makes the two terms the same size at every step, whatever their units.

--kl-weight 0 trains on FVU alone: the control for "more training" against "the KL term".
Modes are those of fit_neuron_correction.py. `linear` has no neurons: if it does as well as the
others, the neurons are not what lowers the KL.

Like the paper: Muon for the matrices, Adam for the bias, a short warmup. Unlike the paper: starts from
the least-squares fit (--init; the paper starts from the identity), trains on the Pile file that the fit
uses (the paper: FineWeb), in windows of 1,024 tokens (128), and decays the learning rate to 0.
The default learning rate, 3e-3, is from 150-step pilots of `recon` (1e-4 to 1e-2): 1e-2 had a lower KL
but spiked more and had a higher FVU.

Writes OUT/layer_XX.safetensors (the step with the lowest validation KL, on windows that error_stats.py does
not score), which `--replacement neurons:OUT` loads, and OUT/train.jsonl.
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
from contextlib import contextmanager
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

# What each mode trains. The rest keeps its starting value: W_recon = identity (skip) or 0 (linear).
TRAINED = {"recon": ("W_recon", "b"), "recon_skip": ("W_recon", "W_skip", "b"), "skip": ("W_skip", "b"),
           "linear": ("W_skip", "b")}


def sparse_output(m, x: torch.Tensor) -> torch.Tensor:
    """The TopK neuron reconstruction before the correction, with the true gradient.

    Same value as NeuronReplacement's decode(encode(x)) without a correction. Its gradient is made for
    attribution (it splits the product between gate and up), so training cannot use it.
    """
    mlp = m.mlp
    x = x.float()
    if m.ln_in_w is not None:
        x = x * m.ln_in_w.float()
    a = m.act_fn(x @ mlp.W_gate.float()) * (x @ mlp.W_in.float()) + mlp.b_in.float()
    keep = torch.zeros_like(a, dtype=torch.bool)
    keep.scatter_(-1, a.detach().abs().topk(min(m.cfg.top_k, m.d_mlp), dim=-1).indices, True)
    y = (a * keep) @ mlp.W_out.float()
    if m.post_norm:
        y = y * m.fixed_scale
    return y * m.ln_post_w.float() if m.ln_post_w is not None else y


def corrected(m, c: dict[str, torch.Tensor], mode: str, x: torch.Tensor) -> torch.Tensor:
    x = x.float()
    out = c["b"]
    if mode != "linear":
        y = sparse_output(m, x)
        out = out + (y if mode == "skip" else y @ c["W_recon"])
    if mode != "recon":
        out = out + x @ c["W_skip"]
    return out


@contextmanager
def replaced_mlps(model, mods, corrs, mode: str, recompute: bool = False):
    """Every MLP (with its post-norm) computes its replacement. recompute: checkpoint each block, which needs
    far less memory and one more forward pass."""
    for block, m, c in zip(model.blocks, mods, corrs):
        # Instance attributes over the class methods: deleted on exit.
        block.apply_mlp = lambda x, m=m, c=c: corrected(m, c, mode, x).to(x.dtype)
        if recompute:
            block.forward = lambda *a, f=type(block).forward, b=block, **k: checkpoint(f, b, *a, use_reentrant=False, **k)
    try:
        yield
    finally:
        for block in model.blocks:
            del block.apply_mlp
            if recompute:
                del block.forward


def log_probs(model, resid: torch.Tensor) -> torch.Tensor:
    logits = model.unembed(model.ln_final(resid)).float()
    cap = model.cfg.output_logits_soft_cap
    return F.log_softmax(cap * torch.tanh(logits / cap) if cap > 0 else logits, -1)


def kl_sum(model, clean: torch.Tensor, resid: torch.Tensor, keep: torch.Tensor, chunk: int = 256) -> torch.Tensor:
    """Sum over kept positions of KL(clean || replaced), from the two final residuals.

    In chunks of positions, so the full-vocabulary tensors never exist at once. Each chunk's gradient is taken
    here and handed to resid through a surrogate, which has the KL's value and gradient.
    """
    total = resid.new_zeros((), dtype=torch.float32)
    grad = torch.zeros_like(resid)
    for i in range(0, resid.shape[1], chunk):
        sl = slice(i, i + chunk)
        with torch.no_grad():
            p = log_probs(model, clean[:, sl])
        r = resid[:, sl].detach().requires_grad_(resid.requires_grad)
        kl = ((p.exp() * (p - log_probs(model, r))).sum(-1) * keep[:, sl]).sum()
        if resid.requires_grad:
            (grad[:, sl],) = torch.autograd.grad(kl, r)
        total = total + kl.detach()
    if not resid.requires_grad:
        return total
    surrogate = (resid.float() * grad.float()).sum()
    return total + surrogate - surrogate.detach()


def predicted(tokens: torch.Tensor, bos: int) -> torch.Tensor:
    """Positions whose next token is not BOS, as in error_stats.py."""
    return F.pad(tokens[:, 1:].ne(bos), (0, 1), value=False)


@torch.no_grad()
def validation_kl(model, mods, corrs, mode: str, windows: torch.Tensor, batch: int) -> float:
    total = n = 0.0
    L = model.cfg.n_layers
    for i in range(0, len(windows), batch):
        t = windows[i : i + batch].cuda()
        keep = predicted(t, model.tokenizer.bos_token_id)
        clean = model(t, stop_at_layer=L)
        with replaced_mlps(model, mods, corrs, mode):
            total += float(kl_sum(model, clean, model(t, stop_at_layer=L), keep))
        n += float(keep.sum())
    return total / n


def save(out: Path, corrs, mode: str, d: int, meta: dict[str, str]) -> None:
    from safetensors.torch import save_file

    out.mkdir(parents=True, exist_ok=True)
    fixed = {"W_recon": torch.eye(d) if mode == "skip" else torch.zeros(d, d), "W_skip": torch.zeros(d, d)}
    for l, c in enumerate(corrs):
        tensors = {k: (c[k].detach().float().cpu() if k in c else fixed[k]).contiguous() for k in ("W_recon", "W_skip", "b")}
        save_file(tensors, str(out / f"layer_{l:02d}.safetensors"), metadata=meta)


def main() -> None:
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
    args = ap.parse_args()

    from llamascopium import LanguageModelConfig, load_model
    from neurons import NeuronReplacement, correction_file, load_tensors
    from recon_ev import val_batches
    from train import packed_windows

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(0)
    model = load_model(LanguageModelConfig(model_name=args.model, device="cuda", dtype=torch.bfloat16,
                                           backend="transformer_lens"))
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    L, d, bos = model.cfg.n_layers, model.cfg.d_model, model.tokenizer.bos_token_id
    mods = [NeuronReplacement(model, l, top_k=args.top_k) for l in range(L)]
    assert all(m.fixed_scale is not None for m in mods if m.post_norm), "set NEURON_POST_SCALE=fixed and NEURON_FIXED_SCALE"

    start = {"W_recon": torch.eye(d), "W_skip": torch.zeros(d, d), "b": torch.zeros(d)}
    corrs = []
    for l in range(L):
        c = load_tensors(correction_file(args.init, l)) if args.init else start
        corrs.append({k: c[k].float().cuda().clone().requires_grad_(True) for k in TRAINED[args.mode]})
    params = [p for c in corrs for p in c.values()]
    opts = [torch.optim.Muon([p for p in params if p.ndim == 2], lr=args.lr, weight_decay=0.0),
            torch.optim.Adam([p for p in params if p.ndim == 1], lr=args.lr)]

    def lr_at(step: int) -> float:
        if step < args.warmup:
            return args.lr * (step + 1) / args.warmup
        return args.lr * 0.5 * (1 + math.cos(math.pi * (step - args.warmup) / max(1, args.steps - args.warmup)))

    # error_stats.py scores the first 32 windows of the val file. These come after them.
    val = val_batches(model.tokenizer, 40, 1024)[32:]
    hooks = [f"blocks.{l}.{h}" for l in range(L) for h in ("ln2.hook_normalized", "hook_mlp_out")]
    data = iter(packed_windows({
        "dataset": {"path": "monology/pile-uncopyrighted", "split": "train", "text_column": "text",
                    "data_files": {"train": "train/29.jsonl.zst"}},
        "context_size": args.ctx, "model_batch_size": args.batch, "num_workers": 1}, model.tokenizer))

    def cast():
        return torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.autocast)

    meta = {k: str(v) for k, v in vars(args).items()} | {"trainer": "train_neuron_correction.py"}
    args.out.mkdir(parents=True, exist_ok=True)
    log = (args.out / "train.jsonl").open("w")
    seen, t0, best = 0, time.time(), math.inf
    for step in range(args.steps + 1):
        if step % args.val_every == 0 or step == args.steps:
            row = {"step": step, "tokens": seen, "val_kl": validation_kl(model, mods, corrs, args.mode, val, args.batch),
                   "s": round(time.time() - t0, 1), "gib": round(torch.cuda.max_memory_allocated() / 2**30, 1)}
            print(f"[val] {json.dumps(row)}", flush=True)
            log.write(json.dumps(row) + "\n")
            log.flush()
            # Keep the step with the lowest validation KL: at high learning rates the KL can spike.
            if step and row["val_kl"] < best and not args.no_save:
                best = row["val_kl"]
                save(args.out, corrs, args.mode, d, meta | {"step": str(step), "tokens": str(seen), "val_kl": str(best)})
        if step == args.steps:
            break
        for opt in opts:
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
        fvu_step = kl_step = 0.0
        for _ in range(args.accum):
            tokens = next(data).cuda()
            with torch.no_grad():
                store: dict[str, torch.Tensor] = {}
                clean = model.run_with_hooks(tokens, stop_at_layer=L, fwd_hooks=[
                    (h, lambda v, hook: store.__setitem__(hook.name, v)) for h in hooks])
            # 1. Per-layer error on the real model's inputs. Layers do not interact: backward one at a time.
            real = tokens.ne(bos)
            seen += int(real.sum())
            if args.fvu_tokens:
                pick = real.flatten().nonzero()[:, 0]
                pick = pick[torch.randperm(len(pick), device=pick.device)[: args.fvu_tokens]]
                real = torch.zeros_like(real).flatten().index_fill_(0, pick, True).view_as(real)
            fvu = 0.0
            for l, (m, c) in enumerate(zip(mods, corrs)):
                x, t = store.pop(hooks[2 * l])[real], store.pop(hooks[2 * l + 1])[real].float()
                with cast():
                    out = corrected(m, c, args.mode, x)
                e = (out.float() - t).pow(2).sum() / (t - t.mean(0)).pow(2).sum() / L
                (e / args.accum).backward()
                fvu += float(e)
            # 2. KL of the whole replaced model.
            if args.kl_weight:
                keep = predicted(tokens, bos)
                with replaced_mlps(model, mods, corrs, args.mode, args.recompute):
                    with cast():
                        resid = model(tokens, stop_at_layer=L)
                    kl = kl_sum(model, clean, resid, keep) / keep.sum()
                    (args.kl_weight * fvu / max(float(kl), 1e-6) * kl / args.accum).backward()
                kl_step += float(kl) / args.accum
            fvu_step += fvu / args.accum
        norm = float(torch.nn.utils.get_total_norm([p.grad for p in params]))
        assert math.isfinite(norm), f"gradient is not finite at step {step}"
        for opt in opts:
            opt.step()
            opt.zero_grad(set_to_none=True)
        row = {"step": step, "tokens": seen, "fvu": fvu_step, "kl": kl_step, "grad_norm": norm, "lr": lr_at(step)}
        log.write(json.dumps(row) + "\n")
        if step % 10 == 0:
            print(f"[train] step {step} fvu {fvu_step:.4f} kl {kl_step:.4f} |g| {norm:.3g} {time.time() - t0:.0f}s", flush=True)
    log.close()
    print(f"[train] done: {args.steps} steps, {seen:,} tokens, {time.time() - t0:.0f}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
