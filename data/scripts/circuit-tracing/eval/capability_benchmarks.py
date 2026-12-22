"""Capability benchmarks on Gemma 2 2B with every MLP replaced by the neuron baseline.

The benchmark code is from https://github.com/narang99/ranges (commit c97af5d): lm-eval's prompts and scoring,
and a paired standard error per arm. Install it into the venv first:

  uv pip install --python .venv/bin/python "ranges @ git+https://github.com/narang99/ranges@c97af5d"
  .venv/bin/python eval/capability_benchmarks.py --runs runs --group mc --out runs/benchmarks   # MMLU, ARC, HellaSwag, WinoGrande
  .venv/bin/python eval/capability_benchmarks.py --runs runs --group gen --out runs/benchmarks  # GSM8K, HumanEval

The gen group runs code that the model writes (HumanEval). Run it on a machine without secrets.
About 40 min per group on one RTX PRO 6000.

Arms: intact; neurons (top 64, no correction); recon, skip, recon_skip, linear (least squares); recon-kl,
recon_skip-kl, linear-kl (KL-trained). All arms answer the same items. Each arm's KL to the intact model is measured
first on error_stats.py's 32 Pile windows, and must equal the known value (within 5%): this checks the port to Hugging Face.

Differences from `ranges`: Gemma instead of Qwen, and every prompt starts with BOS, which Gemma needs.

The model is Hugging Face's Gemma, not TransformerLens's. TransformerLens centres the logits before Gemma's final
softcap, which changes the probabilities: the KL of the intact models is 0.10 between the two. Both KLs are printed.
"""
import argparse, json, time
from contextlib import contextmanager
from pathlib import Path

import torch
from datasets import load_dataset
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer

from ranges.benchmarks import benchmark_for
from ranges.benchmarks.multiple_choice import TokenizedOption
from ranges.benchmarks.stats import paired_change
from ranges.config import Arc, Gsm8k, HellaSwag, HumanEval, Mmlu, WinoGrande

FIT, KL = "neuron-fits-k64-fixed", "neuron-kl-k64-fixed"
ARMS = {"neurons": None, "recon": f"{FIT}/recon", "skip": f"{FIT}/skip", "recon_skip": f"{FIT}/recon_skip", "linear": f"{FIT}/linear",
        "recon-kl": f"{KL}/recon", "recon_skip-kl": f"{KL}/recon_skip", "linear-kl": f"{KL}/linear"}
KNOWN_KL = {"neurons": 6.821, "recon": 4.326, "skip": 1.705, "recon_skip": 1.575, "linear": 4.529, "recon-kl": 0.541, "recon_skip-kl": 0.354, "linear-kl": 1.191}


class Replaced(torch.nn.Module):
    """Pre-norm, MLP and post-norm of one layer as one map, in float32: neurons.py's forward pass."""

    def __init__(self, layer, corr, scale, linear, k=64):
        super().__init__()
        self.mlp, self.pre, self.post = layer.mlp, layer.pre_feedforward_layernorm, layer.post_feedforward_layernorm
        self.corr, self.scale, self.linear, self.k = corr, scale, linear, k

    def forward(self, h):
        x = h.float()
        x = x / (x.pow(2).mean(-1, keepdim=True) + self.pre.eps).sqrt()
        c, out = self.corr, 0
        if not self.linear:
            z = x * (1 + self.pre.weight.float())
            a = self.mlp.act_fn(z @ self.mlp.gate_proj.weight.float().T) * (z @ self.mlp.up_proj.weight.float().T)
            i = a.abs().topk(self.k, -1).indices
            a = torch.zeros_like(a).scatter_(-1, i, a.gather(-1, i))
            out = (a @ self.mlp.down_proj.weight.float().T) * self.scale * (1 + self.post.weight.float())
            if c:
                out = out @ c["W_recon"]
        if c:
            out = out + x @ c["W_skip"] + c["b"]
        return out.to(h.dtype)


@contextmanager
def arm(model, runs, name):
    if name == "intact":
        yield
        return
    layers, saved = model.model.layers, []
    scale = load_file(str(runs / "neuron-post-scale.safetensors"))["scale"]
    for l, layer in enumerate(layers):
        c = None
        if ARMS[name]:
            c = {k: v.float().to(model.device) for k, v in load_file(str(runs / ARMS[name] / f"layer_{l:02d}.safetensors")).items()}
        saved.append((layer.pre_feedforward_layernorm, layer.mlp, layer.post_feedforward_layernorm))
        new = Replaced(layer, c, float(scale[l]), name.startswith("linear"))
        layer.pre_feedforward_layernorm, layer.mlp, layer.post_feedforward_layernorm = torch.nn.Identity(), new, torch.nn.Identity()
    try:
        yield
    finally:
        for layer, (a, b, c) in zip(layers, saved):
            layer.pre_feedforward_layernorm, layer.mlp, layer.post_feedforward_layernorm = a, b, c


def pile_windows(tok, n=32, ctx=1024):
    buf, out = [], []
    for doc in load_dataset("monology/pile-uncopyrighted", data_files={"val": "val.jsonl.zst"}, split="val", streaming=True):
        buf += [tok.bos_token_id] + tok(doc["text"], add_special_tokens=False)["input_ids"]
        while len(buf) >= ctx - 1 and len(out) < n:
            out.append([tok.bos_token_id] + buf[: ctx - 1]); buf = buf[ctx - 1 :]
        if len(out) >= n:
            return torch.tensor(out)


def two_log_probs(model, t, keep):
    """Next-token log-probs, as Gemma computes them, and as OpenAudit's evals do.

    OpenAudit loads Gemma through TransformerLens, which subtracts the mean over the vocabulary from the logits.
    That is harmless before a softmax, but Gemma caps its logits with a tanh first, so the probabilities change.
    """
    h = model.model(input_ids=t, use_cache=False).last_hidden_state[0, :-1][keep]
    logits, cap = h.float() @ model.lm_head.weight.float().T, model.config.final_logit_softcapping
    return [(cap * torch.tanh(x / cap)).log_softmax(-1) for x in (logits, logits - logits.mean(-1, keepdim=True))]


@torch.no_grad()
def substitution_kl(model, runs, name, windows, bos):
    """(KL, top-1) to the intact model: Gemma's own output, then OpenAudit's."""
    tot, n = torch.zeros(4), 0
    for t in windows.split(1):
        t = t.to(model.device)
        keep = t[0, 1:].ne(bos)
        ps = two_log_probs(model, t, keep)
        with arm_cache(model, runs, name):
            qs = two_log_probs(model, t, keep)
        tot += torch.tensor([f for p, q in zip(ps, qs) for f in (float((p.exp() * (p - q)).sum()), float((p.argmax(-1) == q.argmax(-1)).sum()))])
        n += int(keep.sum())
    return (tot / n).tolist()


@contextmanager
def arm_cache(model, runs, name):
    """Swap a prepared set of modules in and out without reading the files again."""
    key = (id(model), name)
    if key not in CACHE:
        with arm(model, runs, name):
            CACHE.clear()
            CACHE[key] = [(l.pre_feedforward_layernorm, l.mlp, l.post_feedforward_layernorm) for l in model.model.layers]
    old = [(l.pre_feedforward_layernorm, l.mlp, l.post_feedforward_layernorm) for l in model.model.layers]
    def put(mods):
        for l, (a, b, c) in zip(model.model.layers, mods):
            l.pre_feedforward_layernorm, l.mlp, l.post_feedforward_layernorm = a, b, c
    put(CACHE[key])
    try:
        yield
    finally:
        put(old)


CACHE = {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, required=True); ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--group", choices=["mc", "gen"], required=True); ap.add_argument("--limit", type=int)
    ap.add_argument("--model", default="google/gemma-2-2b", help="Name, or a local folder")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    tok = AutoTokenizer.from_pretrained(a.model)
    # Gemma 2 needs eager attention: the others skip its attention softcap.
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="eager").cuda().eval()
    n = lambda x: min(x, a.limit) if a.limit else x
    if a.group == "mc":
        specs = [Mmlu(n_items=n(4000), batch_size=16), Arc(subset="easy", n_items=n(2376), batch_size=64), Arc(subset="challenge", n_items=n(1172), batch_size=64),
                 HellaSwag(n_items=n(2000), batch_size=32), WinoGrande(n_items=n(1267), batch_size=64)]
    else:
        rows = load_dataset("openai/openai_humaneval", split="test")
        (a.out / "humaneval.jsonl").write_text("".join(json.dumps(dict(r)) + "\n" for r in rows))
        specs = [Gsm8k(n_items=n(500), batch_size=64), HumanEval(problems=a.out / "humaneval.jsonl", n_items=n(164), batch_size=64)]
    benches = []
    for s in specs:
        b = benchmark_for(s); b.prepare(tok)
        if hasattr(b, "rows"):
            b.rows = [TokenizedOption([tok.bos_token_id] + r.context, r.continuation) for r in b.rows]
        else:
            b.prompts = [[tok.bos_token_id] + p for p in b.prompts]
        benches.append(b)

    out = {"kl_check": {}, "benchmarks": {}}
    items = {b.name: {} for b in benches}
    windows = pile_windows(tok)
    for name in ["intact", *ARMS]:
        if name != "intact":
            true_kl, true_top1, kl, top1 = substitution_kl(model, a.runs, name, windows, tok.bos_token_id)
            known = KNOWN_KL.get(name)
            out["kl_check"][name] = {"kl_openaudit": kl, "top1_openaudit": top1, "known_kl": known, "kl": true_kl, "top1": true_top1}
            print(f"[check] {name} KL {kl:.3f} (known {known}), top-1 {top1:.3f}; with Gemma's own output: KL {true_kl:.3f}, top-1 {true_top1:.3f}", flush=True)
            assert known is None or abs(kl - known) < 0.05 * known + 0.01, f"{name}: the port does not reproduce the known KL"
        for b in benches:
            t = time.time()
            if name == "intact":
                s = b.evaluate(model, tok)
            else:
                with arm_cache(model, a.runs, name):
                    s = b.evaluate(model, tok)
            items[b.name][name] = s.model_dump()
            base = items[b.name]["intact"]["metrics"]
            res = {m: paired_change(base[m], v).model_dump() for m, v in s.metrics.items()}
            out["benchmarks"].setdefault(b.name, {})[name] = res
            print(f"[bench] {b.name} {name}: " + ", ".join(f"{m} {r['ablated']:.1f}% ({r['change']:+.1f} ± {1.96 * r['sem']:.1f})" for m, r in res.items()) + f" {time.time() - t:.0f}s", flush=True)
            (a.out / f"{b.name}_items.json").write_text(json.dumps(items[b.name]))
            (a.out / f"benchmarks_{a.group}.json").write_text(json.dumps(out, indent=2))
    print("[bench] done", flush=True)


if __name__ == "__main__":
    main()
