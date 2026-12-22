"""Sparsified MLP neurons as a replacement module: the neuron baseline, which needs no training.

Follows Shabalin & Piotrowski, "Comparing Sparsified MLPs and Transcoders" (arXiv 2610.24521): each
gated neuron i of a GeGLU MLP, a_i = gelu(x . W_gate[:, i]) * (x . W_in[:, i]), becomes two features,
one per sign of a_i (decoders +W_out[i] and -W_out[i]). At each token only the k neurons with the
largest |a_i| are kept (TopK per layer). The error node is the true MLP output minus the
reconstruction, as for transcoders.

The module reads and writes the same hooks as our transcoders: blocks.L.ln2.hook_normalized ->
blocks.L.hook_mlp_out. It is a llamascopium SparseAutoEncoder, so llamascopium's attribution splices
it in like a transcoder. Gemma 2 normalizes the MLP output (ln2_post) before hook_mlp_out. That
norm's scale is frozen in attribution (llamascopium detaches every LayerNorm scale), so each
feature's activation carries the per-token scale and its decoder carries the norm's weight.

Attribution needs each feature's activation to be linear in the module's input, with the
nonlinearity frozen, so that a feature's incoming edges add up to its activation. A GeGLU neuron is
a product, so `grad_mode` says how its activation splits between the two factors:
  "half": half through the up projection (gelu(g) frozen) and half through the gate (gelu(g)/g and
          the up projection frozen), the product rule of relevance propagation (RelP).
  "up":   all through the up projection, with gelu(g) frozen.
  "gate": all through the gate, with gelu(g)/g and the up projection frozen.
Both give the same forward values; only the edges into neuron features differ.

Optional linear correction (the paper's "recon+skip", App. A.1): out = y W_recon + x W_skip + b, with
y the neuron reconstruction and x the MLP's input, fit per layer (fit_neuron_correction.py). The skip
term is linear in x, so attribution passes through it exactly; b is a constant. We fit it by least
squares on the reconstruction only; train_neuron_correction.py adds the paper's KL term on the model's output.

`blend` (a test of the scores, not a replacement): decode() adds blend * (true MLP output -
reconstruction) as a constant, so the error node shrinks to (1 - blend) of its size while the
features stay the same. The constant has no node, so the removed error's influence leaves the graph.
"""

from __future__ import annotations

from typing import Any, Literal

import os
from pathlib import Path

import torch

from llamascopium.models.sae import SAEConfig, SparseAutoEncoder


# Where Gemma's post-MLP norm takes its per-token scale from (see encode). "true" (the default, for
# graph scores): the true MLP output. "recon": the sparse reconstruction, as the model's own norm does
# when the reconstruction replaces the MLP; error_stats.py uses it for substitution KL/top-1. In graphs
# it normalizes the sparse output to full length, so the features overshoot, the error points against
# them, and the absolute-valued influence counts the cancelled excess as explained. "fixed": one constant
# per layer, the real norm's scale averaged over text (NEURON_FIXED_SCALE, from post_scale.py), so graphs
# and substitution use the same replacement and neither depends on the true MLP output.
POST_SCALE = os.environ.get("NEURON_POST_SCALE", "true")
assert POST_SCALE in ("recon", "true", "fixed"), POST_SCALE
FIXED_SCALE = os.environ.get("NEURON_FIXED_SCALE")


def load_tensors(path: str | Path) -> dict[str, torch.Tensor]:
    """A .safetensors file, or a .pt dict from older runs (its non-tensor entries are dropped)."""
    path = Path(path)
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        return load_file(str(path))
    return {k: v for k, v in torch.load(path).items() if isinstance(v, torch.Tensor)}


def correction_file(correction_dir: str | Path, layer: int) -> Path:
    """layer_XX.safetensors, or layer_XX.pt in folders fitted before the switch to safetensors."""
    st = Path(correction_dir) / f"layer_{layer:02d}.safetensors"
    return st if st.exists() else st.with_suffix(".pt")
# See variants.SKIP_AS_ERROR: the correction's skip term goes to the error node.
SKIP_AS_ERROR = os.environ.get("SKIP_AS_ERROR", "0") == "1"


class NeuronReplacement(SparseAutoEncoder):
    """TopK sign-split neurons of one Gemma 2 MLP, in llamascopium's SparseAutoEncoder interface."""

    def __init__(
        self,
        model: Any,
        layer: int,
        top_k: int = 64,
        grad_mode: Literal["half", "up", "gate"] = "half",
        correction: dict[str, torch.Tensor] | None = None,
        blend: float = 0.0,
    ):
        block = model.blocks[layer]
        mlp = block.mlp
        d_model, d_mlp = mlp.W_in.shape
        cfg = SAEConfig(
            hook_point_in=f"blocks.{layer}.ln2.hook_normalized",
            hook_point_out=f"blocks.{layer}.hook_mlp_out",
            d_model=d_model,
            expansion_factor=2 * d_mlp / d_model,
            act_fn="topk",
            top_k=top_k,
            norm_activation="inference",
            use_decoder_bias=False,
            device="meta",  # the dense W_E/W_D are never used; the MLP's own weights are
            dtype=torch.float32,
        )
        super().__init__(cfg)
        self.layer = layer
        self.d_mlp = d_mlp
        self.grad_mode = grad_mode
        post = getattr(block, "ln2_post", None)
        self.post_norm = post is not None and model.cfg.use_normalization_before_and_after
        self.ln_post_eps = getattr(post, "eps", 1e-6) if self.post_norm else None
        # References to the model's own modules and weights, set without registering them as
        # submodules or parameters: llamascopium mounts this module inside the model, and the MLP's
        # hook points must not appear twice.
        refs = {
            "mlp": mlp,
            "act_fn": mlp.act_fn,
            # ln2 multiplies hook_normalized by its weight before the MLP (unless it was folded in).
            "ln_in_w": getattr(block.ln2, "w", None),
            "ln_post_w": getattr(post, "w", None) if self.post_norm else None,
        }
        for name, value in refs.items():
            object.__setattr__(self, name, value)
        self.correction = None
        if correction is not None:
            dev = mlp.W_out.device
            self.correction = {k: correction[k].to(dev, torch.float32) for k in ("W_recon", "W_skip", "b")}
            if not self.correction["W_skip"].any():  # recon-only fit: no input->output path
                del self.correction["W_skip"]
        self.fixed_scale = None
        if POST_SCALE == "fixed" and self.post_norm:
            assert FIXED_SCALE, "NEURON_POST_SCALE=fixed needs NEURON_FIXED_SCALE"
            self.fixed_scale = float(load_tensors(FIXED_SCALE)["scale"][layer])
        self._x: torch.Tensor | None = None
        self.blend = blend
        self._true: torch.Tensor | None = None

    # llamascopium calls encode(x, hook_attn_scores=True) at hook_point_in and decode(acts) at
    # hook_point_out (circuits/hooks.py:apply_saes).
    def encode(self, x: torch.Tensor, **kwargs: Any) -> torch.Tensor:  # type: ignore[override]
        mlp = self.mlp
        x = x.to(torch.float32)
        self._x = x  # for the correction's skip term in decode()
        if self.ln_in_w is not None:
            x = x * self.ln_in_w.float()
        g = x @ mlp.W_gate.float()
        u = x @ mlp.W_in.float()
        s = self.act_fn(g)
        a = s * u + mlp.b_in.float()

        if self.grad_mode == "up":
            a_lin = s.detach() * u
        elif self.grad_mode == "gate":
            ratio = torch.where(g.abs() > 1e-4, s / g, torch.full_like(g, 0.5)).detach()
            a_lin = ratio * u.detach() * g
        else:
            ratio = torch.where(g.abs() > 1e-4, s / g, torch.full_like(g, 0.5)).detach()
            a_lin = 0.5 * (s.detach() * u + ratio * u.detach() * g)
        # Same value as a; only the gradient differs. The bias (zero in Gemma) has no inputs.
        a_lin = a_lin + mlp.b_in.float()

        k = min(self.cfg.top_k, self.d_mlp)
        keep = torch.zeros_like(a, dtype=torch.bool)
        keep.scatter_(-1, a.detach().abs().topk(k, dim=-1).indices, True)

        scale = torch.ones_like(a[..., :1])
        with torch.no_grad():
            h = a @ mlp.W_out.float() + mlp.b_out.float()
            if self.fixed_scale is not None:
                scale = torch.full_like(scale, self.fixed_scale)
            elif self.post_norm:
                # The norm's frozen per-token scale: from the true MLP output ("true", the default)
                # or from the sparse reconstruction itself ("recon"); see POST_SCALE.
                hs = (a * keep) @ mlp.W_out.float() + mlp.b_out.float() if POST_SCALE == "recon" else h
                scale = 1.0 / (hs.pow(2).mean(-1, keepdim=True) + self.ln_post_eps).sqrt()
            if self.blend:
                true = h / (h.pow(2).mean(-1, keepdim=True) + self.ln_post_eps).sqrt() if self.post_norm else h
                self._true = true * self.ln_post_w.float() if self.ln_post_w is not None else true
        val = a_lin * scale * keep
        pos = a.detach() > 0
        acts = torch.cat([val * pos, -val * ~pos], dim=-1)
        return self.hook_feature_acts(acts)

    def decode(self, feature_acts: torch.Tensor, **kwargs: Any) -> torch.Tensor:  # type: ignore[override]
        mlp = self.mlp
        signed = feature_acts[..., : self.d_mlp] - feature_acts[..., self.d_mlp :]
        out = signed.to(torch.float32) @ mlp.W_out.float()
        if self.ln_post_w is not None:
            out = out * self.ln_post_w.float()
        if self.correction is not None:
            c = self.correction
            assert self._x is not None, "decode() with a correction needs encode() first"
            out = out @ c["W_recon"] + c["b"]
            if "W_skip" in c and not SKIP_AS_ERROR:
                out = out + self._x @ c["W_skip"]
        if self.blend:
            assert self._true is not None, "decode() with blend needs encode() first"
            out = out + self.blend * (self._true - out).detach()
        return self.hook_reconstructed(out.to(mlp.W_out.dtype))

    def forward(self, x: torch.Tensor, **kwargs: Any) -> torch.Tensor:  # type: ignore[override]
        return self.decode(self.encode(x))

    def decoder_vectors(self) -> torch.Tensor:
        """(2 * d_mlp, d_model) decoder of each feature: +W_out rows, then -W_out rows."""
        w = self.mlp.W_out.float()
        if self.ln_post_w is not None:
            w = w * self.ln_post_w.float()
        if self.correction is not None:
            w = w @ self.correction["W_recon"]
        return torch.cat([w, -w])


def neuron_modules(
    model: Any,
    top_k: int = 64,
    grad_mode: Literal["half", "up", "gate"] = "half",
    correction_dir: str | None = None,
    blend: float = 0.0,
) -> list[NeuronReplacement]:
    """One module per layer. correction_dir: a folder of layer_XX.safetensors corrections from fit_neuron_correction.py."""
    mods = []
    for layer in range(model.cfg.n_layers):
        corr = load_tensors(correction_file(correction_dir, layer)) if correction_dir else None
        mods.append(NeuronReplacement(model, layer, top_k=top_k, grad_mode=grad_mode, correction=corr, blend=blend))
    return mods


class MLPNode(NeuronReplacement):
    """The whole MLP output of one layer as a single node per position, with no error: the real
    model's own depth profile, as a baseline for the replacements' (eval/depth_profile.py).

    The node's activation is the length of the MLP output, linear in the MLP input with the same
    frozen nonlinearities as the neurons (grad_mode) and the post-norm scale frozen; its decoder is
    the output's own direction at that position (frozen), so decode() returns the true MLP output.
    """

    def __init__(self, model: Any, layer: int, grad_mode: Literal["half", "up", "gate"] = "half"):
        super().__init__(model, layer, top_k=1, grad_mode=grad_mode)
        self._dir: torch.Tensor | None = None

    def encode(self, x: torch.Tensor, **kwargs: Any) -> torch.Tensor:  # type: ignore[override]
        mlp = self.mlp
        x = x.to(torch.float32)
        if self.ln_in_w is not None:
            x = x * self.ln_in_w.float()
        g = x @ mlp.W_gate.float()
        u = x @ mlp.W_in.float()
        s = self.act_fn(g)
        a = s * u + mlp.b_in.float()
        if self.grad_mode == "up":
            a_lin = s.detach() * u
        else:
            ratio = torch.where(g.abs() > 1e-4, s / g, torch.full_like(g, 0.5)).detach()
            a_lin = ratio * u.detach() * g if self.grad_mode == "gate" else 0.5 * (s.detach() * u + ratio * u.detach() * g)
        a_lin = a_lin + mlp.b_in.float()
        with torch.no_grad():
            h = a @ mlp.W_out.float() + mlp.b_out.float()
            scale = 1.0 / (h.pow(2).mean(-1, keepdim=True) + self.ln_post_eps).sqrt() if self.post_norm else torch.ones_like(h[..., :1])
        out = (a_lin @ mlp.W_out.float() + mlp.b_out.float()) * scale
        if self.ln_post_w is not None:
            out = out * self.ln_post_w.float()
        self._dir = out.detach() / out.detach().norm(dim=-1, keepdim=True).clamp(min=1e-12)
        node = (out * self._dir).sum(-1, keepdim=True)
        # Two equal halves in features 1 and 2, feature 0 unused: llamascopium takes a slot whose
        # active indices form a full grid from 0 (e.g. feature 0 at every position) for a dense,
        # identity-indexed one. Per-layer totals are unchanged.
        acts = torch.zeros(*node.shape[:-1], 2 * self.d_mlp, device=node.device, dtype=node.dtype)
        acts = torch.cat([acts[..., :1], node / 2, node / 2, acts[..., 3:]], dim=-1)
        return self.hook_feature_acts(acts)

    def decode(self, feature_acts: torch.Tensor, **kwargs: Any) -> torch.Tensor:  # type: ignore[override]
        assert self._dir is not None, "decode() needs encode() first"
        out = feature_acts[..., 1:3].to(torch.float32).sum(-1, keepdim=True) * self._dir
        return self.hook_reconstructed(out.to(self.mlp.W_out.dtype))

