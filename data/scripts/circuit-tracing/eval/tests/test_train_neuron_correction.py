"""Checks of the KL trainer on Gemma 2 2B. Needs a CUDA GPU and the model (skipped otherwise).

  .venv/bin/python -m pytest eval/tests/test_train_neuron_correction.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if not torch.cuda.is_available():
    pytest.skip("needs a CUDA GPU", allow_module_level=True)

PROMPT = "The capital of the state containing Dallas is Austin, and the capital of France is"


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    from safetensors.torch import save_file

    import neurons
    from llamascopium import LanguageModelConfig, load_model

    model = load_model(LanguageModelConfig(model_name="google/gemma-2-2b", device="cuda", dtype=torch.float32,
                                           backend="transformer_lens"))
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    path = tmp_path_factory.mktemp("scale") / "scale.safetensors"
    save_file({"scale": torch.linspace(0.3, 0.9, model.cfg.n_layers)}, str(path))
    neurons.POST_SCALE, neurons.FIXED_SCALE = "fixed", str(path)
    g = torch.Generator().manual_seed(0)
    d = model.cfg.d_model
    corrs = [{"W_recon": torch.eye(d) + 0.01 * torch.randn(d, d, generator=g),
              "W_skip": 0.01 * torch.randn(d, d, generator=g), "b": 0.1 * torch.randn(d, generator=g)}
             for _ in range(model.cfg.n_layers)]
    mods = [neurons.NeuronReplacement(model, l, correction=c) for l, c in enumerate(corrs)]
    return model, mods, [{k: v.cuda() for k, v in c.items()} for c in corrs]


@pytest.mark.parametrize("layer", [0, 12, 25])
def test_training_forward_matches_the_eval_module(setup, layer):
    from train_neuron_correction import corrected

    model, mods, corrs = setup
    hook = f"blocks.{layer}.ln2.hook_normalized"
    _, cache = model.run_with_cache(PROMPT, names_filter=[hook])
    want = mods[layer].decode(mods[layer].encode(cache[hook]))
    got = corrected(mods[layer], corrs[layer], "recon_skip", cache[hook])
    assert torch.allclose(got, want, rtol=1e-4, atol=1e-4 * want.abs().max().item())


def test_kl_matches_error_stats_substitution(setup):
    """The training KL equals the KL of splicing the eval modules at every layer, as error_stats.py does."""
    from train_neuron_correction import kl_sum, predicted, replaced_mlps

    model, mods, corrs = setup
    L = model.cfg.n_layers
    tokens = model.to_tokens(PROMPT)
    keep = predicted(tokens, model.tokenizer.bos_token_id)
    with torch.no_grad():
        with replaced_mlps(model, mods, corrs, "recon_skip"):
            resid = model(tokens, stop_at_layer=L)
        got = float(kl_sum(model, model(tokens, stop_at_layer=L), resid, keep))
        stash = {}
        hooks = []
        for l, m in enumerate(mods):
            hooks.append((f"blocks.{l}.ln2.hook_normalized", lambda x, hook, l=l: stash.__setitem__(l, x)))
            hooks.append((f"blocks.{l}.hook_mlp_out", lambda y, hook, l=l, m=m: m.decode(m.encode(stash[l]))))
        p = model(tokens)[0, :-1].float().log_softmax(-1)
        q = model.run_with_hooks(tokens, fwd_hooks=hooks)[0, :-1].float().log_softmax(-1)
    assert got == pytest.approx(float((p.exp() * (p - q)).sum()), rel=1e-3)


@pytest.mark.parametrize("layer", [2, 20])
def test_kl_gradient_matches_finite_differences(setup, layer):
    """Moving a layer's bias along its gradient changes the KL as the gradient says, through all later layers.

    With every neuron kept: under TopK a small move can swap which neurons are kept, and the KL jumps where no
    gradient sees it (with the kept set held fixed, TopK gradients match to 0.1% as well)."""
    from neurons import NeuronReplacement
    from train_neuron_correction import kl_sum, predicted, replaced_mlps

    model, _, corrs = setup
    L = model.cfg.n_layers
    mods = [NeuronReplacement(model, l, top_k=model.cfg.d_mlp) for l in range(L)]
    tokens = model.to_tokens(PROMPT)
    keep = predicted(tokens, model.tokenizer.bos_token_id)
    with torch.no_grad():
        clean = model(tokens, stop_at_layer=L)
    b = corrs[layer]["b"].clone().requires_grad_(True)

    def kl(bias):
        cs = [dict(c, b=bias) if l == layer else c for l, c in enumerate(corrs)]
        with replaced_mlps(model, mods, cs, "recon_skip"):
            return kl_sum(model, clean, model(tokens, stop_at_layer=L), keep)

    with replaced_mlps(model, mods, [dict(c, b=b) if l == layer else c for l, c in enumerate(corrs)], "recon_skip"):
        (grad,) = torch.autograd.grad(kl_sum(model, clean, model(tokens, stop_at_layer=L), keep), b)
    step = 0.1 * grad / grad.norm()
    with torch.no_grad():
        numeric = float(kl(b + step) - kl(b - step)) / (2 * 0.1)
    assert numeric == pytest.approx(float(grad.norm()), rel=0.02)
