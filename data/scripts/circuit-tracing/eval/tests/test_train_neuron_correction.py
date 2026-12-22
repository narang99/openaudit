"""Checks of the KL trainer on Gemma 2 2B. Needs a CUDA GPU and the model (skipped otherwise).

  .venv/bin/python -m pytest eval/tests/test_train_neuron_correction.py

The parts that need no model are checked on small tensors in test_train_neuron_correction_cpu.py.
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
    """The model, the eval modules with a random correction, and the trainer's corrections with the same values."""
    from safetensors.torch import save_file

    import neurons
    from llamascopium import LanguageModelConfig, load_model
    from train_neuron_correction import Correction

    model = load_model(
        LanguageModelConfig(
            model_name="google/gemma-2-2b", device="cuda", dtype=torch.float32, backend="transformer_lens"
        )
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    path = tmp_path_factory.mktemp("scale") / "scale.safetensors"
    save_file({"scale": torch.linspace(0.3, 0.9, model.cfg.n_layers)}, str(path))
    neurons.POST_SCALE, neurons.FIXED_SCALE = "fixed", str(path)
    generator = torch.Generator().manual_seed(0)
    d_model = model.cfg.d_model
    values = [
        {
            "W_recon": torch.eye(d_model) + 0.01 * torch.randn(d_model, d_model, generator=generator),
            "W_skip": 0.01 * torch.randn(d_model, d_model, generator=generator),
            "b": 0.1 * torch.randn(d_model, generator=generator),
        }
        for _ in range(model.cfg.n_layers)
    ]
    eval_modules = [neurons.NeuronReplacement(model, layer, correction=v) for layer, v in enumerate(values)]
    corrections = [Correction("recon_skip", v) for v in values]
    return model, eval_modules, corrections


@pytest.mark.parametrize("layer", [0, 12, 25])
def test_training_forward_matches_the_eval_module(setup, layer):
    from train_neuron_correction import NeuronWeights, corrected_output

    model, eval_modules, corrections = setup
    hook = f"blocks.{layer}.ln2.hook_normalized"
    _, cache = model.run_with_cache(PROMPT, names_filter=[hook])
    want = eval_modules[layer].decode(eval_modules[layer].encode(cache[hook]))
    with torch.no_grad():
        got = corrected_output(NeuronWeights.from_replacement(eval_modules[layer]), corrections[layer], cache[hook])
    assert torch.allclose(got, want, rtol=1e-4, atol=1e-4 * want.abs().max().item())


def test_kl_matches_error_stats_substitution(setup):
    """The training KL equals the KL of splicing the eval modules into every layer, as error_stats.py does."""
    from train_neuron_correction import NeuronWeights, kl_sum, replaced_mlps, scored_positions

    model, eval_modules, corrections = setup
    n_layers = model.cfg.n_layers
    tokens = model.to_tokens(PROMPT)
    scored = scored_positions(tokens, model.tokenizer.bos_token_id)
    with torch.no_grad():
        with replaced_mlps(model, [NeuronWeights.from_replacement(m) for m in eval_modules], corrections):
            replaced = model(tokens, stop_at_layer=n_layers)
        got = float(kl_sum(model, model(tokens, stop_at_layer=n_layers), replaced, scored))

        mlp_inputs = {}
        hooks = []
        for layer, module in enumerate(eval_modules):
            hooks.append(
                (f"blocks.{layer}.ln2.hook_normalized", lambda x, hook, layer=layer: mlp_inputs.__setitem__(layer, x))
            )
            hooks.append(
                (
                    f"blocks.{layer}.hook_mlp_out",
                    lambda y, hook, layer=layer, m=module: m.decode(m.encode(mlp_inputs[layer])),
                )
            )
        p = model(tokens)[0, :-1].float().log_softmax(-1)
        q = model.run_with_hooks(tokens, fwd_hooks=hooks)[0, :-1].float().log_softmax(-1)
    assert got == pytest.approx(float((p.exp() * (p - q)).sum()), rel=1e-3)


@pytest.mark.parametrize("layer", [2, 20])
def test_kl_gradient_matches_finite_differences(setup, layer):
    """Moving a layer's bias along its gradient changes the KL as the gradient says, through all later layers.

    Every neuron is kept here. Under top-k a small move can swap which neurons are kept, and the KL jumps where no
    gradient sees it (with the kept set held fixed, top-k gradients match to 0.1% as well).
    """
    from train_neuron_correction import Correction, kl_sum, neuron_weights, replaced_mlps, scored_positions

    model, _, corrections = setup
    n_layers = model.cfg.n_layers
    all_neurons = neuron_weights(model, top_k=model.cfg.d_mlp)
    tokens = model.to_tokens(PROMPT)
    scored = scored_positions(tokens, model.tokenizer.bos_token_id)
    with torch.no_grad():
        clean = model(tokens, stop_at_layer=n_layers)
    start = {name: p.detach() for name, p in corrections[layer].named_parameters()}

    def kl_with_bias(bias: torch.Tensor) -> torch.Tensor:
        moved = Correction("recon_skip", start | {"b": bias})
        layers = [moved if l == layer else c for l, c in enumerate(corrections)]
        with replaced_mlps(model, all_neurons, layers):
            return kl_sum(model, clean, model(tokens, stop_at_layer=n_layers), scored)

    trained = Correction("recon_skip", start)
    with replaced_mlps(model, all_neurons, [trained if l == layer else c for l, c in enumerate(corrections)]):
        kl_sum(model, clean, model(tokens, stop_at_layer=n_layers), scored).backward()
    grad = trained.b.grad
    step = 0.1 * grad / grad.norm()
    with torch.no_grad():
        numeric = float(kl_with_bias(start["b"] + step) - kl_with_bias(start["b"] - step)) / (2 * 0.1)
    assert numeric == pytest.approx(float(grad.norm()), rel=0.02)
