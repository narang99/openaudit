"""Checks of the KL trainer's parts that need no model, on small tensors. Runs on a CPU.

.venv/bin/python -m pytest eval/tests/test_train_neuron_correction_cpu.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from train_neuron_correction import (  # noqa: E402
    TRAINED,
    Correction,
    NeuronWeights,
    corrected_output,
    fvu_sample,
    kl_sum,
    layer_fvu,
    learning_rate,
    replaced_mlps,
    scored_positions,
    sparse_neuron_output,
)

D = 4


def random_start(seed: int = 0) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    return {
        "W_recon": torch.randn(D, D, generator=g),
        "W_skip": torch.randn(D, D, generator=g),
        "b": torch.randn(D, generator=g),
    }


@pytest.mark.parametrize("mode", sorted(TRAINED))
def test_correction_matches_its_formula(mode):
    start = random_start()
    correction = Correction(mode, start, device="cpu")
    y, x = torch.randn(3, D), torch.randn(3, D)
    want = {
        "recon": y @ start["W_recon"] + start["b"],
        "recon_skip": y @ start["W_recon"] + x @ start["W_skip"] + start["b"],
        "skip": y + x @ start["W_skip"] + start["b"],
        "linear": x @ start["W_skip"] + start["b"],
    }[mode]
    got = correction(None if mode == "linear" else y, x)
    assert torch.allclose(got, want, atol=1e-6)
    assert [name for name, _ in correction.named_parameters()] == list(TRAINED[mode])


@pytest.mark.parametrize("mode", sorted(TRAINED))
def test_saved_tensors_give_the_same_output_with_the_full_formula(mode):
    """The saved W_recon, W_skip and b, used as out = y W_recon + x W_skip + b, give what the module gives."""
    correction = Correction(mode, random_start(), device="cpu")
    saved = correction.all_tensors(D)
    y, x = torch.randn(3, D), torch.randn(3, D)
    full = y @ saved["W_recon"] + x @ saved["W_skip"] + saved["b"]
    if mode == "linear":
        full = x @ saved["W_skip"] + saved["b"]  # no neurons: W_recon is not used
    with torch.no_grad():
        assert torch.allclose(correction(None if mode == "linear" else y, x), full, atol=1e-6)


def test_layer_fvu_is_squared_error_over_variance():
    target = torch.tensor([[1.0, 0.0], [3.0, 2.0], [5.0, 4.0]])
    out = target + torch.tensor([[1.0, 0.0], [0.0, 0.0], [0.0, -1.0]])
    # Squared error 1 + 1 = 2. Variance around the column means (3, 2): (4 + 0 + 4) + (4 + 0 + 4) = 16.
    assert float(layer_fvu(out, target)) == pytest.approx(2 / 16)
    assert float(layer_fvu(target, target)) == 0.0
    assert float(layer_fvu(target.mean(0).expand_as(target), target)) == pytest.approx(1.0)


def toy_model(vocab: int = 7, d_model: int = D, cap: float = 3.0) -> SimpleNamespace:
    torch.manual_seed(0)
    unembed = torch.nn.Linear(d_model, vocab, bias=False)
    return SimpleNamespace(
        unembed=unembed, ln_final=torch.nn.Identity(), cfg=SimpleNamespace(output_logits_soft_cap=cap)
    )


def direct_kl(model, clean, replaced, scored):
    def log_probs(r):
        logits = model.unembed(r)
        cap = model.cfg.output_logits_soft_cap
        return (cap * torch.tanh(logits / cap)).log_softmax(-1)

    p, q = log_probs(clean), log_probs(replaced)
    return ((p.exp() * (p - q)).sum(-1) * scored).sum()


def test_chunked_kl_matches_direct_kl_in_value_and_gradient():
    model = toy_model()
    clean = torch.randn(2, 5, D)
    scored = torch.tensor([[1, 1, 0, 1, 1], [1, 0, 1, 1, 0]], dtype=torch.bool)
    replaced = (clean + 0.3 * torch.randn(2, 5, D)).requires_grad_(True)
    chunked = kl_sum(model, clean, replaced, scored, chunk=2)  # 3 chunks, the last one short
    (grad_chunked,) = torch.autograd.grad(chunked, replaced)
    direct = direct_kl(model, clean, replaced, scored)
    (grad_direct,) = torch.autograd.grad(direct, replaced)
    assert float(chunked.detach()) == pytest.approx(float(direct.detach()), rel=1e-5)
    assert torch.allclose(grad_chunked, grad_direct, atol=1e-6)


def test_chunked_kl_without_gradient_is_the_value():
    model = toy_model()
    clean = torch.randn(1, 4, D)
    scored = torch.ones(1, 4, dtype=torch.bool)
    with torch.no_grad():
        got = kl_sum(model, clean, clean + 0.1, scored, chunk=3)
    # A small KL: float32 rounding in p * (p - q) limits agreement to about 1e-5 relative.
    assert float(got) == pytest.approx(float(direct_kl(model, clean, clean + 0.1, scored)), rel=1e-4)
    assert float(kl_sum(model, clean, clean, scored)) == pytest.approx(0.0, abs=1e-6)


def test_scored_positions_skip_predictions_of_bos():
    bos = 2
    tokens = torch.tensor([[2, 5, 6, 2, 7, 8]])
    # Position i predicts token i + 1. Position 2 predicts BOS, and the last position predicts nothing.
    assert scored_positions(tokens, bos).tolist() == [[True, True, False, True, True, False]]


def test_fvu_sample_picks_real_tokens_only():
    bos = 2
    tokens = torch.tensor([[2, 5, 6, 7, 2, 8, 9, 4]])
    assert fvu_sample(tokens, bos, 0).equal(tokens.ne(bos))
    torch.manual_seed(0)
    picked = fvu_sample(tokens, bos, 3)
    assert int(picked.sum()) == 3
    assert not (picked & tokens.eq(bos)).any()


def test_learning_rate_warms_up_then_decays_to_zero():
    peak, warmup, total_steps = 1e-2, 10, 110
    assert learning_rate(0, peak, warmup, total_steps) == pytest.approx(peak / 10)
    assert learning_rate(9, peak, warmup, total_steps) == pytest.approx(peak)
    assert learning_rate(10, peak, warmup, total_steps) == pytest.approx(peak)
    assert learning_rate(60, peak, warmup, total_steps) == pytest.approx(peak / 2)
    assert learning_rate(110, peak, warmup, total_steps) == pytest.approx(0.0, abs=1e-12)
    assert all(
        learning_rate(s + 1, peak, warmup, total_steps) <= learning_rate(s, peak, warmup, total_steps)
        for s in range(10, 110)
    )
    assert not math.isnan(learning_rate(5, peak, warmup, warmup))


def toy_neurons(post_norm: bool, k: int = 3, d_mlp: int = 6) -> NeuronWeights:
    g = torch.Generator().manual_seed(1)
    return NeuronWeights(
        W_gate=torch.randn(D, d_mlp, generator=g),
        W_in=torch.randn(D, d_mlp, generator=g),
        b_in=torch.randn(d_mlp, generator=g),
        W_out=torch.randn(d_mlp, D, generator=g),
        act_fn=torch.nn.functional.gelu,
        ln_in_w=torch.rand(D, generator=g) + 0.5,
        fixed_scale=0.37 if post_norm else None,
        ln_post_w=torch.rand(D, generator=g) + 0.5 if post_norm else None,
        k=k,
    )


@pytest.mark.parametrize("post_norm", [True, False])
def test_sparse_neuron_output_keeps_the_top_k_neurons(post_norm):
    """Gated activations, the k largest by size kept, the down projection, then the post-norm scale and weight."""
    w = toy_neurons(post_norm)
    x = torch.randn(5, D, generator=torch.Generator().manual_seed(2))
    z = x * w.ln_in_w
    a = torch.nn.functional.gelu(z @ w.W_gate) * (z @ w.W_in) + w.b_in
    want = torch.zeros(5, D)
    for token in range(5):
        kept = a[token].abs().argsort(descending=True)[: w.k]
        want[token] = a[token, kept] @ w.W_out[kept]
    if post_norm:
        want = want * 0.37 * w.ln_post_w
    assert torch.allclose(sparse_neuron_output(w, x), want, atol=1e-5)


def test_sparse_neuron_output_gradient_flows_through_the_kept_neurons_only():
    w = toy_neurons(post_norm=True, k=2)
    w.W_out = w.W_out.clone().requires_grad_(True)
    x = torch.randn(1, D, generator=torch.Generator().manual_seed(3))
    sparse_neuron_output(w, x).sum().backward()
    z = x * w.ln_in_w
    a = torch.nn.functional.gelu(z @ w.W_gate) * (z @ w.W_in) + w.b_in
    kept = set(a[0].abs().argsort(descending=True)[:2].tolist())
    rows_with_grad = {i for i in range(w.W_out.shape[0]) if w.W_out.grad[i].abs().sum() > 0}
    assert rows_with_grad == kept


class ToyBlock(torch.nn.Module):
    """Stands in for a TransformerLens block: residual + apply_mlp(ln2(residual)), with a norm weight that is not 1."""

    def __init__(self, seed: int = 5):
        super().__init__()
        from transformer_lens.components import RMSNorm

        self.ln2 = RMSNorm({"d_model": D, "n_layers": 1, "n_ctx": 8, "d_head": 1, "act_fn": "gelu"})
        with torch.no_grad():
            self.ln2.w.copy_(torch.rand(D, generator=torch.Generator().manual_seed(seed)) + 0.5)

    def apply_mlp(self, x: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(x)

    def forward(self, residual: torch.Tensor) -> torch.Tensor:
        return residual + self.apply_mlp(self.ln2(residual))


def rms_normalized(x: torch.Tensor) -> torch.Tensor:
    """What ln2.hook_normalized holds: x over its root mean square, before the weight."""
    return x / (x.pow(2).mean(-1, keepdim=True) + 1e-5).sqrt()


@pytest.mark.parametrize("recompute", [False, True])
def test_replaced_mlps_swaps_the_mlp_and_restores_it(recompute):
    model = SimpleNamespace(blocks=[ToyBlock(), ToyBlock()])
    weights = [toy_neurons(post_norm=False) for _ in model.blocks]
    corrections = [Correction("linear", random_start(layer), device="cpu") for layer in range(2)]
    x = torch.randn(3, D, generator=torch.Generator().manual_seed(4), requires_grad=True)
    with replaced_mlps(model, weights, corrections, recompute=recompute):
        out = model.blocks[1](model.blocks[0](x))
        out.sum().backward()
    after_first = x + corrections[0](None, rms_normalized(x))
    assert torch.allclose(out, after_first + corrections[1](None, rms_normalized(after_first)), atol=1e-5)
    assert corrections[0].W_skip.grad is not None and corrections[1].W_skip.grad is not None
    assert all("apply_mlp" not in vars(b) and "forward" not in vars(b) for b in model.blocks)
    assert all(hasattr(b.ln2, "w") for b in model.blocks)
    assert torch.equal(model.blocks[0](x), x)


def test_replaced_mlps_applies_the_norm_weight_once():
    """The KL path (through apply_mlp) gives the same MLP output as the FVU path (from hook_normalized)."""
    block = ToyBlock()
    weights = toy_neurons(post_norm=True)
    weights.ln_in_w = block.ln2.w.detach().clone()
    correction = Correction("recon_skip", random_start(), device="cpu")
    x = torch.randn(3, D, generator=torch.Generator().manual_seed(6))
    with replaced_mlps(SimpleNamespace(blocks=[block]), [weights], [correction]):
        through_apply_mlp = block(x) - x
    from_hook_normalized = corrected_output(weights, correction, rms_normalized(x))
    assert torch.allclose(through_apply_mlp, from_hook_normalized, atol=1e-5)


def test_replaced_mlps_restores_the_model_after_an_error():
    model = SimpleNamespace(blocks=[ToyBlock()])
    correction = Correction("linear", random_start(), device="cpu")
    with pytest.raises(RuntimeError):
        with replaced_mlps(model, [toy_neurons(post_norm=False)], [correction], recompute=True):
            raise RuntimeError("out of memory")
    assert "apply_mlp" not in vars(model.blocks[0]) and "forward" not in vars(model.blocks[0])
