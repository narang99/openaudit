# Circuit tracing eval: replacement and completeness scores

For each prompt, `run_eval.py` builds an attribution graph with a replacement and scores the full,
unpruned graph.

- `neurons.py`: the neuron baseline, which needs no training. Gemma 2 2B's MLP neurons, split by sign
  and sparsified to the top k=64 per layer and token, following Shabalin & Piotrowski
  ([arXiv 2610.24521](https://arxiv.org/abs/2610.24521)). Same hooks as the transcoders. Its
  optional linear correction (the paper's "recon+skip") is fit by `fit_neuron_correction.py`, without
  the paper's KL term, or trained with it by `train_neuron_correction.py`.
- `train_neuron_correction.py`: trains the neuron correction on FVU plus the model's output KL.
- `capability_benchmarks.py`: scores the replaced models on MMLU, ARC, HellaSwag, WinoGrande, GSM8K and
  HumanEval. The benchmarks are in `capability/`, from [narang99/ranges](https://github.com/narang99/ranges).
- `scores.py`: replacement and completeness scores, as circuit-tracer's `compute_graph_scores`, for any
  set of error nodes (MLP errors, Lorsa errors, or both), with the error share per node group.
  `tests/test_scores.py` checks it against circuit-tracer.
- `recon_ev.py`: explained variance of each layer's reconstruction on held-out Pile text. The graph
  scores normalize each node's inputs, so they are not a measure of reconstruction quality: report
  both.
- `make_prompts.py`: the prompt set. Held-out snippets from the test split of
  `monology/pile-uncopyrighted` (training uses only its train split; 8-16 tokens; target = the
  model's own top prediction; the source is recorded in the output's `natural_source`) plus task prompts in ten categories (`task_prompts.py`), kept only if
  the model predicts the intended token with probability above 0.3. `--mix` picks both, task only or
  natural only. Fixed seed.
- `prompts.json`: a small placeholder set, only for testing the pipeline.

Graphs come from the vendored llamascopium's attribution, the same path as Neuronpedia's CRM graph
server, with the same settings for every replacement: at most 10,000 feature nodes (the cap is
clamped to the number of active features), target logits = the top logits covering 95% of
probability (at most 10). Features beyond the cap are left out of the graph, not added to the error
nodes; each row records the share of input they carried (`dropped_input_share`). The features are
ranked for collection every `--update-interval` backward batches (default 4; 1 re-ranks after every
batch, as upstream llamascopium does). Graphs are built in bfloat16 unless `--dtype float32`. Attention has no
error node unless a Lorsa replaces it: frozen attention patterns make it an exact linear map.

The published Replacement Model Fidelity eval uses only graphs with MLP error nodes
(`run_variant.py --setting mlp`, the default). The other settings, `lorsa` (Lorsa replaces
attention) and `attnerr` (each attention layer's output is an error node, `eval/null_attention.py`),
are experimental: the scorer still supports them, but their results are not part of the eval.

`eval/kl_prompts.py` (experimental, not part of the eval) measures substitution KL and top-1
agreement on a prompt set, such as the graph prompts, with every MLP replaced: per prompt, the mean
over the positions after BOS and the final position alone. The eval's KL is on Pile windows
(`eval/error_stats.py`).

`--replacement` takes `neurons`, `neurons:<correction dir>`, `transcoders:<run dir>` (per-layer
transcoders or Lorsa from `../train.py`), `skip:<run dir>`, or several joined with `+`. Results:
per-prompt `scores.jsonl` and `summary.json` with means per part, category and length bucket.

```bash
.venv/bin/python eval/make_prompts.py --mix hybrid --out runs/prompts-hybrid.json
.venv/bin/python eval/run_eval.py --replacement neurons --prompts runs/prompts-hybrid.json --out runs/eval/neurons
.venv/bin/python eval/run_eval.py --replacement transcoders:runs/plt+transcoders:runs/lorsa --out runs/eval/plt-lorsa
.venv/bin/python eval/recon_ev.py --replacement neurons --replacement transcoders:runs/plt
.venv/bin/python -m pytest eval/tests/test_neurons.py           # needs a GPU
.venv/bin/python -m pytest eval/tests/test_train_neuron_correction.py   # needs a GPU
.venv/bin/python -m pytest eval/tests/test_train_neuron_correction_cpu.py
pytest eval/tests/test_scores.py                                # in a venv with circuit-tracer
```
