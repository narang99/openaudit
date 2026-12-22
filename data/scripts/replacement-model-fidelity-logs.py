"""Writes the Inspect log of our Replacement Model Fidelity graph runs on Gemma 2 2B, so that the
runner can import it as a run: data/cache/replacement-model-fidelity/logs/google-gemma-2-2b.eval.

Reads the per-prompt scores (`scores.jsonl`) that data/scripts/circuit-tracing/eval/run_eval.py
writes under data/scripts/circuit-tracing/runs (git ignores them; the log's metadata has their
sha256). Each of the 315 graph prompts (runs/prompts-hybrid.json) is one sample: the prompt, and the
model's own top next token as the target and the reply. Each replacement has one score, its
replacement score with MLP error nodes only, and `<variant>/replacement_mlp` (the same) and
`<variant>/completeness_mlp` scores, all with BOS kept constant. The sample metadata
(`circuitGraphs`) has each replacement's scores, the share of the graph's input that each layer's
error nodes carry, and the link to its pruned graph on Neuronpedia (`graphUrl`), for each graph in
the manifest that `--graphs` names (a JSON line per graph: variant, prompt_id, graph_url).
A run that is not in yet (all its shards) is left out. Uses the runner's Inspect version:
  cd apps/runner && uv run python ../../data/scripts/replacement-model-fidelity-logs.py \
      [--graphs <manifest>]
Then import the log:
  uv run openaudit-runner import <log> --model google/gemma-2-2b --eval replacement-model-fidelity
"""

import argparse
import hashlib
import json
import re
from datetime import UTC, datetime
from pathlib import Path

from inspect_ai import __version__ as inspect_version
from inspect_ai.log import (
    EvalConfig,
    EvalDataset,
    EvalLog,
    EvalSample,
    EvalSpec,
    EvalStats,
    write_eval_log,
)
from inspect_ai.model import ChatMessageAssistant, ChatMessageUser, ModelOutput
from inspect_ai.scorer import Score

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "data" / "scripts" / "circuit-tracing" / "runs"
OUT = ROOT / "data" / "cache" / "replacement-model-fidelity" / "logs" / "google-gemma-2-2b.eval"
TASK = "openaudit_runner/circuit_tracing_fidelity"
SUBJECT = "google/gemma-2-2b"
CODE = "https://github.com/decoderesearch/openaudit/tree/main/data/scripts/circuit-tracing"
N_PROMPTS = 315
LAYERS = 26

# The run dirs of each replacement (score key: its variant's slug, with `_` for `-`), with MLP error
# nodes only (`mlp`). The Lorsa and attention-as-error runs (run_variant.py --setting lorsa,
# attnerr) are experimental and not part of the eval. A list: runs whose rows are merged, the first
# row of a prompt kept (the CLT ran its first 120 prompts on one pod, the rest in shards). Neurons:
# the fixed-scale fits (runs/fixed).
RUN_DIRS = {
    "plt": {"mlp": "bos/plt"},
    "skip_plt": {"mlp": "bos/skip"},
    "clt": {"mlp": ["pod2/clt-score", "fix/clt-score-0", "fix/clt-score-1", "fix/clt-score-2"]},
    **{
        v.replace("-", "_"): {"mlp": f"fixed/s/{v}"}
        for v in ["neurons", "neurons-recon", "neurons-skip", "neurons-recon-skip"]
    },
    # Corrections trained with the KL term (eval/train_neuron_correction.py).
    **{
        f"{v.replace('-', '_')}_kl": {
            "mlp": f"kltrained/s/{v}",
            "lorsa": f"kltrained/s/lorsa-{v}",
            "attn": f"kltrained/s/{v}-attnerr",
        }
        for v in ["neurons-recon", "neurons-recon-skip"]
    },
}
SETTINGS = {"mlp": "MLP errors only"}
METRIC = {"mlp": "replacement_mlp"}
NODE = re.compile(r"blocks\.(\d+)\.hook_(mlp|attn)_out\.error")

inputs: dict[str, str] = {}


def files_of(rel: str) -> list[Path]:
    d = RUNS / rel
    if (d / "scores.jsonl").exists():
        return [d / "scores.jsonl"]
    shards = sorted(p for p in d.glob("s*") if re.fullmatch(r"s\d+", p.name))
    if not shards or not all((p / "scores.jsonl").exists() and (p / "summary.json").exists() for p in shards):
        return []
    return [p / "scores.jsonl" for p in shards]


def rows_of(spec: str | list[str]) -> dict[str, dict] | None:
    """The rows of a run by prompt id, or None while it does not have all the prompts."""
    files = [f for rel in ([spec] if isinstance(spec, str) else spec) for f in files_of(rel)]
    if not files:
        return None
    rows: dict[str, dict] = {}
    for f in files:
        data = f.read_bytes()
        inputs[str(f.relative_to(RUNS))] = hashlib.sha256(data).hexdigest()
        for line in data.decode().splitlines():
            if line.strip():
                r = json.loads(line.replace("NaN", "null"))
                rows.setdefault(r["id"], r)
    return rows if len(rows) == N_PROMPTS else None


def by_layer(row: dict) -> dict[str, list[float]] | None:
    """The share of the graph's input that each layer's MLP and attention error nodes carry."""
    nodes = row.get("error_share_by_node")
    if not nodes:
        return None
    out = {"mlp": [0.0] * LAYERS, "attn": [0.0] * LAYERS}
    for name, share in nodes.items():
        m = NODE.fullmatch(name)
        if m:
            out[m.group(2)][int(m.group(1))] = round(share, 4)
    return out


def graph_urls(path: Path | None) -> dict[tuple[str, str], str]:
    """The Neuronpedia URL of each pruned MLP-only graph, by score key and prompt id."""
    if not path:
        return {}
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return {(r["variant"].replace("-", "_"), r["prompt_id"]): r["graph_url"] for r in rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graphs", type=Path, help="The manifest of the graphs on Neuronpedia.")
    urls = graph_urls(ap.parse_args().graphs)
    prompts = json.loads((RUNS / "prompts-hybrid.json").read_text())["prompts"]
    runs = {
        key: {s: rows_of(spec) for s, spec in dirs.items()} for key, dirs in RUN_DIRS.items()
    }
    for key, by in runs.items():
        print(key, {s: ("ok" if r else "missing") for s, r in by.items()})
    model = f"hf/{SUBJECT}"
    when = datetime.now(UTC).isoformat()
    samples = []
    for p in prompts:
        scores: dict[str, Score] = {}
        graphs: dict[str, dict] = {}
        for key, by in runs.items():
            g: dict[str, dict] = {}
            for setting, rows in by.items():
                if not rows:
                    continue
                r = rows[p["id"]]
                g[setting] = {
                    "replacement": round(r["replacement_score_bos_zeroed"], 4),
                    "completeness": round(r["completeness_score_bos_zeroed"], 4),
                    **({"errorByLayer": e} if (e := by_layer(r)) else {}),
                }
                if setting == "mlp" and (url := urls.get((key, p["id"]))):
                    g[setting]["graphUrl"] = url
                scores[f"{key}/{METRIC[setting]}"] = Score(value=g[setting]["replacement"])
                if setting == "mlp":
                    scores[key] = Score(
                        value=g[setting]["replacement"],
                        explanation="The replacement score of the full graph, with MLP error nodes only.",
                    )
                    scores[f"{key}/completeness_mlp"] = Score(value=g[setting]["completeness"])
            if g:
                graphs[key] = g
        samples.append(
            EvalSample(
                id=p["id"],
                epoch=1,
                input=p["prompt"],
                target=p["target"],
                messages=[
                    ChatMessageUser(content=p["prompt"]),
                    ChatMessageAssistant(content=p["target"], model=model),
                ],
                output=ModelOutput.from_content(model=model, content=p["target"]),
                scores=scores,
                metadata={
                    "part": p["part"],
                    "category": p["category"],
                    "topProb": p["top1_prob"],
                    "circuitGraphs": {"layers": LAYERS, "settings": SETTINGS, "variants": graphs},
                    "openauditSettings": {
                        "Graph": "full, unpruned; at most 10,000 feature nodes",
                        "Target logits": "top logits covering 95% of probability (at most 10)",
                        "Scores": "BOS kept constant",
                    },
                },
            )
        )
    log = EvalLog(
        status="success",
        eval=EvalSpec(
            created=when,
            task=TASK,
            task_args={},
            dataset=EvalDataset(
                name="circuit-tracing-graph-prompts",
                location=f"{CODE}/eval/make_prompts.py",
                samples=len(samples),
                sample_ids=[s.id for s in samples],
                shuffled=False,
            ),
            model=model,
            config=EvalConfig(),
            packages={"inspect_ai": inspect_version},
            metadata={
                "source": CODE,
                "inputs": dict(sorted(inputs.items())),
                "note": (
                    "OpenAudit built one attribution graph for each prompt and replacement with the "
                    "vendored llamascopium attribution, and scored the full graph. Prompts: held-out "
                    "Pile snippets and task prompts; the target is the model's own top next token."
                ),
            },
        ),
        stats=EvalStats(started_at=when, completed_at=when),
        samples=samples,
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    write_eval_log(log, str(OUT), format="eval")
    print(f"{len(samples)} samples -> {OUT} ({OUT.stat().st_size >> 10} KB)")


if __name__ == "__main__":
    main()
