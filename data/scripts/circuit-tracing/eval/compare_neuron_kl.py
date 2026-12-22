"""Compare the neuron runs in runs/ with OpenAudit's published values: least-squares refit and KL-trained.

Prints a Markdown table and writes runs/results.json in OpenAudit's results format. Reads error_stats.py's
summary.json (Pile and FineWeb KL), recon_ev.py's FVU and run_eval.py's scores.jsonl (all shards).
DROP: a borderline prompt (top-1 probability 0.3085, cutoff 0.3) that make_prompts.py gave us in addition to
OpenAudit's 315. Graph scores are given without it and with it.

  python3 eval/compare_neuron_kl.py
"""
import json, statistics
from pathlib import Path
R = Path(__file__).resolve().parent.parent / "runs"
DROP = "task-0018"
PUB = {"neurons": (6.82, .061, .588, .894, .707), "neurons-recon": (4.324, .187, .662, .916, .516), "neurons-skip": (1.699, .511, .639, .922, .317),
       "neurons-recon-skip": (1.572, .527, .619, .915, .304), "linear-map": (4.528, .274, None, None, .618)}
FIT = {"neurons-recon": "recon", "neurons-skip": "skip", "neurons-recon-skip": "recon_skip", "linear-map": "linear"}
def kl(p):
    f = R / p / "summary.json"
    if not f.exists(): return None, None
    s = json.loads(f.read_text().replace("NaN", "null"))["substitution"]; return s["kl_all_layers"], s["top1_all_layers"]
def graph(p, drop=True):
    rows = [json.loads(l) for f in sorted((R / p).glob("s*/scores.jsonl")) for l in f.read_text().splitlines()]
    rows = list({r["id"]: r for r in reversed(rows) if not (drop and r["id"] == DROP)}.values())  # a prompt counts once
    return (len(rows), *(statistics.mean(r[f"{k}_score_bos_zeroed"] for r in rows) for k in ("replacement", "completeness"))) if rows else (0, None, None)
ev = json.loads((R / "fvu-fixed/all.json").read_text())["ev"]
def fvu(v, trained):
    if trained:
        f = R / f"fvu-kltrained/{FIT[v]}.json"
        e = list(json.loads(f.read_text())["ev"].values())[0] if f.exists() else None
    else: e = ev["neurons" if v == "neurons" else f"neurons:runs/neuron-fits-k64-fixed/{FIT[v]}"]
    return 1 - statistics.mean(e) if e else None
fmt = lambda x: "-" if x is None else f"{x:.3f}"
out = []
print("| variant | KL | top-1 | FineWeb KL | FVU | replacement (n) | completeness | replacement, all 316 |\n|---|---|---|---|---|---|---|---|")
for v, pub in PUB.items():
    print(f"| {v}, published | {fmt(pub[0])} | {fmt(pub[1])} | - | {fmt(pub[4])} | {fmt(pub[2])} (315) | {fmt(pub[3])} | - |")
    for tr in (False, True):
        if tr and v not in FIT: continue
        k, t = kl(f"kl-{'kltrained' if tr else 'fixed'}/{v}")
        if k is None: continue
        fw = kl(f"kl-{'kltrained' if tr else 'fixed'}-fineweb/{v}")[0]
        base = f"{'kltrained' if tr else 'fixed'}/s/{v}"; n, rep, comp = graph(base); f = fvu(v, tr)
        print(f"| {v}, {'**KL-trained**' if tr else 'refit'} | {fmt(k)} | {fmt(t)} | {fmt(fw)} | {fmt(f)} | {fmt(rep)} ({n}) | {fmt(comp)} | {fmt(graph(base, False)[1])} |")
        m = dict(kl_mlp=k, top1_mlp=t, replacement_mlp=rep, completeness_mlp=comp, fvu=f, kl_fineweb_mlp=fw)
        out.append({"key": f"local/{v}{'-kl' if tr else ''}/google/gemma-2-2b", "method": "sparse-replacement-models", "variant": v + ("-kl" if tr else ""),
                    "subject": "google/gemma-2-2b", "sites": [{"role": "write", "source": "MLP out, layers 0-25"}], "params": {"topK": 64, "trainingData": "monology/pile-uncopyrighted"},
                    "results": [{"eval": "replacement-model-fidelity", "version": "2026-12", "metrics": {a: round(b, 3) for a, b in m.items() if b is not None}}]})
(R / "results.json").write_text(json.dumps({"artifacts": out}, indent=2))
