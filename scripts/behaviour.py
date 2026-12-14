"""Task behaviour and per-token analysis with every MLP replaced (``lsae.experiments.behaviour``; fixed-KL task, 3 Dec):

    python scripts/behaviour.py --model Qwen/Qwen3-0.6B --unmodified runs/fixedkl-unmodified-qwen3-0.6b runs/<run> ...
    python scripts/behaviour.py --model Qwen/Qwen3-1.7B --transcoders mwhanna/qwen3-1.7b-transcoders-lowl0 --out runs/fixedkl-transcoders-qwen3-1.7b
    python scripts/behaviour.py --model Qwen/Qwen3-0.6B --hf-weights Qwen/Qwen3-0.6B-Base --clt bluelightai/clt-qwen3-0.6b-base-20k --out runs/published-clt-qwen3-0.6b-base
    add --quick for a few rows of everything (the full-size check)

``--clt``: released cross-layer transcoders in circuit-tracer's format, every MLP replaced, no error term (published
baselines, 13 Dec). ``--hf-weights``: the checkpoint whose weights are loaded into the architecture ``--model``
names, for one TransformerLens does not list (Qwen3-0.6B-Base); everything is then measured on that checkpoint,
against its own outputs.

A trained mask is scored at its budget: the common scale on its thresholds solved on the first validation rows its
matched scoring used, as in ``eval_matched``. Each run gets ``behaviour.json`` (``quick-behaviour.json`` with
--quick) in its folder. The unmodified model's benchmark answers are computed first in every call; agreement is
measured against them. Test rows: the run's own test split, or for references the improvement loop's (rows 41,000
to 43,000 of the OpenWebText token file).
"""

import argparse
import json
import os
import time
import traceback
from pathlib import Path

import torch

from lsae.data.tokens import TokenStore
from lsae.evaluation.mask import mask_budget, solve_layer_scales, solve_mask_scale
from lsae.experiments import behaviour as B
from lsae.run import load_model, load_run
from lsae.training.runlog import environment

TOKEN_FILE = "data/tokens/openwebtext-qwen2.5-c256-s42-300k.npy"
TEST_ROWS = (41000, 43000)


def write(path: Path, result: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result) + "\n")
    print(f"written {path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", nargs="*", type=Path)
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", type=Path, default=Path("data/behaviour"))
    parser.add_argument("--unmodified", type=Path, help="also write the unmodified model's own numbers to this folder")
    parser.add_argument("--transcoders", help="a Hugging Face repository of per-layer transcoders (circuit-tracer's format)")
    parser.add_argument("--clt", help="a Hugging Face repository of cross-layer transcoders (circuit-tracer's format)")
    parser.add_argument("--hf-weights", help="a checkpoint of the same architecture as --model whose weights are loaded in its place")
    parser.add_argument("--clt-check-dtype", help="with --clt: only the error-term check, with the transcoders held in this precision (float32: "
                        "36 GB for Qwen3-0.6B's), written to error-check-<dtype>.json; the scoring itself holds them in bfloat16, as circuit-tracer's example does")
    parser.add_argument("--out", type=Path, help="the folder for the transcoders' result")
    parser.add_argument("--batch", type=int, default=8, help="contexts a batch for the references' text passes")
    parser.add_argument("--fvu-contexts", type=int, default=64)
    parser.add_argument("--prepend-bos", action="store_true", help="put <|endoftext|> (151643, TransformerLens's BOS for Qwen) before every context and prompt; the same original tokens are scored")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default=None, help="the frozen model's precision (e.g. bfloat16); by default the first run's, from model.dtype in its config.yaml")
    parser.add_argument("--reference-cache", type=Path, default=None, help="a folder in which the unmodified model's benchmark answers are kept and reused (they depend on the model, its precision and the data only; 20 minutes on Qwen3-14B)")
    parser.add_argument("--batch-tokens", type=int, default=None, help="padded tokens a batch of the benchmark passes (8192); lower it when a pass runs out of GPU memory. The scores do not depend on it")
    parser.add_argument("--reuse-scale", action="store_true", help="take a run's scale from its final.json (eval_matched.gate_scale: solved on the same rows by the same procedure) instead of solving it again")
    args = parser.parse_args()
    if args.batch_tokens is not None:
        B.BATCH_TOKENS = args.batch_tokens
    if args.dtype is None and args.runs:      # a run is scored on the model as it trained on it: the large models' runs hold it in half precision
        import yaml
        args.dtype = (yaml.safe_load((args.runs[0] / "config.yaml").read_text()).get("model") or {}).get("dtype")
        args.dtype_from_runs = True
    device, prefix = args.device, ("quick-" if args.quick else "") + ("bos-" if args.prepend_bos else "")
    bos = 151643 if args.prepend_bos else None
    if bos is not None and args.runs:
        raise SystemExit("--prepend-bos is a sensitivity check for references; trained masks are scored as they trained")
    if (args.transcoders or args.clt) and args.runs:
        raise SystemExit("transcoders need the model loaded without folded norms: score them in a call of their own")
    if args.transcoders and args.clt:
        raise SystemExit("per-layer and cross-layer transcoders are scored in calls of their own")
    if args.hf_weights and not args.clt:
        raise SystemExit("--hf-weights is for the released cross-layer transcoders' own checkpoint")
    if args.transcoders or args.clt:
        from transformer_lens import HookedTransformer
        other = None
        if args.hf_weights:
            other = other_checkpoint(args.model, args.hf_weights)
        model = HookedTransformer.from_pretrained(args.model, device=device, fold_ln=False, center_writing_weights=False,
                                                  center_unembed=False, **({} if other is None else {"hf_model": other}))
        del other
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
    else:
        model = load_model(args.model, device, args.dtype)
    checkpoint = args.hf_weights or args.model     # what the numbers are about
    test_rows = TokenStore(TOKEN_FILE).rows(TEST_ROWS)
    unmodified = B.Unmodified(model)
    started = time.time()
    manifest = json.loads((args.data / "manifest.json").read_text())
    key = {"model": checkpoint, "dtype": args.dtype, "quick": args.quick, "bos": bos, "data_sha256": manifest.get("sha256")}
    cache = None if args.reference_cache is None else args.reference_cache / (
        f"reference-{checkpoint.replace('/', '_')}-{args.dtype or 'float32'}{'-quick' if args.quick else ''}{'-bos' if bos is not None else ''}.json")
    reference = None
    if cache is not None and cache.exists():
        kept = json.loads(cache.read_text())
        if kept.get("key") == key:
            reference = kept["answers"]
    if reference is None:
        reference = B.answers(unmodified, args.data, device, args.quick, bos)
        if cache is not None:      # written whole or not at all: several GPUs may get here at once
            part = cache.with_name(f"{cache.name}.{os.getpid()}.part")
            part.write_text(json.dumps({"key": key, "answers": reference}) + "\n")
            os.replace(part, cache)
        source = f"in {time.time() - started:.0f} s"
    else:
        source = f"from {cache}"
    print(f"unmodified answers {source}: " + ", ".join(
        f"{k} {B.benchmark_scores({k: v}, None)[k]['accuracy']:.3f}" for k, v in reference.items()), flush=True)
    common = {"model": checkpoint, "dtype": args.dtype, "data_manifest": manifest, "quick": args.quick}
    if args.hf_weights:
        common["architecture_of"] = args.model
    if args.unmodified:
        started = time.time()
        result, _ = B.measure(model, unmodified, test_rows, args.data, device, 1, args.batch, reference, args.quick, bos)
        write(args.unmodified / f"{prefix}behaviour.json", {**common, "replacement": "unmodified", **result,
                                                            "seconds": time.time() - started, "environment": environment(device)})
    if args.transcoders:
        started = time.time()
        weights = B.load_transcoders(args.transcoders, model.cfg.n_layers, device)
        arm = B.Transcoders(model, weights)
        loaded = time.time() - started
        arm.first = 1 + (bos is not None)
        result, _ = B.measure(model, arm, test_rows, args.data, device, 1, args.batch, reference, args.quick, bos)
        sums = None
        n_fvu = args.batch if args.quick else args.fvu_contexts
        for start in range(0, n_fvu, args.batch):
            batch = torch.from_numpy(B.with_bos(test_rows[start:start + args.batch], bos).astype("int64")).to(device)
            part = arm.single_layer_fvu(batch, 1 + (bos is not None))
            sums = part if sums is None else [(a + c, b + d) for (a, b), (c, d) in zip(sums, part)]
        result["test_rows"]["single_layer_fvu"] = [e / v for e, v in sums]
        result["test_rows"]["single_layer_fvu_contexts"] = n_fvu
        write(args.out / f"{prefix}behaviour.json", {**common, "replacement": "transcoders", "repository": args.transcoders, "bos": bos,
                                                     "features_a_layer": int(weights[0]["b_enc"].numel()), **result,
                                                     "load_seconds": loaded, "seconds": time.time() - started,
                                                     "environment": environment(device)})
    if args.clt:
        score_clt(model, args, test_rows, reference, common, prefix, bos, device)
    failed = []
    for run in args.runs:
        try:
            score_run(run, model, args, reference, common, prefix, device)
        except Exception:  # noqa: BLE001 - one run's failure must not cost the others
            failed.append(run.name)
            print(f"{run.name}: FAILED\n{traceback.format_exc()}", flush=True)
    if failed:
        raise SystemExit(f"failed: {' '.join(failed)}")


def other_checkpoint(architecture: str, checkpoint: str):
    """``checkpoint``'s weights as a Hugging Face model, after checking that its architecture is ``architecture``'s
    (TransformerLens then converts them under that name)."""
    from transformers import AutoConfig, AutoModelForCausalLM

    a, b = AutoConfig.from_pretrained(architecture).to_dict(), AutoConfig.from_pretrained(checkpoint).to_dict()
    # everything that shapes a weight or the forward pass; not max_position_embeddings (40,960 against 32,768 for Qwen3-0.6B
    # and its Base checkpoint): positions are rotary, so it is a limit on the context's length and no weight
    same = ("hidden_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads", "intermediate_size", "vocab_size",
            "rms_norm_eps", "hidden_act", "head_dim", "rope_theta", "tie_word_embeddings", "attention_bias")
    differ = {key: (a.get(key), b.get(key)) for key in same if a.get(key) != b.get(key)}
    if differ:
        raise SystemExit(f"{checkpoint} is not of {architecture}'s architecture: {differ}")
    return AutoModelForCausalLM.from_pretrained(checkpoint, torch_dtype=torch.float32)


def score_clt(model, args, test_rows, reference: dict, common: dict, prefix: str, bos, device: str) -> None:
    """Released cross-layer transcoders: first the check with the error term on (the replaced model must be the
    checkpoint itself), then what they reconstruct on the checkpoint's own inputs (to set beside the model card),
    then every measure with every MLP replaced and no error term."""
    started = time.time()
    dtype = torch.bfloat16 if args.clt_check_dtype is None else getattr(torch, args.clt_check_dtype)
    weights = B.load_cross_layer_transcoders(args.clt, model.cfg.n_layers, device, dtype=dtype)
    arm = B.CrossLayerTranscoders(model, weights)
    loaded = time.time() - started
    first = 1 + (bos is not None)
    arm.first = first
    n_check = args.batch if args.quick else args.fvu_contexts
    kl = agree = tokens = 0.0
    sums = None
    for start in range(0, n_check, args.batch):
        batch = torch.from_numpy(B.with_bos(test_rows[start:start + args.batch], bos).astype("int64")).to(device)
        clean = B.forward(model, batch).logits.float().log_softmax(-1)
        replaced = arm.run(batch, error=True)[0].float().log_softmax(-1)
        kl += float((clean.exp() * (clean - replaced)).sum(-1)[:, first:].sum())
        agree += float((clean.argmax(-1) == replaced.argmax(-1))[:, first:].sum())
        tokens += batch.shape[0] * (batch.shape[1] - first)
        part = arm.on_clean_inputs(batch, first)
        sums = part if sums is None else {key: ([a + b for a, b in zip(sums[key], part[key])] if isinstance(part[key], list) else sums[key] + part[key])
                                          for key in part}
    error_check = {"contexts": n_check, "kl": kl / tokens, "top1_agreement": agree / tokens}
    print(f"error term on: KL {error_check['kl']:.3e}, top-1 agreement {error_check['top1_agreement']:.4f}", flush=True)
    clean_inputs = {"contexts": n_check,
                    "fvu_per_layer": [e / v for e, v in zip(sums["sse"], sums["spread"])],
                    "fvu": sum(sums["sse"]) / sum(sums["spread"]),
                    "active_per_layer": [c / sums["tokens"] for c in sums["count"]],
                    "active": sum(sums["count"]) / sums["tokens"]}
    print(f"on the checkpoint's own inputs: unexplained variance {clean_inputs['fvu']:.3f}, {clean_inputs['active'] / len(weights):.1f} "
          f"active features a layer", flush=True)
    if args.clt_check_dtype is not None:
        write(args.out / f"{prefix}error-check-{args.clt_check_dtype}.json",
              {**common, "repository": args.clt, "bos": bos, "transcoder_dtype": args.clt_check_dtype, "error_term_check": error_check,
               "clean_inputs": clean_inputs, "seconds": time.time() - started, "environment": environment(device)})
        return
    result, _ = B.measure(model, arm, test_rows, args.data, device, 1, args.batch, reference, args.quick, bos)
    write(args.out / f"{prefix}behaviour.json", {**common, "replacement": "cross_layer_transcoders", "repository": args.clt, "bos": bos,
                                                 "features_a_layer": int(weights[0]["b_enc"].numel()),
                                                 "jumprelu": weights[0]["threshold"] is not None,
                                                 "error_term_check": error_check, "clean_inputs": clean_inputs, **result,
                                                 "load_seconds": loaded, "seconds": time.time() - started,
                                                 "environment": environment(device)})


def score_run(run: Path, model, args, reference: dict, common: dict, prefix: str, device: str) -> None:
    started = time.time()
    cfg, store, _, mask = load_run(run, model)
    if cfg.model.name != args.model:
        raise SystemExit(f"{run.name} is a run of {cfg.model.name}, not {args.model}")
    if getattr(args, "dtype_from_runs", False) and (cfg.model.dtype or None) != (args.dtype or None):
        raise SystemExit(f"{run.name} trained with the model in {cfg.model.dtype or 'single precision'}, and the model here is loaded in "
                         f"{args.dtype or 'single precision'}: score runs of one precision in one call")
    first = 1 if cfg.data.drop_first_position else 0
    target = mask_budget(cfg)
    solved, matched = None, {}
    if args.reuse_scale and (run / "final.json").exists():
        matched = json.loads((run / "final.json").read_text()).get("eval_matched") or {}
        if "gate_scale" in matched and cfg.eval.matched is not None and cfg.eval.matched.split == "val":
            solved = {"gate_scale": matched["gate_scale"], "active": None, "from": "final.json"}
    layers = None
    if cfg.trainable.mask.kind == "band":
        # a band mask is scored with one scale a layer, every layer at its own budget (as its matched scoring is)
        if solved is not None and "layer_scales" in matched:
            layers = {"layer_scales": matched["layer_scales"], "active": None}
        else:
            layers = solve_layer_scales(model, mask, store.rows(cfg.data.val)[:cfg.eval.matched.contexts], cfg.eval.batch_contexts,
                                        first, target / mask.n_layers)
        solved = {"gate_scale": 1.0, "active": layers["active"], "from": "final.json" if layers["active"] is None else "solved here"}
        mask.layer_scale = torch.tensor(layers["layer_scales"], dtype=torch.float64)
    if solved is None:
        with torch.no_grad():
            solved = solve_mask_scale(model, mask, store.rows(cfg.data.val)[:cfg.eval.matched.contexts], cfg.eval.batch_contexts,
                                      first, target)
    mask.gate_scale = solved["gate_scale"]
    rows = store.rows(cfg.data.test)
    result, _ = B.measure(model, B.MaskArm(mask), rows, args.data, device, first, cfg.eval.batch_contexts, reference, args.quick)
    if layers is not None:
        result["layer_scales"] = layers["layer_scales"]
    write(run / f"{prefix}behaviour.json", {**common, "replacement": "mask", "run": run.name, "gate_scale": solved["gate_scale"],
                                            "solved_on": {"split": "val", "contexts": cfg.eval.matched.contexts,
                                                          "active": solved["active"], "target": target,
                                                          "taken_from": solved.get("from", "solved here")},
                                            **result, "seconds": time.time() - started, "environment": environment(device)})


if __name__ == "__main__":
    main()
