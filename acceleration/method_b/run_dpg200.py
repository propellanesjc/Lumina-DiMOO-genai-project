"""Run teacher verification and exact rebuild on the matched 200-prompt cohort."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "output/scheme-b/dpg200-shortcut-teacher-verify-rebuild"
FIXED = RUN.parent / "dpg200-shortcut-fixed-64-14"
CONTROL = RUN.parent / "dpg200-shortcut-warm6-period6-remask0"
PREVIOUS_PILOTS = tuple(RUN.parent / f"dpg{n}-shortcut-teacher-verify-rebuild" for n in (5, 10))
METRICS = ("dpg", "clipscore", "image-reward", "unipercept-iqa")
METHOD = "shortcut-warm6-period6-teacher-verify-rebuild"
ROUNDS = [*range(1, 7), *range(12, 65, 6)]
VERIFY_ROUNDS = list(range(12, 65, 6))
RULE = dict(fixed_interval=6, fixed_warmup=6, teacher_verify=[0.2, 4.0])

sys.path.insert(0, str(ROOT))


def jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def read_plan():
    return json.loads((RUN / "selection.json").read_text())


def prepare():
    matched = json.loads((CONTROL / "selection.json").read_text())
    fields = ("prompt_manifest", "prompt_manifest_sha256", "generation_seed",
              "width", "height", "timesteps", "cfg", "temperature")
    selection = {key: matched[key] for key in fields}
    assert hashlib.sha256((ROOT / selection["prompt_manifest"]).read_bytes()).hexdigest() == selection["prompt_manifest_sha256"]
    prompts = sum(matched["shards"], [])
    assert len(prompts) == len(set(prompts)) == 200 and [len(s) for s in matched["shards"]] == [100, 100]
    assert matched["full_rounds"] == ROUNDS
    reusable = {}
    prior_scores = {metric: {} for metric in METRICS}
    for pilot in PREVIOUS_PILOTS:
        prior = json.loads((pilot / "selection.json").read_text())
        assert {k: prior[k] for k in fields} == selection
        assert prior["method"] == METHOD and prior["rule"] == RULE
        assert prior["decode_full_rounds"] == ROUNDS and prior["verify_rounds"] == VERIFY_ROUNDS
        records = [r for file in sorted(pilot.glob("worker-*/metrics.jsonl")) for r in jsonl(file)]
        assert len(records) == len({r["prompt_id"] for r in records}) == len(prior["prompts"])
        assert {r["prompt_id"] for r in records} == set(prior["prompts"])
        for row in records:
            prompt = row["prompt_id"]
            assert prompt in prompts and prompt not in reusable
            assert row["seed"] == selection["generation_seed"] and row["method"] == METHOD
            assert row["full_model_calls"] == 24 and Path(row["image"]).is_file()
            assert row["sample_seconds"] > 0 and row["decode_seconds"] >= 0
            check_trace(row["rounds"])
            reusable[prompt] = row, pilot
        for metric in METRICS:
            scored = jsonl(pilot / "scoring" / f"{metric}-all.jsonl")
            assert len(scored) == len({r["prompt_id"] for r in scored}) == len(prior["prompts"])
            assert {r["prompt_id"] for r in scored} == set(prior["prompts"])
            for row in scored:
                assert row["metric"] == metric and row["method"] == METHOD
                assert row["seed"] == selection["generation_seed"] and math.isfinite(row["value"])
                prior_scores[metric][row["prompt_id"]] = row
    assert len(reusable) == 15
    selection.update(methods=[METHOD], prompts=prompts, shards=matched["shards"],
                     rule=RULE, decode_full_rounds=ROUNDS, verify_rounds=VERIFY_ROUNDS,
                     repeats_per_prompt_and_method=1, reused_prompt_ids=sorted(reusable),
                     reuse_sources=[str(run.relative_to(ROOT)) for run in PREVIOUS_PILOTS])
    path = RUN / "selection.json"
    if path.exists():
        assert read_plan() == selection
    else:
        path.write_text(json.dumps(selection, indent=2) + "\n")
    for shard in range(2):
        worker = RUN / f"worker-{shard}"
        worker.mkdir(exist_ok=True)
        log = worker / "metrics.jsonl"
        existing = {r["prompt_id"] for r in read_records(log)}
        with log.open("a", buffering=1) as stream:
            for prompt in selection["shards"][shard]:
                if prompt not in reusable or prompt in existing:
                    continue
                row, pilot = reusable[prompt]
                archived_image = Path(row["image"])
                path = RUN / "images" / archived_image.parent.name / f"{METHOD}.png"
                path.parent.mkdir(parents=True, exist_ok=True)
                if not path.is_symlink():
                    path.symlink_to(os.path.relpath(archived_image.resolve(strict=True), path.parent))
                assert path.resolve(strict=True) == archived_image.resolve(strict=True)
                record = dict(row, image=str(path), repeat=1, reused_canonical_image=True,
                              reused_measurement=True, source_run=str(pilot.relative_to(ROOT)))
                stream.write(json.dumps(record) + "\n")
    scoring = RUN / "scoring"
    scoring.mkdir(exist_ok=True)
    for shard in range(2):
        # The standard evaluator shards by sorted prompt ID.
        shard_ids = sorted(prompts)[shard::2]
        for metric in METRICS:
            path = scoring / f"{metric}-{shard}.jsonl"
            existing = {r["prompt_id"] for r in read_records(path)}
            with path.open("a", buffering=1) as stream:
                for prompt in shard_ids:
                    if prompt in prior_scores[metric] and prompt not in existing:
                        stream.write(json.dumps(prior_scores[metric][prompt]) + "\n")
    print(f"PREPARED 200 prompts, {len(reusable)} reused, {200-len(reusable)} new", flush=True)


def read_records(path):
    if not path.exists():
        return []
    raw = path.read_bytes()
    if raw and not raw.endswith(b"\n"):
        end = raw.rfind(b"\n") + 1
        with path.open("r+b") as stream:
            stream.truncate(end)
        raw = raw[:end]
    return [json.loads(line) for line in raw.splitlines()]


def check_trace(rounds):
    assert len(rounds) == 64 and rounds[-1]["kept_masked"] == 0
    assert [s["step"] for s in rounds if s["full_reason"]] == ROUNDS
    assert [s["step"] for s in rounds if "teacher_verification" in s] == VERIFY_ROUNDS
    for index, row in enumerate(rounds):
        assert row["remasked_positions"] == 0 and row["masked_before"] - row["committed"] == row["kept_masked"]
        if "teacher_verification" in row:
            prior = rounds[index - 5:index]
            assert all(not r["full_reason"] for r in prior)
            verified = row["teacher_verification"]
            assert verified["checked"] == sum(r["committed"] for r in prior)
            assert 0 <= verified["replaced"] <= min(verified["prefers_draft_alternative"],
                                                     verified["confident"], verified["checked"] - verified["top1_match"])


def generate(shard):
    from acceleration.method_b.generator import ShortcutBOptions
    from acceleration.method_b.benchmark_runner import Runner
    from PIL import Image

    plan = read_plan()
    prompts = plan["shards"][shard]
    worker = RUN / f"worker-{shard}"
    references = {}
    for file in CONTROL.glob("worker-*/metrics.jsonl"):
        for row in jsonl(file):
            if row["prompt_id"] in prompts:
                references[row["prompt_id"]] = (row["token_sha256"], (file.parent / row["image"]).resolve(strict=True))
    assert set(references) == set(prompts)

    path = worker / "metrics.jsonl"
    existing = read_records(path)
    completed = {r["prompt_id"] for r in existing}
    assert len(existing) == len(completed) and completed <= set(prompts)
    assert all(r["method"] == METHOD and r["seed"] == plan["generation_seed"] and
               Path(r["image"]).is_file() for r in existing)
    if completed == set(prompts):
        return
    runner = Runner(plan)
    start_input = runner.inputs(prompts[0])
    runner.decode(runner.sample(start_input, ShortcutBOptions(steps=2, fixed_budget=1)).codes)
    options = ShortcutBOptions(steps=plan["timesteps"], cfg_scale=plan["cfg"], temperature=plan["temperature"],
                               **plan["rule"])
    with path.open("a", buffering=1) as metrics:
        for prompt in prompts:
            if prompt in completed:
                continue
            inputs = runner.inputs(prompt)
            runner.sync()
            started = perf_counter()
            result = runner.sample(inputs, options)
            runner.sync()
            sample_seconds = perf_counter() - started
            started = perf_counter()
            image = runner.decode(result.codes)
            runner.sync()
            decode_seconds = perf_counter() - started
            check_trace(result.rounds)
            index, _ = runner.rows[prompt]
            png = RUN / "images" / f"{index:03d}_{prompt}" / f"{METHOD}.png"
            png.parent.mkdir(parents=True, exist_ok=True)
            codes = hashlib.sha256(result.codes.cpu().contiguous().numpy().tobytes()).hexdigest()
            old_hash, old_image = references[prompt]
            reuse = False
            if old_hash == codes:
                with Image.open(old_image) as old:
                    reuse = (old.mode, old.size, old.tobytes()) == (image.mode, image.size, image.tobytes())
            temporary = png.with_suffix(".tmp")
            temporary.unlink(missing_ok=True)
            if reuse:
                temporary.symlink_to(os.path.relpath(old_image, png.parent))
            else:
                image.save(temporary, format="PNG")
            temporary.replace(png)

            events = [s for s in result.rounds if "teacher_verification" in s]
            row = dict(prompt_id=prompt, seed=plan["generation_seed"], method=METHOD, repeat=1,
                       sample_seconds=sample_seconds, decode_seconds=decode_seconds,
                       image=str(png), token_sha256=codes, reused_canonical_image=reuse,
                       full_model_calls=len(ROUNDS) + len(events), reused_measurement=False, source_run="",
                       rounds=result.rounds)
            metrics.write(json.dumps(row) + "\n")
            completed.add(prompt)
            checked = sum(s["teacher_verification"]["checked"] for s in events)
            replaced = sum(s["teacher_verification"]["replaced"] for s in events)
            print(f"GENERATION shard={shard} count={len(completed)}/100 prompt={prompt} "
                  f"replaced={replaced}/{checked} full={row['full_model_calls']} "
                  f"{sample_seconds + decode_seconds:.3f}s", flush=True)
    print(f"GENERATION_COMPLETE shard={shard} count={len(completed)}", flush=True)


def save_csv(filename, rows):
    path = RUN / filename
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def report():
    prompts = read_plan()["prompts"]
    rows = [r for i in range(2) for r in jsonl(RUN / f"worker-{i}" / "metrics.jsonl")]
    paired = {r["prompt_id"]: r for r in rows}
    assert set(paired) == set(prompts) and len(rows) == len(paired)
    metrics = {}
    for metric in METRICS:
        scores = [row for shard in range(2) for row in jsonl(RUN / "scoring" / f"{metric}-{shard}.jsonl")]
        assert len(scores) == len({r["prompt_id"] for r in scores}) == 200
        assert {r["prompt_id"] for r in scores} == set(prompts)
        assert all(r["method"] == METHOD and r["metric"] == metric and r["seed"] == paired[r["prompt_id"]]["seed"]
                   and math.isfinite(r["value"]) for r in scores)
        metrics[metric] = {r["prompt_id"]: r["value"] for r in scores}
    per_image, per_round = [], []
    for prompt in prompts:
        row = paired[prompt]
        check_trace(row["rounds"])
        assert Path(row["image"]).is_file() and row["full_model_calls"] == 24
        events = [dict(prompt_id=prompt, round=r["step"], **r["teacher_verification"])
                  for r in row["rounds"] if "teacher_verification" in r]
        per_round.extend(events)
        counts = {k: sum(e[k] for e in events)
                  for k in ("checked", "top1_match", "confident", "prefers_draft_alternative", "replaced")}
        per_image.append(dict(prompt_id=prompt, seed=row["seed"], method=METHOD, **counts,
                              replaced_fraction=counts["replaced"]/counts["checked"],
                              full_model_calls=row["full_model_calls"],
                              seconds=row["sample_seconds"] + row["decode_seconds"], image=row["image"],
                              reused_measurement=row["reused_measurement"], source_run=row["source_run"],
                              **{m: metrics[m][prompt] for m in METRICS}))
    assert sum(r["reused_measurement"] for r in per_image) == 15
    save_csv("per-prompt-200.csv", per_image)
    save_csv("verification-rounds.csv", per_round)
    summarize(per_image)


def summarize(current):
    from statistics import mean

    historical = jsonl(ROOT / "output/cache-experiments/dpg100-1024-64step/scoring/paired_results_200.jsonl")
    ids = {row["prompt_id"] for row in current}
    assert {r["prompt_id"] for r in historical} == ids and len(historical) == 200
    sources = {}
    for method in ("official", "ml-cache", "a-fixed", "a", "a-quadrants"):
        sources[method] = {
            row["prompt_id"]: dict(seconds=row["methods"][method]["sample_seconds"]
                                   + row["methods"][method]["decode_seconds"],
                                   **row["methods"][method]["scores"])
            for row in historical
        }
    prior_runs = (
        (FIXED / "quality-per-prompt-200.csv", "shortcut-fixed-64-14"),
        (RUN.parent / "dpg200-shortcut-b-period6-ratio15-cap10/per-prompt-200.csv", "shortcut-period6"),
        (RUN.parent / "dpg200-shortcut-b-ratio-11-15-cap6/per-prompt-200.csv", "b-ratio-15-cap6"),
        (CONTROL / "per-prompt-200.csv", "shortcut-warm6-period6-remask0"),
        (RUN.parent / "dpg200-shortcut-warm6-period6-remask10/per-prompt-200.csv", "shortcut-warm6-period6-remask10"),
    )
    for path, method in prior_runs:
        with path.open(encoding="utf-8-sig", newline="") as file:
            rows = [r for r in csv.DictReader(file) if r["method"] == method]
        assert len(rows) == 200 and {r["prompt_id"] for r in rows} == ids
        sources[method] = {
            r["prompt_id"]: dict(seconds=float(r.get("total_seconds", r.get("seconds"))),
                                 **{metric: float(r[metric]) for metric in METRICS})
            for r in rows
        }
    sources[METHOD] = {r["prompt_id"]: r for r in current}
    output = []
    for cohort in ("combined-200", "original-100", "additional-100"):
        selected = sorted(ids) if cohort == "combined-200" else [r["prompt_id"] for r in historical if r["cohort"] == cohort]
        assert len(selected) == (200 if cohort == "combined-200" else 100)
        official_seconds = mean(sources["official"][p]["seconds"] for p in selected)
        for method, records in sources.items():
            measures = {k: mean(records[p][k] for p in selected) for k in ("seconds", *METRICS)}
            output.append(dict(cohort=cohort, method=method, n=len(selected),
                               speedup=official_seconds / measures["seconds"], **measures))
    save_csv("comparison-200.csv", output)
    baseline = sources["shortcut-warm6-period6-remask0"]
    deltas = []
    for metric in ("seconds", *METRICS):
        differences = [r[metric] - baseline[r["prompt_id"]][metric] for r in current]
        deltas.append(dict(metric=metric, verify_minus_zero=mean(differences),
                           higher=sum(d > 1e-8 for d in differences),
                           tie=sum(abs(d) <= 1e-8 for d in differences),
                           lower=sum(d < -1e-8 for d in differences)))
    save_csv("paired-deltas-vs-zero-200.csv", deltas)
    print(json.dumps([r for r in output if r["cohort"] == "combined-200"], indent=2), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    commands.add_parser("prepare", help="Prepare the matched 200-prompt manifest")
    generation = commands.add_parser("generate", help="Generate images for one shard")
    generation.add_argument("shard", type=int, choices=(0, 1))
    commands.add_parser("report", help="Summarize the complete scoring results")
    args = parser.parse_args(argv)
    if args.mode == "prepare":
        prepare()
    elif args.mode == "generate":
        generate(args.shard)
    else:
        report()


if __name__ == "__main__":
    main()
