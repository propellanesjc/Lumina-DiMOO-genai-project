"""Run Lumina-DiMOO Scheme B or its matched fixed-budget Shortcut baseline."""

import argparse
from datetime import datetime
import json
from pathlib import Path
import re
import sys
from time import perf_counter

import torch
from diffusers import VQModel
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from config import SPECIAL_TOKENS
from acceleration.method_b.generator import ShortcutBOptions, generate_image_shortcut_b
from model import LLaDAForMultiModalGeneration
from acceleration.method_b.shortcut import load_dimoo_shortcut
from utils.image_utils import add_break_line, calculate_vq_params, decode_vq_to_image
from utils.prompt_utils import create_prompt_templates, generate_text_to_image_prompt


DEFAULT_CALIBRATION = ROOT / "output/scheme-b/shortcut-b-calibration/calibration.json"


def read_args(argv=None, *, default_mode="verify-rebuild"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("verify-rebuild", "fixed", "b", "calibrate"), default=default_mode)
    prompts = parser.add_mutually_exclusive_group(required=True)
    prompts.add_argument("--prompt")
    prompts.add_argument("--prompt-id", nargs="+")
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/benchmarks/dpg-bench/prompts.jsonl")
    parser.add_argument("--checkpoint", type=Path, default=ROOT.parent / "models/Lumina-DiMOO")
    parser.add_argument("--shortcut", type=Path, default=ROOT.parent / "models/DiMOO-Shortcut/dimoo-shortcut.pth")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--timesteps", type=int, default=64)
    parser.add_argument("--cfg", type=float, default=4)
    parser.add_argument("--temperature", type=float, default=1)
    parser.add_argument("--seed", type=int, default=65513)
    parser.add_argument("--low-count", type=int, default=32)
    parser.add_argument("--low-ratio", type=float,
                        help="Low-confidence share of Shortcut writes since the last full model call, from 0 to 1.")
    parser.add_argument("--max-shortcut-steps", type=int,
                        help="Maximum consecutive Shortcut steps before a full model call.")
    parser.add_argument("--fixed-budget", type=int)
    parser.add_argument("--fixed-interval", type=int,
                        help="Use a full model call every N rounds, starting at round one, in fixed mode.")
    parser.add_argument("--fixed-warmup", type=int,
                        help="Run the full model for the first N rounds before periodic refresh.")
    parser.add_argument("--fixed-remask-ratio", type=float, default=0.0,
                        help="Remask the lowest-confidence fraction of recent writes before periodic refresh.")
    parser.add_argument("--quantile", type=float, default=0.1)
    confidence = parser.add_mutually_exclusive_group()
    confidence.add_argument("--thresholds", type=float, nargs="+", metavar="PROBABILITY")
    confidence.add_argument("--calibration", type=Path)
    parser.add_argument("--teacher-probability", type=float)
    parser.add_argument("--teacher-ratio", type=float)
    args = parser.parse_args(argv)

    verifying = args.mode == "verify-rebuild"
    if args.fixed_budget is None:
        args.fixed_budget = min(14, args.timesteps) if verifying else 14
    if args.fixed_warmup is None:
        args.fixed_warmup = 6 if verifying else 1
    if verifying:
        args.fixed_interval = 6 if args.fixed_interval is None else args.fixed_interval
        args.teacher_probability = 0.2 if args.teacher_probability is None else args.teacher_probability
        args.teacher_ratio = 4.0 if args.teacher_ratio is None else args.teacher_ratio
    elif args.teacher_probability is not None or args.teacher_ratio is not None:
        parser.error("Teacher thresholds apply to --mode verify-rebuild.")

    if args.height <= 0 or args.width <= 0 or args.height % 16 or args.width % 16:
        parser.error("Height and width must be positive multiples of 16.")
    if not 0 < args.quantile < 1:
        parser.error("--quantile must be between 0 and 1.")
    if args.fixed_interval is not None and (args.fixed_interval < 1 or args.mode not in ("fixed", "verify-rebuild")):
        parser.error("--fixed-interval must be positive and applies to fixed or verify-rebuild mode.")
    if not 1 <= args.fixed_warmup <= args.timesteps:
        parser.error("--fixed-warmup must be between one and --timesteps.")
    if not 0 <= args.fixed_remask_ratio <= 1:
        parser.error("--fixed-remask-ratio must be between 0 and 1.")
    if args.fixed_interval is None and (args.fixed_warmup != 1 or args.fixed_remask_ratio):
        parser.error("Fixed warmup and remasking require --fixed-interval.")
    if args.mode != "b" and (args.low_ratio is not None or args.max_shortcut_steps is not None):
        parser.error("Ratio refresh options apply only to --mode b.")
    if args.low_ratio is not None and not 0 < args.low_ratio <= 1:
        parser.error("--low-ratio must be greater than 0 and at most 1.")
    if args.max_shortcut_steps is not None and (args.max_shortcut_steps < 1 or args.low_ratio is None):
        parser.error("--max-shortcut-steps must be positive and requires --low-ratio.")
    if args.mode == "b" and args.thresholds is None:
        args.calibration = args.calibration or DEFAULT_CALIBRATION
        if not args.calibration.is_file():
            parser.error(f"Supply --thresholds, or generate a calibration file at {args.calibration}.")
        args.thresholds = json.loads(args.calibration.read_text())["thresholds"]
    elif args.mode != "b" and (args.thresholds is not None or args.calibration is not None):
        parser.error("Confidence thresholds apply only to --mode b.")
    return args


def load_prompts(args):
    if args.prompt is not None:
        return [("custom", args.prompt)]
    with args.manifest.open() as stream:
        by_id = {row["id"]: row["prompt"] for row in map(json.loads, stream)}
    return [(prompt_id, by_id[prompt_id]) for prompt_id in dict.fromkeys(args.prompt_id)]


def main(argv=None, *, default_mode="verify-rebuild"):
    args = read_args(argv, default_mode=default_mode)
    prompts = load_prompts(args)
    options = ShortcutBOptions(
        steps=args.timesteps, cfg_scale=args.cfg, temperature=args.temperature,
        low_count=args.low_count, thresholds=tuple(args.thresholds) if args.thresholds is not None else None,
        fixed_budget=args.fixed_budget, low_ratio=args.low_ratio, max_shortcut_steps=args.max_shortcut_steps,
        fixed_interval=args.fixed_interval,
        fixed_warmup=args.fixed_warmup, fixed_remask_ratio=args.fixed_remask_ratio,
        teacher_verify=(args.teacher_probability, args.teacher_ratio) if args.mode == "verify-rebuild" else None,
    )
    output_dir = args.output_dir or (
        ROOT / "output" / "scheme-b" / f"shortcut-{args.mode}-{datetime.now():%Y%m%d-%H%M%S-%f}"
    )
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "config.json").write_text(json.dumps(vars(args), default=str, indent=2) + "\n")

    method = {"b": "b-shortcut", "verify-rebuild": "shortcut-teacher-verify-rebuild"}.get(
        args.mode, "shortcut-fixed"
    )
    device = torch.device("cuda:0")
    checkpoint = str(args.checkpoint)
    print(f"Loading Lumina-DiMOO on {torch.cuda.get_device_name(device)}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, trust_remote_code=True, local_files_only=True)
    model = LLaDAForMultiModalGeneration.from_pretrained(
        checkpoint, torch_dtype=torch.bfloat16, device_map={"": "cuda:0"}, local_files_only=True,
    ).eval()
    shortcut = load_dimoo_shortcut(model.model.config, args.shortcut, device)
    phase_samples = [[], [], []]

    def observe_draft(phase, probabilities):
        phase_samples[phase].append(probabilities.float().cpu())

    calibrating = args.mode == "calibrate"
    if not calibrating:
        vae = VQModel.from_pretrained(
            checkpoint, subfolder="vqvae", local_files_only=True
        ).to(device).eval()

    _, _, rows, cols = calculate_vq_params(args.height, args.width)
    tokens = SPECIAL_TOKENS
    grid = add_break_line([tokens["mask_token"]] * (rows * cols), rows, cols, tokens["newline_token"])
    suffix = [tokens["answer_start"], tokens["boi"], *grid, tokens["eoi"], tokens["answer_end"]]
    templates = create_prompt_templates()

    with (output_dir / "metrics.jsonl").open("w", buffering=1) as output:
        for prompt_id, prompt in prompts:
            conditional, unconditional = generate_text_to_image_prompt(prompt, templates)
            prefix = tokenizer(conditional)["input_ids"]
            ids = torch.tensor([prefix + suffix], device=device)
            uncond_ids = torch.tensor([tokenizer(unconditional)["input_ids"]], device=device)
            generator = torch.Generator(device=device).manual_seed(args.seed)
            torch.cuda.synchronize(device)
            started = perf_counter()
            result = generate_image_shortcut_b(
                model, shortcut, ids, uncond_ids, code_start=len(prefix) + 2,
                options=options, generator=generator, observe_draft=observe_draft if calibrating else None,
            )
            torch.cuda.synchronize(device)
            seconds = perf_counter() - started
            record = {
                "method": method,
                "prompt_id": prompt_id, "seed": args.seed, "sample_seconds": seconds,
                "full_steps": sum(row["full_reason"] is not None for row in result.rounds),
                "shortcut_steps": sum(row["full_reason"] is None for row in result.rounds),
                "triggered_steps": sum(row["full_reason"] in ("low_confidence", "shortcut_limit")
                                       for row in result.rounds),
                "remasked_positions": sum(row["remasked_positions"] for row in result.rounds),
                "rounds": result.rounds,
            }
            if not calibrating:
                decode_start = perf_counter()
                with torch.inference_mode():
                    image = decode_vq_to_image(
                        result.codes, "", vae_ckpt=checkpoint, image_height=args.height,
                        image_width=args.width, vqvae=vae,
                    )
                torch.cuda.synchronize(device)
                record["decode_seconds"] = perf_counter() - decode_start
                record["total_seconds"] = seconds + record["decode_seconds"]
                name = re.sub(r"[^a-zA-Z0-9_.-]", "_", prompt_id)
                filename = f"{name}__{record['method']}.png"
                image.save(output_dir / filename)
                record["image"] = filename
            output.write(json.dumps(record) + "\n")
            print(
                f"{prompt_id}  {seconds:.2f}s  full={record['full_steps']}  "
                f"shortcut={record['shortcut_steps']}  remasked={record['remasked_positions']}",
                flush=True,
            )

    if calibrating:
        if any(not group for group in phase_samples):
            raise ValueError("Calibration needs at least one Shortcut step in each third of the schedule.")
        samples = [torch.cat(group) for group in phase_samples]
        calibration = {
            "thresholds": [float(data.quantile(args.quantile)) for data in samples],
            "sample_counts": [data.numel() for data in samples],
            "quantile": args.quantile, "fixed_budget": args.fixed_budget,
            "height": args.height, "width": args.width, "timesteps": args.timesteps,
            "cfg": args.cfg, "temperature": args.temperature, "seed": args.seed,
            "prompt_ids": [prompt_id for prompt_id, _ in prompts],
        }
        (output_dir / "calibration.json").write_text(json.dumps(calibration, indent=2) + "\n")
        print(f"Calibration thresholds: {calibration['thresholds']}", flush=True)
    print(f"Results: {output_dir}", flush=True)


if __name__ == "__main__":
    main()
