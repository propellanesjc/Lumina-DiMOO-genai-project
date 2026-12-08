"""Run Lumina-DiMOO with diagonal attention-probe refresh."""

import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile
from time import perf_counter

import torch
from diffusers import VQModel
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from acceleration.method_a.cache_forward import DiagonalProbeCache
from config import SPECIAL_TOKENS
from generators.image_generation_generator import generate_image
from model import LLaDAForMultiModalGeneration
from model.modeling_llada import LLaDALlamaBlock
from utils.generation_utils import setup_seed
from utils.image_utils import add_break_line, calculate_vq_params, decode_vq_to_image
from utils.prompt_utils import create_prompt_templates, generate_text_to_image_prompt

IMAGE_METHOD = "04_a-attention-probe-refresh"
DEFAULT_PROMPT = (
    'A striking photograph of a glass of orange juice on a wooden kitchen table, '
    'capturing a playful moment. The orange juice splashes out of the glass and forms '
    'the word "Smile" in a whimsical, swirling script just above the glass. The '
    'background is softly blurred, revealing a cozy, homely kitchen with warm lighting '
    'and a sense of comfort.'
)


def read_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=ROOT.parent / "models" / "Lumina-DiMOO")
    parser.add_argument("--output-dir", type=Path, help="Run directory or parent for interactive runs")
    parser.add_argument("--images-dir", type=Path, help="Shared directory for named PNGs")
    parser.add_argument("--per-prompt-images", action="store_true", help="Group batch PNGs in one directory per prompt")
    parser.add_argument("--select-prompt", action="append", help="Run this prompt ID from the manifest")
    prompts = parser.add_mutually_exclusive_group()
    prompts.add_argument("--prompt")
    prompts.add_argument("--interactive", action="store_true", help="Generate from typed prompts with a resident model")
    prompts.add_argument("--prompts", type=Path, help="JSONL with id, prompt, and optional seed")
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--timesteps", type=int, default=64)
    parser.add_argument("--cfg", type=float, default=4.0)
    parser.add_argument("--seed", type=int, default=65513)
    parser.add_argument("--warmup", type=int, help="Warmup runs using the first prompt")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--split-layer", type=int, default=16, help="Number of shallow layers in A")
    parser.add_argument("--probes", type=int, default=4)
    parser.add_argument("--probe-threshold", type=float, default=0.95)
    parser.add_argument("--profile-control", action="store_true", help="Add CUDA events for cache-control timing")
    args = parser.parse_args(argv)
    if args.interactive and (args.images_dir is not None or args.select_prompt):
        parser.error("Interactive mode creates an images directory per prompt. Use --output-dir for its parent.")
    args.methods = ["a"]
    if args.warmup is None:
        args.warmup = 0 if args.interactive else 1
    if any(x <= 0 or x % 16 for x in (args.height, args.width)):
        parser.error("Use positive image sizes divisible by 16")
    if min(args.timesteps, args.repeats, args.probes) < 1 or args.warmup < 0:
        parser.error("Use positive steps, repeats and probe counts, and a nonnegative warmup")
    if args.cfg <= 0:
        parser.error("Use positive CFG for the cond/uncond comparison")
    if not -1 <= args.probe_threshold <= 1:
        parser.error("Use a probe cosine threshold in [-1, 1]")
    args.checkpoint = args.checkpoint.expanduser().resolve()
    if args.prompts:
        args.prompts = args.prompts.expanduser().resolve()
    elif args.prompt is None and not args.interactive:
        args.prompt = DEFAULT_PROMPT
    if args.output_dir is None:
        runs_dir = ROOT / "output" / "cache-experiments" / "method-a"
        subdir = "interactive" if args.interactive else datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        args.output_dir = runs_dir / subdir
    args.output_dir = args.output_dir.expanduser().resolve()
    if args.images_dir is not None:
        args.images_dir = args.images_dir.expanduser().resolve()
    elif not args.interactive:
        args.images_dir = args.output_dir / "images"
    args.mask_token = SPECIAL_TOKENS["mask_token"]
    return args


def read_prompts(args):
    if args.prompts is None:
        yield {"id": "prompt-0", "prompt": args.prompt, "seed": args.seed}
        return
    ids = set()
    with args.prompts.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            prompt_id = str(row.get("id", line_number))
            if prompt_id in ids or not isinstance(row.get("prompt"), str) or not row["prompt"].strip():
                raise ValueError(f"Expected unique id and a nonempty prompt on line {line_number}")
            ids.add(prompt_id)
            yield {"id": prompt_id, "prompt": row["prompt"], "seed": int(row.get("seed", args.seed))}


@torch.no_grad()
def main(argv=None):
    args = read_args(argv)
    prompts = [] if args.interactive else list(read_prompts(args))
    for index, row in enumerate(prompts, 1):
        slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", row["id"]).strip("-_")[:60] or "prompt"
        row["file_prefix"] = f"{index:02d}_{slug}"
    if args.select_prompt:
        requested = set(args.select_prompt)
        missing = requested - {row["id"] for row in prompts}
        if missing:
            raise SystemExit(f"Prompt IDs to check in the manifest: {', '.join(sorted(missing))}")
        prompts = [row for row in prompts if row["id"] in requested]
    if not args.interactive and not prompts:
        raise SystemExit("Provide at least one prompt.")
    if not torch.cuda.is_available():
        raise SystemExit("One CUDA GPU is required.")
    print(f"Loading {args.checkpoint} on {torch.cuda.get_device_name(0)}", flush=True)
    checkpoint = str(args.checkpoint)
    model = LLaDAForMultiModalGeneration.from_pretrained(
        checkpoint, torch_dtype=torch.bfloat16, device_map={"": "cuda:0"},
        local_files_only=True,
    ).eval()
    core = model.model
    blocks = core.transformer.blocks
    if core.config.input_emb_norm or any(not isinstance(block, LLaDALlamaBlock) for block in blocks):
        raise SystemExit("Use the supported Lumina-DiMOO Llama block checkpoint.")
    if not 1 <= args.split_layer < len(blocks):
        raise SystemExit(f"Choose --split-layer between 1 and {len(blocks) - 1}.")
    vae = VQModel.from_pretrained(checkpoint, subfolder="vqvae", local_files_only=True).to("cuda:0").eval()
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, trust_remote_code=True, local_files_only=True)
    seq_len, newline_every, rows, cols = calculate_vq_params(args.height, args.width)
    tokens = SPECIAL_TOKENS
    grid = add_break_line([args.mask_token] * seq_len, rows, cols, tokens["newline_token"])
    suffix = [tokens["answer_start"], tokens["boi"], *grid, tokens["eoi"], tokens["answer_end"]]
    templates = create_prompt_templates()

    def run(row, repeat, output_dir, images_dir, stored_images, warmup=False):
        model.empty_cache()
        torch.cuda.empty_cache()
        cond, uncond = generate_text_to_image_prompt(row["prompt"], templates)
        cond_ids = tokenizer(cond)["input_ids"]
        input_ids = torch.tensor([cond_ids + suffix], device="cuda:0")
        uncond_ids = torch.tensor([tokenizer(uncond)["input_ids"]], device="cuda:0")
        setup_seed(row["seed"])
        prototype = DiagonalProbeCache(model, args, profile_control=args.profile_control and not warmup)

        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = perf_counter()
        codes = generate_image(
            prototype, input_ids, seq_len=seq_len, newline_every=newline_every,
            timesteps=args.timesteps, cfg_scale=args.cfg, uncon_ids=uncond_ids,
            code_start=len(cond_ids) + 2,
        )
        torch.cuda.synchronize()
        sample_seconds = perf_counter() - t0
        sample_peak = torch.cuda.max_memory_allocated()
        control_ms = prototype.control_ms()

        t0 = perf_counter()
        image = decode_vq_to_image(
            codes, "", vae_ckpt=checkpoint, image_height=args.height, image_width=args.width, vqvae=vae,
        )
        torch.cuda.synchronize()
        decode_seconds = perf_counter() - t0
        total_peak = torch.cuda.max_memory_allocated()
        peak_reserved = torch.cuda.max_memory_reserved()

        if warmup:
            return None
        image_hash = hashlib.sha256(image.tobytes()).hexdigest()
        image_key = (image.size, image_hash)
        repeat_suffix = f"__repeat-{repeat:02d}" if repeat > 1 else ""
        prefix = f"{row['file_prefix']}__" if row["file_prefix"] else ""
        if args.per_prompt_images and not args.interactive:
            images_dir = images_dir / row["file_prefix"]
            images_dir.mkdir(parents=True, exist_ok=True)
            prefix = ""
        path = images_dir / f"{prefix}{IMAGE_METHOD}{repeat_suffix}.png"
        saved_path = stored_images.get(image_key)
        if saved_path is None:
            with tempfile.NamedTemporaryFile(dir=images_dir, suffix=".png") as pending:
                image.save(pending, format="PNG")
                pending.flush()
                os.chmod(pending.name, 0o644)
                os.link(pending.name, path)
            stored_images[image_key] = path
        elif (args.interactive or args.per_prompt_images) and repeat == 1:
            os.link(saved_path, path)
        else:
            path = saved_path
        relative_path = os.path.relpath(path, output_dir)
        token_hash = hashlib.sha256(codes.cpu().contiguous().numpy().tobytes()).hexdigest()
        stats = prototype.steps
        actual_rows = sum(sum(s["rows"]) + s.get("discarded_rows", 0) for s in stats)
        dense_rows = sum(s["length"] * len(blocks) for s in stats)

        return {
            "method": "a", "prompt_id": row["id"], "seed": row["seed"], "repeat": repeat,
            "sample_seconds": sample_seconds, "decode_seconds": decode_seconds,
            "sample_peak_allocated_mib": sample_peak / 2**20,
            "total_peak_allocated_mib": total_peak / 2**20,
            "total_peak_reserved_mib": peak_reserved / 2**20,
            "control_ms_profiled": control_ms,
            "recomputed_query_rows": actual_rows, "dense_query_rows": dense_rows,
            "image": str(relative_path), "token_sha256": token_hash, "passes": stats,
        }

    def generate(rows, output_dir, images_dir, prompt_text):
        output_dir.mkdir(parents=True, exist_ok=False)
        images_dir.mkdir(parents=True, exist_ok=True)
        stored_images = {}
        metadata = {
            **vars(args), "prompt": prompt_text, "output_dir": output_dir,
            "images_dir": images_dir, "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(0), "sequence_image_tokens": seq_len,
        }
        (output_dir / "config.json").write_text(
            json.dumps(metadata, indent=2, default=str, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(f"EXPERIMENT_OUTPUT={output_dir}", flush=True)

        for index in range(args.warmup):
            print(f"WARMUP method=a run={index + 1}", flush=True)
            run(rows[0], index, output_dir, images_dir, stored_images, warmup=True)

        with (output_dir / "metrics.jsonl").open("w", encoding="utf-8") as metrics:
            for row in rows:
                for repeat in range(args.repeats):
                    print(f"RUN method=a prompt={row['id']} repeat={repeat + 1}", flush=True)
                    result = run(row, repeat + 1, output_dir, images_dir, stored_images)
                    metrics.write(json.dumps(result) + "\n")
                    metrics.flush()
                    print(
                        f"RESULT method=a sample={result['sample_seconds']:.3f}s "
                        f"decode={result['decode_seconds']:.3f}s "
                        f"peak={result['total_peak_allocated_mib']:.0f}MiB",
                        flush=True,
                    )
        model.empty_cache()


    if not args.interactive:
        generate(prompts, args.output_dir, args.images_dir, args.prompt)
        return

    print(
        f"Ready. {args.width}x{args.height}, {args.timesteps} steps. "
        f"Images will be saved under {args.output_dir}. Type :quit to exit.",
        flush=True,
    )
    while True:
        try:
            prompt = input("\nprompt> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if prompt == ":quit":
            return
        if not prompt:
            continue

        slug = re.sub(r"[^\w-]+", "-", prompt).strip("-_")[:40] or "prompt"
        job_id = f"{datetime.now():%Y%m%d-%H%M%S-%f}_{slug}"
        output_dir = args.output_dir / job_id
        row = {"id": job_id, "file_prefix": "", "prompt": prompt, "seed": args.seed}
        generate([row], output_dir, output_dir / "images", prompt)
        print(f"Saved image to {output_dir / 'images'}", flush=True)


if __name__ == "__main__":
    main()
