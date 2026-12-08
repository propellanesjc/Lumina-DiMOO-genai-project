"""Resident-model runner for the matched 1024px Shortcut benchmarks."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


class Runner:
    def __init__(self, plan):
        import torch
        from diffusers import VQModel
        from transformers import AutoTokenizer
        from config import SPECIAL_TOKENS as tokens
        from model import LLaDAForMultiModalGeneration
        from acceleration.method_b.shortcut import load_dimoo_shortcut
        from utils.image_utils import add_break_line, decode_vq_to_image
        from utils.prompt_utils import create_prompt_templates, generate_text_to_image_prompt

        self.torch = torch
        self.device = torch.device("cuda:0")
        self.checkpoint = str(ROOT.parent / "models/Lumina-DiMOO")
        self.tokenizer = AutoTokenizer.from_pretrained(self.checkpoint, trust_remote_code=True, local_files_only=True)
        self.model = LLaDAForMultiModalGeneration.from_pretrained(
            self.checkpoint, torch_dtype=torch.bfloat16, device_map={"": "cuda:0"}, local_files_only=True
        ).eval()
        self.shortcut = load_dimoo_shortcut(self.model.model.config,
                                          ROOT.parent / "models/DiMOO-Shortcut/dimoo-shortcut.pth", self.device)
        self.templates = create_prompt_templates()
        grid = add_break_line([tokens["mask_token"]] * 4096, 64, 64, tokens["newline_token"])
        self.suffix = [tokens["answer_start"], tokens["boi"], *grid, tokens["eoi"], tokens["answer_end"]]
        self.make_prompt = generate_text_to_image_prompt
        self.decode_fn = decode_vq_to_image
        self.vae_class = VQModel
        self.vae = None
        self.seed = plan["generation_seed"]
        with (ROOT / plan["prompt_manifest"]).open(encoding="utf-8") as manifest:
            self.rows = {
                row["id"]: (index, row["prompt"])
                for index, row in enumerate(map(json.loads, manifest), 1)
            }

    def inputs(self, prompt_id):
        _, prompt = self.rows[prompt_id]
        cond, uncond = self.make_prompt(prompt, self.templates)
        prefix = self.tokenizer(cond)["input_ids"]
        return (self.torch.tensor([prefix + self.suffix], device=self.device),
                self.torch.tensor([self.tokenizer(uncond)["input_ids"]], device=self.device), len(prefix) + 2)

    def sample(self, inputs, options):
        from acceleration.method_b.generator import generate_image_shortcut_b
        x, u, code_start = inputs
        rng = self.torch.Generator(device=self.device).manual_seed(self.seed)
        return generate_image_shortcut_b(self.model, self.shortcut, x, u, code_start=code_start,
                                         options=options, generator=rng)

    def sync(self):
        self.torch.cuda.synchronize(self.device)

    def decode(self, codes):
        if self.vae is None:
            self.vae = self.vae_class.from_pretrained(
                self.checkpoint, subfolder="vqvae", local_files_only=True
            ).to(self.device).eval()
        with self.torch.inference_mode():
            return self.decode_fn(codes, "", vae_ckpt=self.checkpoint, image_height=1024,
                                  image_width=1024, vqvae=self.vae)
