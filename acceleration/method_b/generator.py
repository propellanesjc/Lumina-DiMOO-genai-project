"""Shortcut sampling with scheduled or confidence-triggered full-model refresh."""

from collections import deque
from dataclasses import dataclass
import math

import torch
from torch.nn import functional as F

from config import SPECIAL_TOKENS
from utils.generation_utils import cosine_schedule, gumbel_max_sample, gumbel_noise


@dataclass(frozen=True)
class ShortcutBOptions:
    steps: int = 64
    cfg_scale: float = 4.0
    temperature: float = 1.0
    low_count: int = 32
    thresholds: tuple[float, ...] | None = None
    fixed_budget: int = 14
    low_ratio: float | None = None
    max_shortcut_steps: int | None = None
    fixed_interval: int | None = None
    fixed_warmup: int = 1
    fixed_remask_ratio: float = 0.0
    teacher_verify: tuple[float, float] | None = None

    def __post_init__(self):
        if self.steps < 1 or self.cfg_scale <= 0 or self.temperature < 0 or self.low_count < 1:
            raise ValueError("Use positive steps, CFG scale and trigger count, and nonnegative temperature.")
        if self.thresholds is None:
            if not 1 <= self.fixed_budget <= self.steps:
                raise ValueError("The fixed full-step budget must be between 1 and the sampling step count.")
            if self.low_ratio is not None:
                raise ValueError("Ratio refresh requires phase confidence thresholds.")
        elif not 1 <= len(self.thresholds) <= self.steps or not all(0 <= value <= 1 for value in self.thresholds):
            raise ValueError("Provide one confidence threshold per phase, each between 0 and 1.")
        if self.low_ratio is not None and not 0 < self.low_ratio <= 1:
            raise ValueError("The low-confidence ratio must be greater than 0 and at most 1.")
        if self.max_shortcut_steps is not None and (self.max_shortcut_steps < 1 or self.low_ratio is None):
            raise ValueError("A Shortcut limit must be positive and use ratio refresh.")
        if self.fixed_interval is not None and (self.fixed_interval < 1 or self.thresholds is not None):
            raise ValueError("A fixed refresh interval must be positive and use fixed mode.")
        if not 1 <= self.fixed_warmup <= self.steps:
            raise ValueError("The fixed warmup must be between one and the sampling step count.")
        if not 0 <= self.fixed_remask_ratio <= 1:
            raise ValueError("The fixed remask ratio must be between 0 and 1.")
        if self.fixed_interval is None and (self.fixed_warmup != 1 or self.fixed_remask_ratio):
            raise ValueError("Fixed warmup and remasking require a fixed refresh interval.")
        if self.teacher_verify is not None:
            probability, ratio = self.teacher_verify
            if self.fixed_interval is None or self.fixed_remask_ratio:
                raise ValueError("Teacher verification requires periodic refresh with zero remasking.")
            if not 0 <= probability <= 1 or not math.isfinite(ratio) or ratio <= 1:
                raise ValueError("Use a teacher probability in [0, 1] and a finite ratio greater than 1.")


@dataclass
class Generation:
    codes: torch.Tensor
    rounds: list[dict]


def _propose(logits, positions, keep, temperature, generator, code_offset):
    choices = gumbel_max_sample(logits, temperature, generator=generator)
    probabilities = logits.softmax(dim=-1).gather(-1, choices.unsqueeze(-1)).squeeze(-1)
    ranking = probabilities.clamp_min(1e-20).log() + temperature * gumbel_noise(
        probabilities, generator=generator
    )
    # A stable ordering preserves the requested count when BF16 scores tie.
    chosen = ranking.argsort(descending=True, stable=True)[:positions.numel() - keep]
    return positions[chosen], choices[chosen] + code_offset, probabilities[chosen]


@torch.inference_mode()
def generate_image_shortcut_b(
    model, shortcut, prompt, unconditional_ids, *, code_start, options, generator, observe_draft=None
):
    """Return VQ codes and one trace entry per round. Thresholds enable adaptive B.

    The fixed-budget path uses the released Shortcut inference schedule and serves
    as a matched baseline and a source of confidence calibration samples.
    """
    if prompt.ndim != 2 or prompt.shape[0] != 1 or unconditional_ids.shape[0] != 1:
        raise ValueError("This sampler expects one conditional and one unconditional sequence.")

    core = model.model
    mask_id = SPECIAL_TOKENS["mask_token"]
    code_offset = SPECIAL_TOKENS["image_token_offset"]
    x = prompt.clone()
    image_positions = torch.where(x[0] == mask_id)[0]
    image_count = image_positions.numel()
    if not image_count:
        raise ValueError("The input must contain a masked image.")

    progress = torch.arange(1, options.steps + 1, device=x.device, dtype=torch.float32) / options.steps
    targets = (cosine_schedule(progress) * image_count).floor().clamp_min(1).long().tolist()
    targets[-1] = 0
    fixed_steps = set()
    if options.thresholds is None:
        if options.fixed_interval is not None:
            fixed_steps.update(range(options.fixed_warmup))
            first_refresh = options.fixed_warmup - 1 + options.fixed_interval
            fixed_steps.update(range(first_refresh, options.steps, options.fixed_interval))
        else:
            fixed_steps.update(round(j * options.steps / options.fixed_budget) for j in range(options.fixed_budget))
    suffix_start = code_start - 2
    position_shift = unconditional_ids.shape[1] - suffix_start
    prompt_positions = torch.arange(suffix_start, device=x.device)
    prompt_features = core.transformer.wte(x[:, :suffix_start])
    head = core.transformer.ff_out
    head_weight = head.weight[code_offset:code_offset + 8192]
    head_bias = head.bias[code_offset:code_offset + 8192] if head.bias is not None else None

    def evaluate_full(state):
        uncond = torch.cat((unconditional_ids, state[:, suffix_start:]), dim=1)
        return core(state, return_final_features=True), core(uncond, return_final_features=True)

    def guided_logits(features, positions):
        cond = F.linear(features[0][0, positions], head_weight, head_bias)
        uncond = F.linear(features[1][0, positions + position_shift], head_weight, head_bias)
        return cond * (1 + options.cfg_scale) - uncond * options.cfg_scale

    def propose(features, positions, keep):
        return _propose(guided_logits(features, positions), positions, keep,
                        options.temperature, generator, code_offset)

    features = None
    verification_checkpoint = None
    verification_drafts = [] if options.teacher_verify is not None else None
    pending = image_positions[:0]
    committed_positions = image_positions[:0]
    interval_draft_tokens = 0
    interval_shortcut_steps = 0
    phase_count = len(options.thresholds) if options.thresholds is not None else 3
    recent_writes = deque() if options.fixed_remask_ratio else None
    rounds = []
    for step, keep in enumerate(targets):
        positions = image_positions[x[0, image_positions] == mask_id]
        masked_before = positions.numel()
        if not masked_before:
            break
        if keep >= masked_before:
            continue

        phase = step * phase_count // options.steps
        reason = "initial" if features is None else "fixed" if step in fixed_steps else None
        if (reason is None and options.max_shortcut_steps is not None
                and interval_shortcut_steps >= options.max_shortcut_steps):
            reason = "shortcut_limit"

        prior_low = pending.numel()
        prior_draft = interval_draft_tokens
        prior_shortcut_steps = interval_shortcut_steps
        draft_tokens = 0
        low_ratio = None
        newly_low = positions[:0]
        repaired = positions[:0]
        repair_pool_tokens = 0
        verification = None
        if reason is None:
            if committed_positions.numel():
                last_tokens = core.transformer.wte(x[:, committed_positions])
                cond_positions = torch.cat((prompt_positions, committed_positions))
                cond_tokens = torch.cat((prompt_features, last_tokens), dim=1)
                ratio = x.new_tensor([masked_before / image_count], dtype=torch.float32)
                with torch.autocast(device_type=x.device.type, dtype=torch.bfloat16):
                    features = (
                        shortcut(features[0], cond_tokens, cond_positions, ratio),
                        shortcut(features[1], last_tokens, committed_positions + position_shift, ratio),
                    )
            rng_state = generator.get_state() if options.thresholds is not None else None
            write_positions, values, probabilities = propose(features, positions, keep)
            draft_tokens = write_positions.numel()
            if observe_draft is not None:
                observe_draft(phase, probabilities)
            if options.thresholds is not None:
                newly_low = write_positions[probabilities < options.thresholds[phase]]
                low_tokens = prior_low + newly_low.numel()
                if options.low_ratio is None:
                    refresh = low_tokens >= options.low_count
                else:
                    low_ratio = low_tokens / (prior_draft + draft_tokens)
                    refresh = low_ratio >= options.low_ratio
                if refresh:
                    reason = "low_confidence"
                    generator.set_state(rng_state)
                else:
                    pending = torch.cat((pending, newly_low))

        if reason in ("low_confidence", "shortcut_limit"):
            repaired = pending
        if recent_writes is not None:
            while recent_writes and recent_writes[0][0] < step - options.fixed_interval:
                recent_writes.popleft()
            if reason == "fixed" and step >= options.fixed_warmup and recent_writes:
                pool = torch.cat([r[1] for r in recent_writes])
                scores = torch.cat([r[2] for r in recent_writes])
                repair_pool_tokens = pool.numel()
                count = int(repair_pool_tokens * options.fixed_remask_ratio)
                if count:
                    repaired = pool[scores.argsort(stable=True)[:count]]
        if repaired.numel():
            x[0, repaired] = mask_id
            positions = torch.cat((positions, repaired)).sort().values
        if reason is not None:
            if verification_drafts:
                verified = torch.cat(verification_drafts)
                logits = guided_logits(evaluate_full(verification_checkpoint), verified).float()
                draft_ids = x[0, verified] - code_offset
                draft_logits = logits.gather(1, draft_ids.unsqueeze(1)).squeeze(1)
                best_logits, best_ids = logits.max(dim=1)
                min_probability, min_ratio = options.teacher_verify
                confident = (best_logits - logits.logsumexp(dim=1)).exp() >= min_probability
                prefers = best_logits - draft_logits >= math.log(min_ratio)
                replace = confident & prefers
                x[0, verified] = torch.where(replace, best_ids, draft_ids) + code_offset
                same, certain, strong, changed = torch.stack((
                    (best_ids == draft_ids).sum(), confident.sum(), prefers.sum(), replace.sum()
                )).tolist()
                verification = dict(checked=verified.numel(), top1_match=same, confident=certain,
                                    prefers_draft_alternative=strong, replaced=changed)
            # Refresh on the accepted image, including any teacher corrections.
            features = evaluate_full(x)
            write_positions, values, probabilities = propose(features, positions, keep)
            pending = pending[:0]
            interval_draft_tokens = 0
            interval_shortcut_steps = 0
        else:
            interval_draft_tokens += draft_tokens
            interval_shortcut_steps += 1

        x[0, write_positions] = values
        if recent_writes is not None:
            recent_writes.append((step, write_positions, probabilities))
        if verification_drafts is not None:
            if reason is None:
                verification_drafts.append(write_positions)
            else:
                verification_checkpoint = x.clone()
                verification_drafts.clear()
        # Includes positions remasked before this full pass, even if their old code is restored.
        committed_positions = write_positions.sort().values
        trace = {
            "step": step + 1, "phase": phase, "full_reason": reason,
            "masked_before": masked_before, "kept_masked": keep,
            "draft_low": newly_low.numel(), "previous_low": prior_low,
            "low_after": pending.numel(), "remasked_positions": repaired.numel(),
            "committed": committed_positions.numel(),
        }
        if options.low_ratio is not None:
            trace.update(
                draft_tokens=draft_tokens, previous_draft_tokens=prior_draft,
                previous_shortcut_steps=prior_shortcut_steps, interval_low_ratio=low_ratio,
            )
        if recent_writes is not None:
            trace["repair_pool_tokens"] = repair_pool_tokens
        if verification is not None:
            trace["teacher_verification"] = verification
        rounds.append(trace)

    codes = x.index_select(1, image_positions)
    if bool((codes < code_offset).any()) or bool((codes >= code_offset + 8192).any()):
        raise RuntimeError("Generation finished without a valid VQ code at every visual position.")
    return Generation(codes, rounds)
