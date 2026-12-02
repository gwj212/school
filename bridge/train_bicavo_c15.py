#!/usr/bin/env python3
"""C1.5: identity-safe bidirectional visibility in optical-density space."""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=("soft", "mid", "fg_only", "token_bce"), required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--manifest-root", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--visibility-checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-train-scenes", type=int, default=40)
    parser.add_argument("--max-val-scenes", type=int, default=30)
    parser.add_argument("--train-views", type=int, default=3)
    parser.add_argument("--render-size", type=int, default=192)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--train-gaussian-head", action="store_true")
    parser.add_argument("--gaussian-lr", type=float, default=2.5e-7)
    parser.add_argument("--foreground-shortfall-weight", type=float, default=0.0)
    parser.add_argument("--hard-view-mining", action="store_true")
    parser.add_argument("--all-view-worst", action="store_true")
    parser.add_argument("--beta-fg", type=float, default=math.log(4.0))
    parser.add_argument("--beta-bg", type=float, default=math.log(2.0))
    parser.add_argument("--seed", type=int, default=20261031)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)

    sys.path[:0] = ["/root/vggt", "/root/mvgen_thesis/bridge"]
    import run_pipeline as rp
    from train_geodiff_vggt_stage1 import (
        GeoDiffBridge, depth_metrics, load_sample, normalized_log_depth,
        run_model, scene_gaussians,
    )
    from train_geodiff_vggt_stage2a import attach_object_masks, attach_teacher, subset_sample
    from train_cavo_c1 import evaluate, render_objective
    from vggt.models.vggt import VGGT
    from vggt.utils.gs_optimizer import ssim
    from vggt.utils.load_fn import load_and_preprocess_images
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    class BiCAVOBridge(GeoDiffBridge):
        def __init__(self, channels, beta_fg, beta_bg):
            super().__init__(channels)
            self.beta_fg = float(beta_fg)
            self.beta_bg = float(beta_bg)
            self.last_log_scale = None

        def reset_visibility_identity(self):
            # Reuse the existing visibility MLP, but make its new meaning an
            # identity-initialized log optical-density scale.
            torch.nn.init.zeros_(self.visibility[-1].weight)
            torch.nn.init.zeros_(self.visibility[-1].bias)

        def apply_visibility(self, prediction):
            if self.visibility_logits is None:
                raise RuntimeError("visibility logits were not produced")
            opacity = prediction["gaussians"]["opacity"].float().clamp(1e-6, 1 - 1e-6)
            b, s, n, channels = opacity.shape
            side_out = int(round(math.sqrt(n)))
            p = self.visibility_logits.shape[-1]
            side = int(round(math.sqrt(p)))
            if side_out * side_out != n or side * side != p or channels != 1:
                raise ValueError(f"bad visibility/opacity shapes: {p=} {tuple(opacity.shape)}")
            direction = torch.tanh(self.visibility_logits.float())
            log_scale = torch.where(
                direction >= 0,
                self.beta_fg * direction,
                self.beta_bg * direction,
            )
            log_scale = F.interpolate(
                log_scale.reshape(b * s, 1, side, side),
                (side_out, side_out), mode="bilinear", align_corners=False,
            ).reshape(b, s, n, 1)
            scale = torch.exp(log_scale)
            optical_depth = -torch.log1p(-opacity)
            adjusted = 1.0 - torch.exp(-optical_depth * scale)
            prediction["gaussians"]["opacity"] = adjusted.to(prediction["gaussians"]["opacity"].dtype)
            self.last_log_scale = log_scale
            return scale

    protocol = json.loads(args.protocol.read_text())
    train_scenes = protocol["train_scenes"][: args.max_train_scenes]
    val_scenes = protocol["validation_scenes"][: args.max_val_scenes]
    train = [load_sample(scene, args.manifest_root / "train", args.cache_root, load_and_preprocess_images) for scene in train_scenes]
    val = [load_sample(scene, args.manifest_root / "validation", args.cache_root, load_and_preprocess_images) for scene in val_scenes]
    for sample in train + val:
        attach_teacher(sample, args.cache_root)
    for sample in train:
        attach_object_masks(sample, args.manifest_root / "train")
    for sample in val:
        attach_object_masks(sample, args.manifest_root / "validation")

    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    bridge = BiCAVOBridge(checkpoint["channels"], args.beta_fg, args.beta_bg)
    bridge.load_state_dict(checkpoint["bridge"])
    if args.visibility_checkpoint is not None:
        visibility_checkpoint = torch.load(args.visibility_checkpoint, map_location="cpu")
        bridge.load_state_dict(visibility_checkpoint["bridge"])
        del visibility_checkpoint
    else:
        bridge.reset_visibility_identity()
    bridge.requires_grad_(False)
    bridge.visibility.requires_grad_(True)
    bridge.cuda()
    model = VGGT.from_pretrained(str(rp.DEFAULT_VGGT_MODEL), enable_gaussian=True)
    if hasattr(model.gaussian_head, "enable_color_head_after_init"):
        model.gaussian_head.enable_color_head_after_init()
    rp.load_reconstruction_checkpoint(model, Path("/root/vggt/ckpts/ckpt.pth"))
    model.load_state_dict(checkpoint["vggt_state"], strict=False)
    model.point_head = None; model.track_head = None
    model.requires_grad_(False).cuda().eval()
    if args.train_gaussian_head:
        model.gaussian_head.requires_grad_(True)
    del checkpoint
    device = torch.device("cuda:0")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16
    helpers = (depth_metrics, normalized_log_depth, run_model, scene_gaussians)

    weights = {
        "soft": {"scale": 0.03, "object": 0.05, "cavo": 0.05, "background": 0.25},
        "mid": {"scale": 0.10, "object": 0.05, "cavo": 0.05, "background": 0.25},
        # Oracle fg x4 improves both full-image and object metrics.  Anchor
        # background scale to identity to protect SSIM and difficult classes.
        "fg_only": {"scale": 0.10, "object": 0.05, "cavo": 0.05, "background": 0.0},
        "token_bce": {"scale": 0.20, "object": 0.05, "cavo": 0.05, "background": 0.25},
    }[args.variant]
    protocol_record = {
        "stage": "C1.5", "variant": args.variant,
        "beta_fg": args.beta_fg, "beta_bg": args.beta_bg,
        "scale_range": [math.exp(-args.beta_bg), math.exp(args.beta_fg)],
        "weights": weights, "train_scenes": train_scenes,
        "validation_scenes": val_scenes,
        "trainable": "existing visibility MLP only; identity-reset output layer",
        "blind_accessed": False,
    }
    (args.output / "protocol.json").write_text(json.dumps(protocol_record, indent=2) + "\n")
    optimizer_groups = [{
        "params": list(bridge.visibility.parameters()), "lr": args.lr,
        "name": "visibility",
    }]
    if args.train_gaussian_head:
        optimizer_groups.append({
            "params": list(model.gaussian_head.parameters()), "lr": args.gaussian_lr,
            "name": "gaussian_head",
        })
    optimizer = torch.optim.AdamW(optimizer_groups, weight_decay=0.01)
    trace = []
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(1, args.epochs + 1):
        random.Random(args.seed + epoch).shuffle(train)
        bridge.train(); model.eval()
        for index, full_sample in enumerate(train):
            generated = list(range(1, 8))
            offset = (index + epoch * 3) % len(generated)
            rotated = generated[offset:] + generated[:offset]
            selected_view_index = None
            if args.all_view_worst:
                diagnostic_sample = subset_sample(full_sample, list(range(8)))
                with torch.inference_mode():
                    diagnostic_prediction, _ = run_model(
                        model, bridge, diagnostic_sample, device, dtype, True
                    )
                    diagnostic = render_objective(
                        diagnostic_prediction, diagnostic_sample["gt"].to(device),
                        diagnostic_sample["object_mask"], diagnostic_sample["valid"],
                        list(range(1, 8)), pose_encoding_to_extri_intri, ssim,
                        args.render_size, scene_gaussians, True,
                    )
                candidates = diagnostic["rows"]
                def failure_margin(row):
                    fg = row.get("foreground_causal_rgb_contribution", 1.0) / 0.05
                    dominance = row.get("foreground_alpha_dominance", 1.0) / 0.30
                    return min(fg, dominance)
                selected_view_index = (
                    min(candidates, key=failure_margin)["slot"] if candidates else rotated[0]
                )
                del diagnostic_prediction, diagnostic, diagnostic_sample
                torch.cuda.empty_cache()
                indices = [0, selected_view_index]
            else:
                indices = [0] + rotated[: args.train_views - 1]
            sample = subset_sample(full_sample, indices)
            target_slot = 1 if args.all_view_worst else 1 + (index % (len(indices) - 1))
            optimizer.zero_grad(set_to_none=True)
            prediction, scale = run_model(model, bridge, sample, device, dtype, True)
            objective_slots = (
                list(range(len(indices)))
                if args.hard_view_mining and not args.all_view_worst
                else [0, target_slot]
            )
            objectives = render_objective(
                prediction, sample["gt"].to(device), sample["object_mask"], sample["valid"],
                objective_slots, pose_encoding_to_extri_intri, ssim, args.render_size,
                scene_gaussians, True,
            )
            log_scale = bridge.last_log_scale
            b, s, n, _ = log_scale.shape
            side = int(round(math.sqrt(n)))
            object_target = F.interpolate(
                sample["object_mask"][:, None].float().to(device),
                (side, side), mode="nearest",
            ).reshape(1, s, n, 1)
            valid_target = F.interpolate(
                sample["valid"][:, None].float().to(device),
                (side, side), mode="nearest",
            ).reshape(1, s, n, 1) > 0.5
            background_target = 0.0 if args.variant == "fg_only" else -args.beta_bg
            target_log_scale = torch.where(
                object_target > 0.5,
                log_scale.new_tensor(args.beta_fg),
                log_scale.new_tensor(background_target),
            )
            foreground_valid = valid_target & (object_target > 0.5)
            background_valid = valid_target & (object_target <= 0.5)
            if args.variant == "token_bce":
                logits = bridge.visibility_logits
                patch_side = int(round(math.sqrt(logits.shape[-1])))
                object_patch = F.interpolate(
                    sample["object_mask"][:, None].float().to(device),
                    (patch_side, patch_side), mode="nearest",
                ).reshape(1, s, -1)
                valid_patch = F.interpolate(
                    sample["valid"][:, None].float().to(device),
                    (patch_side, patch_side), mode="nearest",
                ).reshape(1, s, -1) > 0.5
                foreground_patch = valid_patch & (object_patch > 0.5)
                background_patch = valid_patch & (object_patch <= 0.5)
                foreground_scale_loss = (
                    F.binary_cross_entropy_with_logits(
                        logits[foreground_patch], torch.ones_like(logits[foreground_patch]),
                    )
                    if bool(foreground_patch.any())
                    else logits.sum() * 0.0
                )
                background_scale_loss = F.binary_cross_entropy_with_logits(
                    logits[background_patch], torch.zeros_like(logits[background_patch]),
                )
            else:
                foreground_scale_loss = (
                    F.smooth_l1_loss(
                        log_scale[foreground_valid], target_log_scale[foreground_valid], beta=0.1,
                    )
                    if bool(foreground_valid.any())
                    else log_scale.sum() * 0.0
                )
                background_scale_loss = (
                    F.smooth_l1_loss(
                        log_scale[background_valid], target_log_scale[background_valid], beta=0.1,
                    )
                    if bool(background_valid.any())
                    else log_scale.sum() * 0.0
                )
            # Object pixels are a small minority; equal class weighting avoids
            # the trivial all-background suppression solution.
            scale_loss = 0.5 * (foreground_scale_loss + background_scale_loss)
            cavo_loss = (
                objectives["foreground_shortfall"]
                + objectives["dominance_shortfall"]
                + weights["background"] * objectives["background_excess"]
            )
            hard_foreground_shortfall = objectives["foreground_shortfall"]
            if args.hard_view_mining and objectives["foreground_shortfalls_per_view"]:
                target_shortfalls = [
                    value for slot, value in zip(
                        objectives["counterfactual_slots"],
                        objectives["foreground_shortfalls_per_view"],
                    ) if slot != 0
                ]
                if target_shortfalls:
                    hard_foreground_shortfall = torch.stack(target_shortfalls).max()
            loss = (
                objectives["render"]
                + weights["object"] * objectives["object_rgb"]
                + weights["cavo"] * cavo_loss
                + weights["scale"] * scale_loss
                + args.foreground_shortfall_weight * hard_foreground_shortfall
            )
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError(
                    f"non-finite loss before backward: scene={sample['scene']} "
                    f"render={float(objectives['render'])} object={float(objectives['object_rgb'])} "
                    f"cavo={float(cavo_loss)} scale={float(scale_loss)}"
                )
            loss.backward()
            nonfinite = {}
            gradient_parameters = list(bridge.visibility.named_parameters())
            if args.train_gaussian_head:
                gradient_parameters += [
                    (f"gaussian_head.{name}", parameter)
                    for name, parameter in model.gaussian_head.named_parameters()
                ]
            for name, parameter in gradient_parameters:
                if parameter.grad is None:
                    continue
                bad = int((~torch.isfinite(parameter.grad)).sum())
                if bad:
                    nonfinite[name] = bad
                    parameter.grad.nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)
            grad_norm = float(torch.nn.utils.clip_grad_norm_(bridge.visibility.parameters(), 1.0))
            gaussian_grad_norm = None
            if args.train_gaussian_head:
                gaussian_grad_norm = float(torch.nn.utils.clip_grad_norm_(model.gaussian_head.parameters(), 1.0))
            optimizer.step()
            row = {
                "epoch": epoch, "index": index, "scene": sample["scene"],
                "target_slot": target_slot,
                "selected_view_index": selected_view_index,
                "loss": float(loss), "render_loss": float(objectives["render"]),
                "object_rgb_loss": float(objectives["object_rgb"]),
                "cavo_loss": float(cavo_loss), "scale_loss": float(scale_loss),
                "hard_foreground_shortfall": float(hard_foreground_shortfall),
                "foreground_scale_loss": float(foreground_scale_loss),
                "background_scale_loss": float(background_scale_loss),
                "scale_mean": float(scale.mean()), "scale_min": float(scale.min()),
                "scale_max": float(scale.max()), "grad_norm": grad_norm,
                "gaussian_grad_norm": gaussian_grad_norm,
                "nonfinite_gradients": nonfinite,
            }
            trace.append(row)
            print("TRAIN " + json.dumps(row), flush=True)
            del prediction, scale, loss
            torch.cuda.empty_cache()

    validation = evaluate(
        model, bridge, val, device, dtype, pose_encoding_to_extri_intri,
        ssim, args.render_size, helpers,
    )
    (args.output / "validation_final.json").write_text(json.dumps(validation, indent=2) + "\n")
    (args.output / "train_trace.json").write_text(json.dumps(trace, indent=2) + "\n")
    torch.save({
        "stage": "C1.5", "variant": args.variant,
        "beta_fg": args.beta_fg, "beta_bg": args.beta_bg,
        "bridge": bridge.state_dict(), "protocol": protocol_record,
        "vggt_state": (
            {name: value.detach().cpu() for name, value in model.gaussian_head.state_dict().items()}
            if args.train_gaussian_head else None
        ),
        "validation_metrics": validation["metrics"],
    }, args.output / "final.pt")
    summary = {
        "stage": "C1.5", "variant": args.variant, "weights": weights,
        "beta_fg": args.beta_fg, "beta_bg": args.beta_bg,
        "train_gaussian_head": args.train_gaussian_head,
        "gaussian_lr": args.gaussian_lr,
        "foreground_shortfall_weight": args.foreground_shortfall_weight,
        "hard_view_mining": args.hard_view_mining,
        "all_view_worst": args.all_view_worst,
        "validation_metrics": validation["metrics"],
        "training_seconds": time.perf_counter() - started,
        "peak_gpu_gib": torch.cuda.max_memory_allocated(device) / (1024 ** 3),
        "nonfinite_steps": sum(
            bool(row["nonfinite_gradients"]) or not math.isfinite(row["loss"])
            for row in trace
        ),
        "blind_accessed": False,
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("FINAL_SUMMARY " + json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
