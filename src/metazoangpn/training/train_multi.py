"""Train one Axial model on several clade panels (variable N, per-sample D)."""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

from metazoangpn.config.paths import PROJECT_ROOT
from metazoangpn.data.panels import (
    GAP,
    MultiPanelDataset,
    collate_panels,
    load_panel_manifest,
    make_panel_sampler,
)
from metazoangpn.models.axial import AxialMSA, VOCAB
from metazoangpn.training.mask import make_masks


def species_dropout(tokens: torch.Tensor, p: float) -> torch.Tensor:
    """Drop whole species rows; always keep at least one present species."""
    if p <= 0:
        return tokens
    batch, length, n = tokens.shape
    present = (tokens != GAP).any(dim=1)
    keep = torch.rand(batch, n, device=tokens.device) >= p
    keep |= ~present
    counts = (keep & present).sum(dim=1)
    for row in torch.nonzero(counts == 0, as_tuple=False).flatten().tolist():
        valid = torch.nonzero(present[row], as_tuple=False).flatten()
        if len(valid):
            keep[row, valid[0]] = True
    tokens = tokens.masked_fill((~keep)[:, None, :], GAP)
    return tokens


def load_state(path: Path, model: torch.nn.Module) -> None:
    state = torch.load(path, map_location="cpu")
    if any(key.startswith("module.") for key in state):
        state = {key[len("module.") :]: value for key, value in state.items()}
    model.load_state_dict(state)


def panel_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    weight: torch.Tensor,
) -> torch.Tensor:
    ce = F.cross_entropy(
        logits.reshape(-1, VOCAB), labels.reshape(-1), reduction="none", ignore_index=-100
    ).reshape_as(labels)
    return (ce * weight).sum(dim=(1, 2)) / weight.sum(dim=(1, 2)).clamp(min=1.0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panels", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--init-model", type=Path)
    parser.add_argument("--steps", type=int, default=80000)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--warmup", type=int, default=1000)
    parser.add_argument("--species-dropout", type=float, default=0.5)
    parser.add_argument("--dist-scale", type=float, default=None)
    parser.add_argument("--layers", type=int, default=8)
    parser.add_argument("--dim", type=int, default=512)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--ffn", type=int, default=2048)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--val-every", type=int, default=10000)
    parser.add_argument("--val-samples", type=int, default=2000)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--save-every", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    dist.init_process_group("nccl")
    rank = dist.get_rank()
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)

    manifest = load_panel_manifest(args.panels, PROJECT_ROOT)
    panels = manifest["train"]
    if args.dist_scale is None:
        args.dist_scale = max(
            float(np.load(panel.phylo / "pairwise.npy").max()) for panel in panels
        )
    print(f"rank {rank}: panels={[p.name for p in panels]} dist_scale={args.dist_scale}", flush=True)

    dataset = MultiPanelDataset(panels, "train")
    sampler = make_panel_sampler(
        dataset, num_samples=args.steps * args.batch, seed=args.seed + rank
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch,
        sampler=sampler,
        num_workers=args.workers,
        collate_fn=collate_panels,
        pin_memory=True,
        drop_last=True,
        persistent_workers=args.workers > 0,
    )

    model = AxialMSA(
        dataset.max_n,
        dataset.datasets[0].length,
        dim=args.dim,
        heads=args.heads,
        layers=args.layers,
        ffn=args.ffn,
    ).to(device)
    if args.init_model:
        load_state(args.init_model, model)
        print(f"rank {rank}: warm start {args.init_model}", flush=True)
    model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local_rank])
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=True)

    def lr_at(step: int) -> float:
        if step < args.warmup:
            return args.lr * step / max(1, args.warmup)
        progress = (step - args.warmup) / max(1, args.steps - args.warmup)
        return args.lr * 0.5 * (1 + math.cos(math.pi * progress))

    def evaluate() -> None:
        model.eval()
        for panel_index, panel in enumerate(panels):
            val = MultiPanelDataset([panel], "validation")
            if len(val) == 0:
                continue
            if args.val_samples and len(val) > args.val_samples:
                g = torch.Generator().manual_seed(args.seed)
                val = Subset(val, torch.randperm(len(val), generator=g)[: args.val_samples].tolist())
            loader_val = DataLoader(
                val, batch_size=max(1, args.batch), shuffle=False,
                collate_fn=collate_panels, num_workers=0,
            )
            total = 0.0
            denom = 0.0
            with torch.no_grad():
                for batch in loader_val:
                    tokens = batch["tokens"].to(device)
                    dist_batch = batch["dist"].to(device)
                    present = (tokens != GAP).any(dim=1)
                    inputs, labels, weight, present = make_masks(tokens, 0.035, 0.12)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        logits = model(inputs, dist_batch, present, dist_scale=args.dist_scale)
                    total += float((F.cross_entropy(
                        logits.reshape(-1, VOCAB), labels.reshape(-1),
                        reduction="none", ignore_index=-100,
                    ).reshape_as(labels) * weight).sum())
                    denom += float(weight.sum())
            print(f"rank {rank}: val {panel.name} loss {total / max(denom, 1.0):.4f}", flush=True)
        model.train()

    step = 0
    started = time.time()
    it = iter(loader)
    model.train()
    while step < args.steps:
        try:
            batch = next(it)
        except StopIteration:
            it = iter(loader)
            batch = next(it)
        tokens = batch["tokens"].to(device, non_blocking=True)
        dist_batch = batch["dist"].to(device, non_blocking=True)
        tokens = species_dropout(tokens, args.species_dropout)
        present = (tokens != GAP).any(dim=1)
        inputs, labels, weight, present = make_masks(tokens, 0.035, 0.12)
        for group in optimizer.param_groups:
            group["lr"] = lr_at(step)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(inputs, dist_batch, present, dist_scale=args.dist_scale)
        losses = panel_loss(logits, labels, weight)
        loss = losses.mean()
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        if rank == 0 and step % args.log_every == 0:
            names = batch["panel_ids"]
            by_panel = {
                name: float(losses[torch.tensor([x == name for x in names], device=device)].mean())
                for name in sorted(set(names))
            }
            print(
                f"step {step} loss {loss.item():.4f} lr {lr_at(step):.2e} "
                f"panels {by_panel} {time.time() - started:.0f}s",
                flush=True,
            )
        if rank == 0 and step > 0 and step % args.save_every == 0:
            args.out.mkdir(parents=True, exist_ok=True)
            torch.save(model.module.state_dict(), args.out / f"checkpoint-{step}.pt")
        if step > 0 and args.val_every and step % args.val_every == 0:
            evaluate()
        step += 1

    if args.val_every:
        evaluate()
    if rank == 0:
        args.out.mkdir(parents=True, exist_ok=True)
        torch.save(model.module.state_dict(), args.out / "model.pt")
        (args.out / "config.json").write_text(json.dumps(vars(args), indent=2, default=str))
        print("saved", args.out / "model.pt", flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
