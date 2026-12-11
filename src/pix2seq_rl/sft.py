"""Stage 1: supervised fine-tuning of Pix2Seq on PASCAL VOC.

Uses a plain PyTorch loop (no pytorch-accelerated / AzureML dependency) so the
project stays lightweight and reproducible on a single GPU. Produces a policy
checkpoint that is samplable for Stage 2 RL post-training.
"""

import argparse
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F

from .data.tokenizer import TokenProcessor
from .data.voc import VOCOpenImagesBaseDataset
from .model.modelv2 import LlamaPix2Seq

logger = logging.getLogger("pix2seq_rl.sft")


@dataclass
class SFTConfig:
    voc_roots: tuple = ("./data/VOCdevkit/VOC2007", "./data/VOCdevkit/VOC2012")
    num_classes: int = 20
    quantization_bins: int = 1000
    max_instances: int = 50
    noise_bbox_budget: int = 3
    eos_token_weight: float = 1.0
    jitter_scale: tuple = (0.9, 1.1)
    crop_scale: tuple = (0.9, 1.0)
    image_size: int = 640
    patch_size: int = 16
    d_model: int = 256
    nhead: int = 8
    num_encoder_layers: int = 6
    num_decoder_layers: int = 6
    dim_feedforward: int = 1024
    epochs: int = 30
    batch_size: int = 8
    lr: float = 3e-4
    weight_decay: float = 0.05
    warmup_steps: int = 100
    grad_clip: float = 1.0
    eval_every: int = 1
    save_every: int = 5
    output_dir: str = "./sft_outputs"
    pretrained_path: Optional[str] = None
    pretrained_backbone: bool = True
    seed: int = 42


def build_token_processor(cfg: SFTConfig) -> TokenProcessor:
    max_seq_len = (cfg.max_instances + 1) * 5 + 2
    return TokenProcessor(
        quantization_bins=cfg.quantization_bins,
        noise_bbox_weight=0.0,
        eos_token_weight=cfg.eos_token_weight,
        max_seq_len=max_seq_len,
        num_classes=cfg.num_classes,
        verbose=True,
    )


def build_model(cfg: SFTConfig, tp: TokenProcessor) -> LlamaPix2Seq:
    model = LlamaPix2Seq(
        image_size=cfg.image_size, patch_size=cfg.patch_size,
        num_encoder_layers=cfg.num_encoder_layers,
        num_decoder_layers=cfg.num_decoder_layers,
        embedding_dim=cfg.d_model, num_heads=cfg.nhead,
        dim_feedforward=cfg.dim_feedforward,
        eos_token_id=tp.EOS_TOKEN, bos_token_id=tp.BOS_TOKEN,
        coord_vocab_shift=tp.coord_vocab_shift,
        base_vocab_shift=tp.BASE_VOCAB_SHIFT,
        num_quantization_bins=tp.quantization_bins,
        max_seq_len=tp.max_seq_len, token_processor=tp,
        pretrained_backbone=cfg.pretrained_backbone,
    )
    if cfg.pretrained_path:
        state = torch.load(cfg.pretrained_path, map_location="cpu", weights_only=False)
        model.load_state_dict(state.get("model", state), strict=False)
        logger.info("loaded pretrained weights from %s", cfg.pretrained_path)
    return model


def sft_step(model, batch, tp, cfg, optimizer, step, use_amp=False):
    images = batch["image"]
    inp, tgt, weights = batch["input_seq"], batch["target_seq"], batch["token_weights"]
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
        logits = model(images, inp)  # [B,S,V]
        loss_tok = F.cross_entropy(
            logits.float().reshape(-1, logits.size(-1)), tgt.reshape(-1),
            reduction="none", ignore_index=tp.PADDING_TOKEN,
        )
        valid = (tgt != tp.PADDING_TOKEN).float()
        loss = (loss_tok * weights.reshape(-1) * valid.reshape(-1)).sum() / valid.sum().clamp(min=1)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
    optimizer.step()
    return float(loss.detach())


def train(cfg: SFTConfig):
    import os
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP
    from torch.utils.data.distributed import DistributedSampler

    world_size = int(os.environ.get("WORLD_SIZE", 1))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    is_dist = world_size > 1
    if is_dist:
        dist.init_process_group("nccl")
        torch.cuda.set_device(local_rank)
    rank = dist.get_rank() if is_dist else 0
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    torch.manual_seed(cfg.seed + rank)
    out = Path(cfg.output_dir)
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
    tp = build_token_processor(cfg)
    model = build_model(cfg, tp).to(device)
    if is_dist:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank)

    # Build datasets via the upstream pipeline (VOC plugs into the COCO interface).
    from .data.dataset import Pix2SeqDataset, Pix2SeqCollator

    voc_train = VOCOpenImagesBaseDataset(
        voc_roots=cfg.voc_roots, splits=("trainval",), filter_empty=True
    )
    train_ds = Pix2SeqDataset(
        base_dataset=voc_train, num_classes=cfg.num_classes, training=True,
        max_num_objects=cfg.max_instances, image_size=cfg.image_size,
        noise_bbox_budget=cfg.noise_bbox_budget,
        jitter_scale=tuple(cfg.jitter_scale), crop_scale=tuple(cfg.crop_scale),
    )
    collator = Pix2SeqCollator(tp, corrupt_and_randomise=False)
    sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True) if is_dist else None
    loader = torch.utils.data.DataLoader(
        train_ds, batch_size=cfg.batch_size, shuffle=(sampler is None), sampler=sampler,
        collate_fn=collator, num_workers=0,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    import math
    total_steps = cfg.epochs * max(len(loader), 1)
    warmup = max(cfg.warmup_steps, 1)
    def lr_lambda(s):
        if s < warmup:
            return float(s + 1) / warmup
        prog = (s - warmup) / max(total_steps - warmup, 1)
        return 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    use_amp = device.type == "cuda"
    step = 0
    history = []
    model.train()
    for epoch in range(cfg.epochs):
        if sampler is not None:
            sampler.set_epoch(epoch)
        epoch_loss = 0.0
        for batch in loader:
            batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
            loss = sft_step(model, batch, tp, cfg, optimizer, step, use_amp=use_amp)
            scheduler.step()
            epoch_loss += loss
            step += 1
        if is_dist:
            t = torch.tensor(epoch_loss, device=device)
            dist.all_reduce(t, op=dist.ReduceOp.SUM)
            avg = float(t.item()) / world_size / max(len(loader), 1)
        else:
            avg = epoch_loss / max(len(loader), 1)
        history.append({"epoch": epoch, "loss": avg})
        if rank == 0:
            logger.info("epoch %d/%d loss %.4f", epoch + 1, cfg.epochs, avg)
            if (epoch + 1) % cfg.save_every == 0:
                state = model.module.state_dict() if is_dist else model.state_dict()
                torch.save({"model": state, "cfg": cfg}, out / f"sft_epoch{epoch+1}.pt")
    if rank == 0:
        state = model.module.state_dict() if is_dist else model.state_dict()
        final = out / "sft_final.pt"
        torch.save({"model": state, "cfg": cfg}, final)
        (out / "history.json").write_text(json.dumps(history, indent=2))
        logger.info("SFT complete -> %s", final)
    if is_dist:
        dist.destroy_process_group()
    return final if rank == 0 else None
