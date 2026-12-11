#!/usr/bin/env python3
"""Unified CLI for Pix2Seq-RL.

Examples:
    # Stage 1: SFT on VOC
    python train.py sft --config configs/sft_voc.yaml
    # Stage 2: GRPO post-training (or ppo / rloo / reinforce)
    python train.py rl --config configs/rl_grpo.yaml --algo grpo
"""
import argparse
import json
import logging
import sys
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).parent / "src"))

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")


def load_config(path, overrides=None):
    cfg = yaml.safe_load(Path(path).read_text()) if path else {}
    for item in (overrides or []):
        key, value = item.split("=", 1)
        parts = key.split(".")
        d = cfg
        for p in parts[:-1]:
            d = d.setdefault(p, {})
        # best-effort type coercion
        try:
            value = yaml.safe_load(value)
        except Exception:
            pass
        d[parts[-1]] = value
    return cfg


def cmd_sft(args):
    from pix2seq_rl.sft import SFTConfig, train
    cfgd = load_config(args.config, args.set)
    cfg = SFTConfig(**{k: v for k, v in cfgd.items() if hasattr(SFTConfig, k)})
    train(cfg)


def cmd_rl(args):
    from pix2seq_rl.sft import SFTConfig, build_model, build_token_processor
    from pix2seq_rl.rl.trainer import RLTrainer, TrainerConfig
    from pix2seq_rl.rl.reward import RewardConfig
    from pix2seq_rl.data.dataset import Pix2SeqDataset, Pix2SeqCollator

    cfgd = load_config(args.config, args.set)
    if args.algo:
        cfgd["algo"] = args.algo
    sft_cfg = SFTConfig(**{k: v for k, v in cfgd.get("sft", {}).items() if hasattr(SFTConfig, k)})
    rl_cfg = TrainerConfig(
        algo=cfgd.get("algo", "grpo"),
        group_size=cfgd.get("group_size", 8),
        max_steps=cfgd.get("max_steps", 500),
        learning_rate=cfgd.get("learning_rate", 1e-6),
        temperature=cfgd.get("temperature", 1.0),
        top_p=cfgd.get("top_p", 0.4),
        kl_beta=cfgd.get("kl_beta", 0.04),
        clip_eps=cfgd.get("clip_eps", 0.2),
        output_dir=cfgd.get("output_dir", "./rl_outputs"),
        log_every=cfgd.get("log_every", 10),
        save_every=cfgd.get("save_every", 100),
        reward=RewardConfig(**cfgd.get("reward", {})),
    )

    tp = build_token_processor(sft_cfg)
    model = build_model(sft_cfg, tp)
    ckpt = cfgd.get("checkpoint")
    if ckpt:
        state = torch.load(ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(state.get("model", state), strict=False)
        logging.info("loaded SFT checkpoint from %s", ckpt)
    if torch.cuda.is_available():
        model.cuda()

    voc = __import__("pix2seq_rl.data.voc", fromlist=["VOCOpenImagesBaseDataset"]).VOCOpenImagesBaseDataset(
        voc_roots=tuple(cfgd.get("voc_roots", sft_cfg.voc_roots)), splits=("trainval",), filter_empty=True
    )
    ds = Pix2SeqDataset(
        base_dataset=voc, num_classes=sft_cfg.num_classes, training=False,
        max_num_objects=sft_cfg.max_instances, image_size=sft_cfg.image_size,
    )
    collator = Pix2SeqCollator(tp, corrupt_and_randomise=False)
    loader = torch.utils.data.DataLoader(
        ds, batch_size=cfgd.get("batch_size", 4), shuffle=True, collate_fn=collator, num_workers=0
    )
    trainer = RLTrainer(model, tp, rl_cfg, sft_cfg=sft_cfg)
    history = trainer.fit(loader)
    Path(rl_cfg.output_dir).mkdir(parents=True, exist_ok=True)
    (Path(rl_cfg.output_dir) / "history.json").write_text(json.dumps(history, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)
    s = sub.add_parser("sft")
    s.add_argument("--config", default="configs/sft_voc.yaml")
    s.add_argument("--set", action="append", default=[], help="KEY=VALUE override")
    s.set_defaults(func=cmd_sft)
    r = sub.add_parser("rl")
    r.add_argument("--config", default="configs/rl_grpo.yaml")
    r.add_argument("--algo", choices=["grpo", "ppo", "rloo", "reinforce"], default=None)
    r.add_argument("--set", action="append", default=[])
    r.set_defaults(func=cmd_rl)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
