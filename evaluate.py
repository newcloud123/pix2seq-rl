#!/usr/bin/env python3
"""Evaluate a Pix2Seq(-RL) checkpoint on VOC with COCO mAP.

Usage:
    python evaluate.py --checkpoint ./sft_outputs/sft_final.pt \
        --json ./data/annotations/voc07_test.json \
        --images ./data/VOCdevkit/VOC2007/JPEGImages
"""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent / "src"))

from pix2seq_rl.sft import SFTConfig, build_model, build_token_processor
from pix2seq_rl.data.tokenizer import TokenProcessor
from pix2seq_rl.rl.reward import decode_sequence


@torch.no_grad()
def predict(model, images, tp: TokenProcessor, top_p=0.4, max_seq_len=None):
    model.eval()
    pred_seq, class_logits, _ = model.infer(
        images=images, max_seq_len=max_seq_len or tp.max_seq_len, top_p=top_p
    )
    boxes, labels, scores = tp.post_process_sequences(pred_seq, class_logits, confidence_threshold=0.05)
    return boxes, labels, scores


def letterbox(image, image_size: int):
    """Resize with aspect ratio + pad to (image_size, image_size), matching the
    eval-time augmentation used during training. Returns (tensor, scale) where
    scale maps padded coordinates back to the original image size."""
    import numpy as np
    from PIL import Image as PILImage

    w, h = image.size
    scale = image_size / max(h, w)
    new_w, new_h = int(round(w * scale)), int(round(h * scale))
    resized = image.resize((new_w, new_h), PILImage.BILINEAR)
    canvas = PILImage.new("RGB", (image_size, image_size), (int(0.3 * 255),) * 3)
    canvas.paste(resized, ((image_size - new_w) // 2, (image_size - new_h) // 2))
    return torch.from_numpy(np.asarray(canvas, dtype=np.float32) / 255.0).permute(2, 0, 1), scale


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--json", required=True, help="COCO-format VOC test annotations")
    ap.add_argument("--images", required=True, help="VOC JPEGImages dir")
    ap.add_argument("--top-p", type=float, default=0.4)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--out", default=None, help="optional path to save per-image predictions JSON")
    args = ap.parse_args()

    # Checkpoints are produced by this project and embed an SFTConfig object;
    # torch >= 2.6 defaults to weights_only=True which rejects that global.
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    # RL checkpoints store the TrainerConfig in "cfg" (it has no image_size /
    # quantization_bins), so prefer the explicitly embedded SFTConfig.
    cfg_source = state.get("sft_cfg") or state.get("cfg", SFTConfig())
    cfgd = vars(cfg_source)
    sft_cfg = SFTConfig(**{k: v for k, v in cfgd.items() if hasattr(SFTConfig, k)})
    tp = build_token_processor(sft_cfg)
    model = build_model(sft_cfg, tp)
    model.load_state_dict(state.get("model", state), strict=False)
    if torch.cuda.is_available():
        model.cuda()

    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    coco = COCO(args.json)
    val_ids = sorted(coco.imgs.keys())
    img_id_to_file = {iid: coco.imgs[iid]["file_name"] for iid in val_ids}
    all_predictions = {}

    from PIL import Image
    image_size = sft_cfg.image_size
    for i in range(0, len(val_ids), args.batch_size):
        batch_imgs, batch_ids, batch_meta = [], [], []
        for j in range(i, min(i + args.batch_size, len(val_ids))):
            iid = val_ids[j]
            img = Image.open(Path(args.images) / img_id_to_file[iid]).convert("RGB")
            tensor, scale = letterbox(img, image_size)
            new_w, new_h = int(round(img.width * scale)), int(round(img.height * scale))
            off_x, off_y = (image_size - new_w) // 2, (image_size - new_h) // 2
            batch_imgs.append(tensor)
            batch_ids.append(iid)
            batch_meta.append((scale, off_x, off_y, img.width, img.height))
        images = torch.stack(batch_imgs)
        if torch.cuda.is_available():
            images = images.cuda()
        boxes, labels, scores = predict(model, images, tp, top_p=args.top_p)
        for img_id, b, l, s, (scale, off_x, off_y, ow, oh) in zip(
            batch_ids, boxes, labels, scores, batch_meta
        ):
            # boxes are normalized [0,1] w.r.t. the padded square. Map back to
            # original pixels: padded_px = norm * image_size, minus pad offset,
            # then divide by the resize scale.
            dets = []
            if len(b):
                b = b.clone()
                b[:, [0, 2]] = (b[:, [0, 2]] * image_size - off_x) / scale
                b[:, [1, 3]] = (b[:, [1, 3]] * image_size - off_y) / scale
                b[:, 0] = b[:, 0].clamp(0, ow); b[:, 2] = b[:, 2].clamp(0, ow)
                b[:, 1] = b[:, 1].clamp(0, oh); b[:, 3] = b[:, 3].clamp(0, oh)
                for bb, ll, ss in zip(b, l, s if s is not None else [None] * len(b)):
                    x1, y1, x2, y2 = [float(v) for v in bb]
                    if x2 <= x1 or y2 <= y1:
                        continue
                    dets.append({"bbox": [x1, y1, x2 - x1, y2 - y1],
                                 "category_id": int(ll),
                                 "score": float(ss) if ss is not None else 1.0})
            all_predictions[int(img_id)] = dets

    # Flatten to COCO detection result list
    results = []
    for iid, dets in all_predictions.items():
        for d in dets:
            results.append({
                "image_id": iid, "category_id": d["category_id"],
                "bbox": d["bbox"], "score": d["score"],
            })
    if not results:
        print(json.dumps({"error": "no predictions"}, indent=2))
        return
    coco_dt = coco.loadRes(results)
    evaluator = COCOeval(coco, coco_dt, "bbox")
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    ap50_95 = float(evaluator.stats[0])
    ap50 = float(evaluator.stats[1])
    print(json.dumps({
        "checkpoint": str(args.checkpoint),
        "mAP@[.5:.95]": round(float(ap50_95), 4),
        "mAP@.5": round(float(ap50), 4),
    }, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(all_predictions))


if __name__ == "__main__":
    main()
