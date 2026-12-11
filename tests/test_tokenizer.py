"""CPU-only tests for VOC data + Pix2Seq tokenization roundtrip."""
import torch
from pix2seq_rl.data.tokenizer import TokenProcessor
from pix2seq_rl.data.voc import VOC_CLASSES, VOC_CATEGORY_TO_ID


def make_tp():
    return TokenProcessor(
        quantization_bins=100, noise_bbox_weight=0.0, eos_token_weight=0.1,
        max_seq_len=101, num_classes=20, verbose=False,
    )


def test_voc_classes():
    assert len(VOC_CLASSES) == 20
    assert VOC_CATEGORY_TO_ID["person"] == 14
    assert VOC_CATEGORY_TO_ID["tvmonitor"] == 19


def test_quantize_roundtrip():
    tp = make_tp()
    boxes = torch.tensor([[0.25, 0.5, 0.75, 1.0]])
    q = tp.quantize(boxes)
    dq = tp.dequantize(q)
    assert torch.allclose(boxes, dq, atol=1.0 / tp.quantization_bins + 1e-6)


def test_build_sequences_roundtrip():
    tp = make_tp()
    # build_sequences expects a padded batch (one slot per max_instances); EOS is
    # written into the first padding slot, as produced by Pix2SeqCollator.
    boxes = torch.tensor([
        [[0.2, 0.3, 0.6, 0.7], [-1.0, -1.0, -1.0, -1.0]]
    ])
    labels = torch.tensor([[5, -1]])
    inp, tgt, weights = tp.build_sequences(boxes, labels)
    assert inp.shape == tgt.shape == (1, 11)  # BOS + 2*5 box tokens (EOS overwrites first pad slot)
    decoded_boxes, decoded_labels, _ = tp.decode_tokens(tgt)
    assert len(decoded_boxes) == 1
    assert torch.allclose(decoded_boxes[0][0], boxes[0][0], atol=0.02)
    assert decoded_labels[0][0].item() == 5
