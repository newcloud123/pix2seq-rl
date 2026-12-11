"""Config files parse and contain consistent SFT/RL architecture fields."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def test_sft_config():
    d = yaml.safe_load((ROOT / "configs/sft_voc.yaml").read_text())
    assert d["num_classes"] == 20
    assert d["quantization_bins"] >= 100
    assert d["image_size"] % d["patch_size"] == 0


def test_rl_configs_consistent():
    sft = yaml.safe_load((ROOT / "configs/sft_voc.yaml").read_text())
    arch_keys = ["num_classes", "quantization_bins", "max_instances",
                 "image_size", "patch_size", "d_model", "nhead",
                 "num_encoder_layers", "num_decoder_layers", "dim_feedforward"]
    for algo in ["grpo", "ppo", "rloo", "reinforce"]:
        d = yaml.safe_load((ROOT / f"configs/rl_{algo}.yaml").read_text())
        assert d["algo"] == algo
        assert d["group_size"] >= 2
        assert d["kl_beta"] >= 0
        for k in arch_keys:
            assert d["sft"][k] == sft[k], (algo, k, d["sft"][k], sft[k])
