"""CPU-only tests for advantages and policy losses across all algorithms."""
import pytest
import torch
from pix2seq_rl.rl.objectives import RLConfig, compute_advantages, policy_loss


@pytest.mark.parametrize("algo", ["grpo", "ppo", "rloo", "reinforce"])
def test_policy_loss_gradient_flows(algo):
    B, G, L = 2, 4, 6
    lp = torch.randn(B, G, L, requires_grad=True)
    old = torch.randn(B, G, L).detach()
    ref = torch.randn(B, G, L).detach()
    rewards = torch.randn(B, G)
    mask = torch.ones(B, G, L, dtype=torch.bool)
    adv = compute_advantages(rewards, algo)
    assert adv.shape == (B, G)
    assert abs(adv.sum(dim=1).mean().item()) < 1e-4  # zero-mean baseline
    loss, metrics = policy_loss(lp, old, ref, adv, mask, RLConfig(algo=algo, kl_beta=0.04))
    loss.backward()
    assert lp.grad is not None
    assert torch.isfinite(loss)
    assert "kl" in metrics and metrics["kl"] >= 0


def test_grpo_prefers_high_reward_sample():
    """A token sequence with higher advantage should get higher log-prob after update."""
    G, L = 4, 3
    lp = torch.zeros(1, G, L, requires_grad=True)
    old = torch.zeros(1, G, L)
    ref = torch.zeros(1, G, L)
    rewards = torch.tensor([[0.0, 1.0, 2.0, 3.0]])
    mask = torch.ones(1, G, L, dtype=torch.bool)
    adv = compute_advantages(rewards, "grpo")
    loss, _ = policy_loss(lp, old, ref, adv, mask, RLConfig(algo="grpo", kl_beta=0.0))
    loss.backward()
    # Best sample (index 3) should get positive gradient toward higher log-prob
    assert lp.grad[0, 3].mean() < 0  # loss decreases as logprob increases
    assert lp.grad[0, 0].mean() > 0


def test_rloo_leave_one_out():
    rewards = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    adv = compute_advantages(rewards, "rloo", normalize=False)
    # adv_i = r_i - mean(others)
    expected = torch.tensor([[1 - 3, 2 - 2.6667, 3 - 2.3333, 4 - 2.0]])
    assert torch.allclose(adv, expected, atol=1e-3)
