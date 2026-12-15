"""DPO 与组相对优势的微型梯度实验。"""
import math

import torch
import torch.nn.functional as F


def dpo_loss(policy, reference, beta=0.1):
    """两列依次存放 chosen / rejected 的完整回答对数概率。"""
    if policy.ndim != 2 or policy.shape[1] != 2 or reference.shape != policy.shape:
        raise ValueError("两组输入都应为 [batch, 2]")
    rewards = beta * (policy - reference.detach())
    return -F.logsigmoid(rewards[:, 0] - rewards[:, 1]).mean()


def group_advantage(rewards, eps=1e-6):
    """每行属于同一条提示，使用总体标准差。"""
    if rewards.ndim != 2 or rewards.shape[1] < 2:
        raise ValueError("每组至少需要两个奖励")
    r = rewards.detach().float()
    return (r - r.mean(1, keepdim=True)) / (r.std(1, unbiased=False, keepdim=True) + eps)


def main():
    torch.manual_seed(24)
    # 每个回答只有一个 token。对同一提示，选词表第 0、1 列作为偏好对。
    logits = torch.randn(3, 5, requires_grad=True)
    policy = logits.log_softmax(-1)[:, :2]
    reference = policy.detach().clone()
    loss = dpo_loss(policy, reference)
    loss.backward()
    assert math.isclose(loss.item(), math.log(2), rel_tol=1e-6)
    assert (logits.grad[:, 0] < 0).all() and (logits.grad[:, 1] > 0).all()
    print("DPO 初始损失", loss.item(), "\n前两列梯度", logits.grad[:, :2])

    rewards = torch.randn(3, 4)
    rewards[0] = 1.0
    adv = group_advantage(rewards)
    assert torch.isfinite(adv).all() and not adv[0].any()
    assert torch.allclose(adv.mean(1), torch.zeros(3), atol=1e-5)
    # 仅演示 GRPO 的策略项，每个样本都来自一个独立的单步采样。
    scores = torch.randn(3, 4, 5, requires_grad=True)
    actions = torch.distributions.Categorical(logits=scores.detach()).sample()
    logp = scores.log_softmax(-1).gather(-1, actions.unsqueeze(-1)).squeeze(-1)
    old_logp = logp.detach()
    ratio = (logp - old_logp).exp()
    actor = -torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv).mean()
    actor.backward()
    assert not scores.grad[0].any() and scores.grad[1:].norm() > 0
    print("组内优势", adv, "\n每组梯度范数", scores.grad.flatten(1).norm(dim=1))


if __name__ == "__main__":
    main()
