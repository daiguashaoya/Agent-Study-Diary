"""用一个状态、两个动作演示 PPO 的采样与更新边界。"""
import torch
import torch.nn.functional as F
from torch.distributions import Categorical


def preference_loss(chosen, rejected):
    return -F.logsigmoid(chosen - rejected).mean()


@torch.no_grad()
def rollout(logits, ref, value, size=64, beta=0.1):
    old = Categorical(logits=logits)
    action = old.sample((size,))
    old_logp = old.log_prob(action)
    ref_logp = Categorical(logits=ref).log_prob(action)
    score = torch.tensor([0.0, 1.0])[action]
    target = score - beta * (old_logp - ref_logp)
    advantage = target - value
    return action, old_logp, target, advantage


def update(logits, value, optimizer, batch, epochs=3, eps=0.2):
    action, old_logp, target, advantage = batch
    for _ in range(epochs):
        new_logp = Categorical(logits=logits).log_prob(action)
        ratio = (new_logp - old_logp).exp()
        clipped = ratio.clamp(1 - eps, 1 + eps)
        actor_loss = -torch.minimum(ratio * advantage, clipped * advantage).mean()
        critic_loss = (value - target).square().mean()
        optimizer.zero_grad()
        (actor_loss + 0.5 * critic_loss).backward()
        optimizer.step()
    return actor_loss.item(), critic_loss.item()


def main():
    torch.manual_seed(7)
    logits = torch.nn.Parameter(torch.zeros(2))
    ref = logits.detach().clone()
    value = torch.nn.Parameter(torch.tensor(0.0))
    optimizer = torch.optim.Adam([logits, value], lr=0.08)
    print("BT loss", preference_loss(torch.tensor([1.0]), torch.tensor([0.0])).item())
    for step in range(1, 6):
        batch = rollout(logits, ref, value)
        assert all(not item.requires_grad for item in batch)
        actor, critic = update(logits, value, optimizer, batch)
        with torch.no_grad():
            logp = logits.log_softmax(0)
            kl = (logp.exp() * (logp - ref.log_softmax(0))).sum()
            print(f"{step}  P(正确)={logp[1].exp():.3f}  KL={kl:.4f}  "
                  f"actor={actor:.4f}  critic={critic:.4f}")
    assert torch.equal(ref, torch.zeros(2)) and logits[1] > logits[0]


if __name__ == "__main__":
    main()
