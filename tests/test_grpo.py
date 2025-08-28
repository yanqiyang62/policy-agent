import torch

from losses import GrpoLoss


def _run_case(
    logprobs,
    old_logprobs,
    rewards,
    group_ids,
    mask=None,
    kl_values=None,
    kl_coef=0.0,
    clip_coef=0.2,
):
    logprobs = logprobs.clone().detach().requires_grad_(True)
    old_logprobs = old_logprobs.clone().detach()
    rewards = rewards.clone().detach()
    group_ids = group_ids.clone().detach()
    if mask is not None:
        mask = mask.clone().detach()

    loss_fn = GrpoLoss()
    out = loss_fn(
        logprobs=logprobs,
        old_logprobs=old_logprobs,
        rewards=rewards,
        group_ids=group_ids,
        mask=mask,
        kl_values=kl_values,
        kl_coef=kl_coef,
        clip_coef=clip_coef,
    )

    assert out["loss"].ndim == 0
    assert out["policy_loss"].ndim == 0
    assert out["kl_loss"].ndim == 0
    assert out["advantages"].shape == rewards.shape
    assert int(out["num_groups"]) >= 1

    out["loss"].backward()
    assert logprobs.grad is not None
    assert torch.isfinite(logprobs.grad).all()


def test_grpo_no_kl():
    torch.manual_seed(0)
    # N=5 sequences, T=4 tokens
    logprobs = torch.tensor(
        [
            [-2.0, -1.8, -2.1, -1.9],
            [-1.2, -1.2, -1.3, -1.1],
            [-0.8, -0.7, -0.9, -0.8],
            [-0.5, -0.6, -0.4, -0.5],
            [-1.0, -1.1, -0.9, -1.0],
        ],
        dtype=torch.float32,
    )
    old_logprobs = logprobs + 0.05  # slight shift
    rewards = torch.tensor([0.1, 0.4, 0.2, 0.9, 0.6], dtype=torch.float32)
    group_ids = torch.tensor([0, 0, 0, 1, 1], dtype=torch.long)
    mask = torch.ones_like(logprobs, dtype=torch.bool)

    _run_case(
        logprobs,
        old_logprobs,
        rewards,
        group_ids,
        mask=mask,
        kl_values=None,
        kl_coef=0.0,
        clip_coef=0.2,
    )


def test_grpo_with_kl():
    torch.manual_seed(1)
    logprobs = torch.tensor(
        [
            [-2.0, -1.8, -2.1, -1.9],
            [-1.2, -1.2, -1.3, -1.1],
            [-0.8, -0.7, -0.9, -0.8],
            [-0.5, -0.6, -0.4, -0.5],
            [-1.0, -1.1, -0.9, -1.0],
        ],
        dtype=torch.float32,
    )
    old_logprobs = logprobs + 0.05
    rewards = torch.tensor([0.1, 0.4, 0.2, 0.9, 0.6], dtype=torch.float32)
    group_ids = torch.tensor([0, 0, 0, 1, 1], dtype=torch.long)
    # token-level KL values
    kl_values = torch.full_like(logprobs, 0.05)
    mask = torch.ones_like(logprobs, dtype=torch.bool)

    _run_case(
        logprobs,
        old_logprobs,
        rewards,
        group_ids,
        mask=mask,
        kl_values=kl_values,
        kl_coef=0.5,
        clip_coef=0.2,
    )


def test_grpo_uneven_groups():
    torch.manual_seed(2)
    logprobs = torch.tensor(
        [
            [-0.2, -0.3, -0.1, -0.2],
            [-1.5, -1.4, -1.6, -1.5],
            [-0.7, -0.8, -0.6, -0.7],
            [-1.1, -1.2, -1.0, -1.1],
        ],
        dtype=torch.float32,
    )
    old_logprobs = logprobs + 0.05
    rewards = torch.tensor([1.2, 0.1, 0.3, 0.4], dtype=torch.float32)
    group_ids = torch.tensor(
        [0, 1, 1, 1], dtype=torch.long
    )  # group 0: 1 sample, group 1: 3 samples
    # mask with some padding tokens masked out
    mask = torch.tensor(
        [
            [1, 1, 1, 1],
            [1, 1, 0, 0],
            [1, 1, 1, 0],
            [1, 1, 1, 1],
        ],
        dtype=torch.bool,
    )

    _run_case(
        logprobs,
        old_logprobs,
        rewards,
        group_ids,
        mask=mask,
        kl_values=None,
        kl_coef=0.0,
        clip_coef=0.1,
    )


def test_grpo_batched_BxNxT():
    torch.manual_seed(3)
    # B=2 batches, each with N=4 sequences, T=5 tokens
    B, N, T = 2, 4, 5

    # construct base per-batch tensors, then flatten [B, N, T] -> [B*N, T]
    base = torch.tensor(
        [
            [-1.2, -1.1, -1.3, -1.0, -1.2],
            [-0.8, -0.9, -0.7, -0.8, -0.9],
            [-0.5, -0.6, -0.4, -0.5, -0.6],
            [-1.0, -1.1, -0.9, -1.0, -1.1],
        ],
        dtype=torch.float32,
    )  # [N, T]
    logprobs_b = base.unsqueeze(0).repeat(B, 1, 1)
    noise = 0.02 * torch.randn(B, N, T)
    logprobs_b = logprobs_b + noise
    old_logprobs_b = logprobs_b + 0.05

    # rewards per sequence per batch
    rewards_b = torch.tensor(
        [
            [0.1, 0.4, 0.2, 0.6],
            [0.3, 0.2, 0.8, 0.1],
        ],
        dtype=torch.float32,
    )  # [B, N]

    # group ids per batch (two groups in each batch: [0,0,1,1])
    gids = torch.tensor([0, 0, 1, 1], dtype=torch.long)
    group_ids_b = gids.unsqueeze(0).repeat(B, 1)
    # offset group ids by batch to avoid cross-batch mixing
    for b in range(B):
        group_ids_b[b] = group_ids_b[b] + b * 1000

    # masks per token; create some padding
    mask_b = torch.ones(B, N, T, dtype=torch.bool)
    mask_b[0, 0, 4] = False
    mask_b[0, 1, 3:] = False
    mask_b[1, 2, 2:] = False

    # flatten
    logprobs = logprobs_b.reshape(B * N, T)
    old_logprobs = old_logprobs_b.reshape(B * N, T)
    rewards = rewards_b.reshape(B * N)
    group_ids = group_ids_b.reshape(B * N)
    mask = mask_b.reshape(B * N, T)

    # also test ref_logprobs path by shifting further
    ref_logprobs = logprobs + 0.03

    # run
    logprobs = logprobs.clone().detach().requires_grad_(True)
    old_logprobs = old_logprobs.clone().detach()
    rewards = rewards.clone().detach()
    group_ids = group_ids.clone().detach()
    mask = mask.clone().detach()

    loss_fn = GrpoLoss()
    out = loss_fn(
        logprobs=logprobs,
        old_logprobs=old_logprobs,
        rewards=rewards,
        group_ids=group_ids,
        mask=mask,
        ref_logprobs=ref_logprobs,
        kl_coef=0.3,
        clip_coef=0.2,
    )

    assert out["loss"].ndim == 0
    assert int(out["num_groups"]) == B * 2  # two groups per batch
    out["loss"].backward()
    assert logprobs.grad is not None and torch.isfinite(logprobs.grad).all()


if __name__ == "__main__":
    test_grpo_batched_BxNxT()
