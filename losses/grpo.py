from __future__ import annotations

from typing import Dict, Optional

import torch

from .base import BaseLoss


class GrpoLoss(BaseLoss):
    """Group Relative Policy Optimization (GRPO) loss.

    Implements GRPO with per-group standardized advantages and PPO-style
    clipped surrogate objective. Optionally adds KL regularization to a
    reference policy.

    Inputs are token-level; per-sequence advantages are broadcast to tokens,
    token-level surrogates are reduced to sequence level, then
    averaged per group.
    """

    def __init__(self) -> None:
        super().__init__()

    @staticmethod
    def _group_standardized_advantage(
        rewards: torch.Tensor,
        group_ids: torch.Tensor,
        eps: float = 1e-8,
    ) -> torch.Tensor:
        """Compute per-sample advantage standardized within its group.

        A_i = (r_i - mean_group) / max(std_group, eps)
        """
        if rewards.ndim != 1 or group_ids.ndim != 1:
            raise ValueError("rewards and group_ids must be 1D tensors")
        if rewards.shape[0] != group_ids.shape[0]:
            raise ValueError("rewards and group_ids must have the same length")

        device = rewards.device
        dtype = rewards.dtype
        advantages = torch.zeros_like(rewards, dtype=dtype, device=device)

        unique_groups = torch.unique(group_ids)
        for gid in unique_groups:
            mask = group_ids == gid
            if not torch.any(mask):
                continue
            r = rewards[mask]
            mean = r.mean()
            std = r.std(unbiased=False)
            std = torch.clamp(std, min=eps)
            advantages[mask] = (r - mean) / std

        return advantages


    def forward(
        self,
        logprobs: torch.Tensor,
        old_logprobs: torch.Tensor,
        rewards: torch.Tensor,
        group_ids: torch.Tensor,
        *,
        completion_masks: Optional[torch.Tensor] = None,
        ref_logprobs: Optional[torch.Tensor] = None,
        kl_values: Optional[torch.Tensor] = None,
        group_reward_means: Optional[torch.Tensor] = None,
        group_reward_stds: Optional[torch.Tensor] = None,
        kl_coef: float = 0.0,
        clip_coef: float = 0.2,
        eps: float = 1e-8,
    ) -> Dict[str, torch.Tensor]:
        """Compute GRPO objective with PPO-style clipping at token level.

        Parameters
        ----------
        logprobs: Tensor[N, T]
            Token-level log-probabilities under current policy.
        old_logprobs: Tensor[N, T]
            Token-level log-probabilities under behavior/old policy.
        rewards: Tensor[N]
            Sequence-level reward per sample (one reward per answer/response).
        group_ids: Tensor[N]
            Group id per sequence (e.g., same question id across multiple answers).
        ref_logprobs: Optional[Tensor[N, T]]
            Token-level log-probabilities under reference policy. If provided
            with ``kl_coef>0``, uses the unbiased estimator (Schulman, 2020):
            D_KL[π_θ||π_ref] = exp(log π_ref − log π_θ) − (log π_ref − log π_θ) − 1.
        kl_values: Optional[Tensor[N, T]]
            Fallback per-token KL values (if already computed). Ignored when
            ``ref_logprobs`` is provided.
        kl_coef: float
            Coefficient for KL regularization term.
        clip_coef: float
            PPO clipping coefficient (epsilon).
        eps: float
            Numerical stability for divisions.

        Returns
        -------
        Dict[str, Tensor]
            Keys include ``loss``, ``policy_loss``, ``kl_loss``, and ``weights``.
        """
        if logprobs.ndim != 2 or old_logprobs.ndim != 2:
            raise ValueError("logprobs and old_logprobs must be [N, T]")
        if logprobs.shape != old_logprobs.shape:
            raise ValueError("logprobs and old_logprobs must have the same shape")
        if rewards.ndim != 1 or group_ids.ndim != 1:
            raise ValueError("rewards and group_ids must be [N]")
        if (
            rewards.shape[0] != logprobs.shape[0]
            or group_ids.shape[0] != logprobs.shape[0]
        ):
            raise ValueError(
                "First dimension of logprobs must match rewards and group_ids"
            )

        N, T = logprobs.shape

        # Per-group standardized advantages (detach to avoid gradients via rewards)
        if group_reward_means is not None and group_reward_stds is not None:
            if group_reward_means.shape != rewards.shape or group_reward_stds.shape != rewards.shape:
                raise ValueError("group_reward_means/stds must match rewards shape when provided.")
            stds = torch.clamp(group_reward_stds.detach(), min=eps)
            advantages = (rewards.detach() - group_reward_means.detach()) / stds
        else:
            advantages = self._group_standardized_advantage(
                rewards.detach(), group_ids, eps=eps
            )  # [N]
        
        # PPO-style clipped surrogate at token level
        ratios = torch.exp(logprobs - old_logprobs)  # [N, T]
        adv_expanded = advantages.view(N, 1)
        unclipped = ratios * adv_expanded


        # 不对称 clip（Clip-Higher）    
        clip_low = 0.20
        # clip_high = 0.28
        clip_high = 0.20
        # clipped = torch.clamp(ratios, 1.0 - clip_coef, 1.0 + clip_coef) * adv_expanded
        clipped = torch.clamp(ratios, 1.0 - clip_low, 1.0 + clip_high) * adv_expanded
        # clipped = torch.clamp(ratios, 1.0 - clip_coef, 1.0 + clip_coef) * adv_expanded
        surr_token = torch.minimum(unclipped, clipped)

        # Simple mean over response tokens -> sequence-level surrogate
        if completion_masks is not None:
            # Use masked mean to only consider valid tokens
            surr_token_masked = surr_token * completion_masks.float()
            valid_token_counts = completion_masks.float().sum(dim=1)
            # Avoid division by zero
            valid_token_counts = torch.clamp(valid_token_counts, min=1.0)
            surr_seq = surr_token_masked.sum(dim=1) / valid_token_counts
        else:
            # Fallback to simple mean (assumes all tokens are valid)
            surr_seq = surr_token.mean(dim=1)  # [N] - all tokens are response tokens


        # Group-mean scaling: mean of sequence-level surrogate per group, then mean across groups
        unique_groups = torch.unique(group_ids)
        # group_mean_sum = torch.zeros((), device=logprobs.device, dtype=logprobs.dtype)
        # for gid in unique_groups:
        #     gmask = group_ids == gid
        #     if not torch.any(gmask):
        #         continue
        #     group_mean_sum = group_mean_sum + surr_seq[gmask].mean()
        num_groups = unique_groups.numel()
        # policy_loss = -group_mean_sum / max(num_groups, 1)
        policy_loss = -surr_seq.mean()

        # KL regularization (optional). Prefer unbiased estimator with ref_logprobs when available.
        if kl_coef > 0.0 and ref_logprobs is not None:
            if ref_logprobs.shape != logprobs.shape:
                raise ValueError(
                    "ref_logprobs must have shape [N, T] matching logprobs"
                )
            delta = ref_logprobs - logprobs  # log π_ref − log π_θ
            kl_tokens = torch.exp(delta) - delta - 1.0
            
            if completion_masks is not None:
                # Use masked mean for KL loss
                kl_masked = kl_tokens * completion_masks.float()
                valid_token_counts = completion_masks.float().sum()
                valid_token_counts = torch.clamp(valid_token_counts, min=1.0)
                kl_masked_mean = kl_masked.sum() / valid_token_counts
            else:
                kl_masked_mean = kl_tokens.mean()  # Average over all tokens
            kl_loss = kl_coef * kl_masked_mean
        elif kl_coef > 0.0 and kl_values is not None:
            if kl_values.shape != logprobs.shape:
                raise ValueError(
                    "kl_values must have the same shape as logprobs when provided"
                )
            if completion_masks is not None:
                kl_masked = kl_values * completion_masks.float()
                valid_token_counts = completion_masks.float().sum()
                valid_token_counts = torch.clamp(valid_token_counts, min=1.0)
                kl_masked_mean = kl_masked.sum() / valid_token_counts
            else:
                kl_masked_mean = kl_values.mean()  # Average over all tokens
            kl_loss = kl_coef * kl_masked_mean
        else:
            kl_loss = torch.zeros((), device=logprobs.device, dtype=logprobs.dtype)

        loss = policy_loss + kl_loss

        return {
            "loss": loss,
            "policy_loss": policy_loss.detach(),
            "kl_loss": kl_loss.detach(),
            "advantages": advantages.detach(),
            "ratio_mean": ratios.mean().detach(),  # Average over all tokens
            "num_groups": torch.tensor(num_groups, device=logprobs.device),
        }