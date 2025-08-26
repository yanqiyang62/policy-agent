from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict

import torch
from torch import nn


class BaseLoss(nn.Module, ABC):
    """Abstract base class for loss implementations.

    Subclasses must implement ``forward`` and return a dictionary that at least
    contains the key ``"loss"`` with a scalar tensor suitable for ``.backward()``.
    Additional diagnostics can be returned in the dictionary.
    """

    def __init__(self) -> None:
        super().__init__()

    @abstractmethod
    def forward(self, *args: Any, **kwargs: Any) -> Dict[str, torch.Tensor]:
        """Compute loss.

        Returns
        -------
        Dict[str, torch.Tensor]
            Must include key ``"loss"`` (scalar). May include other metrics.
        """
        raise NotImplementedError


