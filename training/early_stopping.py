"""Early stopping utilities for training."""

from typing import Optional, Tuple
import numpy as np


class EarlyStopping:
    """Early stopping handler with reward convergence detection."""
    
    def __init__(
        self,
        patience: Optional[int] = None,
        threshold: float = 0.01,
        window_size: int = 5,
        max_steps: Optional[int] = None,
    ):
        """Initialize early stopping handler.
        
        Args:
            patience: Number of steps with no improvement before stopping (None = disabled)
            threshold: Minimum reward improvement to be considered as improvement
            window_size: Window size for computing moving average
            max_steps: Maximum number of training steps (None = disabled)
        """
        self.patience = patience
        self.threshold = threshold
        self.window_size = window_size
        self.max_steps = max_steps
        
        # State tracking
        self.reward_history = []
        self.best_reward = -float('inf')
        self.best_step = 0
        self.current_step = 0
        self.no_improvement_count = 0
        
    def reset(self):
        """Reset the early stopping state."""
        self.reward_history = []
        self.best_reward = -float('inf')
        self.best_step = 0
        self.current_step = 0
        self.no_improvement_count = 0
    
    def should_stop(self, reward: float) -> Tuple[bool, Optional[str]]:
        """Check if training should stop.
        
        Args:
            reward: Current reward value
            
        Returns:
            Tuple of (should_stop, reason)
        """
        self.current_step += 1
        self.reward_history.append(reward)
        
        # Check max steps
        if self.max_steps is not None and self.current_step >= self.max_steps:
            return True, f"Reached max steps ({self.max_steps})"
        
        # Check reward improvement (early stopping)
        if self.patience is not None:
            if reward > self.best_reward + self.threshold:
                # Significant improvement
                self.best_reward = reward
                self.best_step = self.current_step
                self.no_improvement_count = 0
            else:
                # No significant improvement
                self.no_improvement_count += 1
            
            if self.no_improvement_count >= self.patience:
                return True, (
                    f"Reward convergence (no improvement for {self.patience} steps, "
                    f"best_reward={self.best_reward:.4f} at step {self.best_step})"
                )
        
        return False, None
    
    def get_moving_average(self, window: Optional[int] = None) -> float:
        """Get moving average of recent rewards.
        
        Args:
            window: Window size (uses self.window_size if None)
            
        Returns:
            Moving average of rewards
        """
        if not self.reward_history:
            return 0.0
        
        window = window or self.window_size
        recent = self.reward_history[-window:]
        return float(np.mean(recent))
    
    def get_reward_improvement(self) -> float:
        """Get reward improvement compared to moving average.
        
        Returns:
            Reward improvement (positive = improving)
        """
        if len(self.reward_history) < self.window_size * 2:
            return 0.0
        
        recent_avg = self.get_moving_average(self.window_size)
        prev_avg = float(np.mean(
            self.reward_history[-self.window_size*2:-self.window_size]
        ))
        
        if abs(prev_avg) < 1e-8:
            return 0.0
        
        return (recent_avg - prev_avg) / abs(prev_avg)
    
    def get_stats(self) -> dict:
        """Get current early stopping statistics.
        
        Returns:
            Dictionary with statistics
        """
        return {
            "current_step": self.current_step,
            "best_reward": self.best_reward,
            "best_step": self.best_step,
            "no_improvement_count": self.no_improvement_count,
            "reward_ma": self.get_moving_average(),
            "reward_improvement": self.get_reward_improvement(),
            "total_rewards": len(self.reward_history),
        }

