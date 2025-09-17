"""Shared console logger for GRPO training"""

import logging
from typing import Optional


class ConsoleLogger:
    """Unified console logger (separate from MLflow logger) for text output"""
    
    def __init__(self, name: str = "GRPO", rank: int = 0, enabled: bool = True):
        self.name = name
        self.rank = rank
        self.enabled = enabled
        
        # Setup python logger
        self.logger = logging.getLogger(f"{name}_rank_{rank}")
        if not self.logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter(
                f'[{name}:Rank{rank}] %(asctime)s - %(levelname)s - %(message)s',
                datefmt='%Y-%m-%d %H:%M:%S'
            )
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)
            self.logger.setLevel(logging.INFO)
    
    def info(self, msg: str):
        """Log info message"""
        if self.enabled and self.rank == 0:
            self.logger.info(msg)
    
    def debug(self, msg: str):
        """Log debug message"""
        if self.enabled and self.rank == 0:
            self.logger.debug(msg)
    
    def warning(self, msg: str):
        """Log warning message"""
        if self.enabled and self.rank == 0:
            self.logger.warning(msg)
    
    def error(self, msg: str):
        """Log error message"""
        if self.enabled and self.rank == 0:
            self.logger.error(msg) 