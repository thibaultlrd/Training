from __future__ import annotations

import os
from typing import Any, Dict

import torch


class CheckpointManager:
    def __init__(self, save_dir: str, max_checkpoints: int = 3):
        self.save_dir = save_dir
        self.max_checkpoints = max_checkpoints
        os.makedirs(save_dir, exist_ok=True)
        
    def save_checkpoint(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        epoch: int,
        metrics: Dict[str, float],
        is_best: bool = False,
    ) -> str:
        """Save model checkpoint."""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'metrics': metrics,
        }
        
        # Save regular checkpoint
        checkpoint_path = os.path.join(self.save_dir, f'checkpoint_epoch_{epoch}.pth')
        torch.save(checkpoint, checkpoint_path)
        
        # Save best model
        if is_best:
            best_path = os.path.join(self.save_dir, 'best_model.pth')
            torch.save(checkpoint, best_path)
        
        # Clean up old checkpoints
        self._cleanup_old_checkpoints()
        
        return checkpoint_path
    
    def load_checkpoint(self, checkpoint_path: str) -> Dict[str, Any]:
        """Load model checkpoint."""
        return torch.load(checkpoint_path, map_location='cpu')
    
    def _cleanup_old_checkpoints(self):
        """Remove old checkpoints to save space."""
        checkpoints = []
        for f in os.listdir(self.save_dir):
            if f.startswith('checkpoint_epoch_') and f.endswith('.pth'):
                epoch = int(f.split('_')[2].split('.')[0])
                checkpoints.append((epoch, f))
        
        checkpoints.sort(key=lambda x: x[0], reverse=True)
        
        # Keep only the most recent checkpoints
        for epoch, filename in checkpoints[self.max_checkpoints:]:
            os.remove(os.path.join(self.save_dir, filename))


class Logger:
    def __init__(self, log_dir: str):
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)
        self.log_file = os.path.join(log_dir, 'training.log')
        
    def log(self, message: str):
        """Log message to file and print."""
        print(message)
        with open(self.log_file, 'a') as f:
            f.write(message + '\n')
    
    def log_metrics(self, epoch: int, metrics: Dict[str, float]):
        """Log metrics for an epoch."""
        metrics_str = ', '.join([f'{k}: {v:.4f}' for k, v in metrics.items()])
        self.log(f'Epoch {epoch} - {metrics_str}')
