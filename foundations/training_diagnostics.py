import torch
import torch.nn as nn
from typing import List, Dict


class Solution:

    def compute_activation_stats(
        self, 
        model: nn.Module, 
        x: torch.Tensor
    ) -> List[Dict[str, float]]:
        # Forward pass through model layer by layer
        # After each nn.Linear, record: mean, std, dead_fraction
        # Run with torch.no_grad(). Round to 4 decimals.
        stats = []

        with torch.no_grad():
            activations = x

            for layer in model.modules():
                if isinstance(layer, nn.Linear):
                    activations = layer(activations)

                    mean = activations.mean().item()
                    std = activations.std().item()
                    dead_fraction = (activations <= 0).all(dim=0).float().mean().item()

                    stats.append({
                        "mean": round(mean, 4),
                        "std": round(std, 4),
                        "dead_fraction": round(dead_fraction, 4)
                    })
                elif isinstance(layer, nn.Sequential):
                    continue

        # Run the complete model in the correct layer order instead.
        with torch.no_grad():
            stats = []
            activations = x

            for layer in model.children():
                activations = layer(activations)

                if isinstance(layer, nn.Linear):
                    stats.append({
                        "mean": round(activations.mean().item(), 4),
                        "std": round(activations.std().item(), 4),
                        "dead_fraction": round((activations <= 0).all(dim=0).float().mean().item(), 4)
                    })

        return stats
        

    def compute_gradient_stats(self, model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> List[Dict[str, float]]:
        # Forward + backward pass with nn.MSELoss
        # For each nn.Linear layer's weight gradient, record: mean, std, norm
        # Call model.zero_grad() first. Round to 4 decimals.
        model.zero_grad()

        predictions = model(x)
        loss = nn.MSELoss()(predictions, y)
        loss.backward()

        stats = []

        for layer in model.modules():
            if isinstance(layer, nn.Linear):
                grad = layer.weight.grad

                if grad is None:
                    stats.append({
                        "mean": 0.0,
                        "std": 0.0,
                        "norm": 0.0
                    })
                    continue

                stats.append({
                    "mean": round(grad.mean().item(), 4),
                    "std": round(grad.std().item(), 4),
                    "norm": round(torch.norm(grad).item(), 4)
                })

        return stats

    def diagnose(self, activation_stats: List[Dict[str, float]], gradient_stats: List[Dict[str, float]]) -> str:
        # Classify network health based on the stats
        # Return: 'dead_neurons', 'exploding_gradients', 'vanishing_gradients', or 'healthy'
        # Check in priority order (see problem description for thresholds)
        # 1. Dead neurons have the highest priority.
        if any(s["dead_fraction"] > 0.5 for s in activation_stats):
            return "dead_neurons"

        # 2. Exploding gradients.
        if any(s["norm"] > 1000 for s in gradient_stats):
            return "exploding_gradients"

        # 3. Vanishing gradients in the last Linear layer.
        if gradient_stats and gradient_stats[-1]["norm"] < 1e-5:
            return "vanishing_gradients"

        # 4. Activation standard deviation checks.
        if any(s["std"] < 0.1 for s in activation_stats):
            return "vanishing_gradients"

        if any(s["std"] > 10.0 for s in activation_stats):
            return "exploding_gradients"

        return "healthy"
