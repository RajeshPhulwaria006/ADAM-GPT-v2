import torch
import torch.nn as nn
import math
from typing import List


class Solution:

    def xavier_init(self, fan_in: int, fan_out: int) -> List[List[float]]:
        # Return a (fan_out x fan_in) weight matrix using Xavier/Glorot normal initialization
        # Use torch.manual_seed(0) for reproducibility
        # Round to 4 decimal places and return as nested list
        torch.manual_seed(0)

        std = math.sqrt(2.0 / (fan_in + fan_out))
        W = torch.randn(fan_out, fan_in) * std

        return [
            [round(v, 4) for v in row]
            for row in W.tolist()
        ]

    def kaiming_init(self, fan_in: int, fan_out: int) -> List[List[float]]:
        # Return a (fan_out x fan_in) weight matrix using Kaiming/He normal initialization (for ReLU)
        # Use torch.manual_seed(0) for reproducibility
        # Round to 4 decimal places and return as nested list
        torch.manual_seed(0)

        std = math.sqrt(2.0 / fan_in)
        W = torch.randn(fan_out, fan_in) * std

        return [
            [round(v, 4) for v in row]
            for row in W.tolist()
        ]


    def check_activations(self, num_layers: int, input_dim: int, hidden_dim: int, init_type: str) -> List[float]:
        # Use torch.manual_seed(0) once at the start.
        # Sample all weights in layer order with torch.randn(out_dim, in_dim) * std:
        # first (hidden_dim, input_dim), then (hidden_dim, hidden_dim).
        # Keep weights unrounded; do not call the init helpers, which reset the seed.
        # Then sample x = torch.randn(1, input_dim) without resetting the seed.
        # Apply x = torch.relu(x @ W.T) at every layer, with no biases.
        # Return the std of activations after each layer, rounded to 2 decimals.
        # Use round(x.std().item(), 2) with PyTorch's default sample std.
        torch.manual_seed(0)

        init_type = init_type.lower()

        if init_type == "xavier":
            first_std = math.sqrt(2.0 / (input_dim + hidden_dim))
            hidden_std = math.sqrt(2.0 / (hidden_dim + hidden_dim))

        elif init_type == "kaiming":
            first_std = math.sqrt(2.0 / input_dim)
            hidden_std = math.sqrt(2.0 / hidden_dim)

        elif init_type == "random":
            first_std = 1.0
            hidden_std = 1.0

        else:
            raise ValueError("init_type must be xavier, kaiming, or random")

        # Generate all weights first, in layer order.
        weights = []

        for i in range(num_layers):
            in_dim = input_dim if i == 0 else hidden_dim
            std = first_std if i == 0 else hidden_std

            W = torch.randn(hidden_dim, in_dim) * std
            weights.append(W)

        # Sample input after all weights, using the same random stream.
        x = torch.randn(1, input_dim)

        # Forward pass: linear transformation followed by ReLU.
        activations = []

        for W in weights:
            x = torch.relu(x @ W.T)
            activations.append(round(x.std().item(), 2))

        return activations
