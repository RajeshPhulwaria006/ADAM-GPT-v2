import numpy as np
from typing import Tuple, List


class Solution:
    def batch_norm(self, 
        x: List[List[float]], gamma: List[float], 
        beta: List[float],
        running_mean: List[float],
        running_var: List[float],
        momentum: float, eps: float, training: bool
    ) -> Tuple[List[List[float]], List[float], List[float]]:
        # During training: normalize using batch statistics, then update running stats
        # During inference: normalize using running stats (no batch stats needed)
        # Apply affine transform: y = gamma * x_hat + beta
        # Return (y, running_mean, running_var), all rounded to 4 decimals as lists
        x = np.asarray(x, dtype=float)
        gamma = np.asarray(gamma, dtype=float)
        beta = np.asarray(beta, dtype=float)
        running_mean = np.asarray(running_mean, dtype=float)
        running_var = np.asarray(running_var, dtype=float)

        if training:
            # Compute batch statistics feature-wise
            batch_mean = np.mean(x, axis=0)
            batch_var = np.var(x, axis=0)

            # Update running statistics
            running_mean = ((1 - momentum) * running_mean + momentum * batch_mean)
            running_var = ((1 - momentum) * running_var + momentum * batch_var)

            mean, var = batch_mean, batch_var
        else:
            # Use stored statistics during inference
            mean, var = running_mean, running_var

        # Normalize, scale, and shift
        x_hat = (x - mean) / np.sqrt(var + eps)
        y = gamma * x_hat + beta

        # Return rounded Python lists
        return (
            np.round(y, 4).tolist(),
            np.round(running_mean, 4).tolist(),
            np.round(running_var, 4).tolist()
        )
