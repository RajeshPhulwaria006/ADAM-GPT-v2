import numpy as np
from numpy.typing import NDArray


class Solution:
    
    def sigmoid(self, z: NDArray[np.float64]) -> NDArray[np.float64]:
        # z is a 1D NumPy array
        # Formula: 1 / (1 + e^(-z))
        # return np.round(your_answer, 5)
        formula = lambda x: 1 / (1 + np.exp(-x))
        result = []
        for i in z:
            result.append(round(formula(i), 5))
        
        return np.array(result)

    def relu(self, z: NDArray[np.float64]) -> NDArray[np.float64]:
        # z is a 1D NumPy array
        # Formula: max(0, z) element-wise
        result = []
        for i in z:
            result.append(round(max(0.0, i), 5))

        return np.array(result)