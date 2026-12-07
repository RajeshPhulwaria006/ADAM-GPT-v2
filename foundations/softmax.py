import numpy as np
from numpy.typing import NDArray


class Solution:

    def softmax(self, z: NDArray[np.float64]) -> NDArray[np.float64]:
        # z is a 1D NumPy array of logits
        # Hint: subtract max(z) for numerical stability before computing exp
        den = np.sum(np.exp(z - np.max(z)))
        ans = []
        for i in z:
            ans.append(np.exp(i - np.max(z)) / den)
        # return np.round(your_answer, 4)
        return np.round(ans, 4)
