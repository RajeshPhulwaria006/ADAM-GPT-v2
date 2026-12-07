class Solution:
    def get_minimizer(self, iterations: int, learning_rate: float, init: int) -> float:
        # Objective function: f(x) = x^2
        # Derivative:         f'(x) = 2x
        def f(x):
            return 2 * x;
        # Update rule:        x = x - learning_rate * f'(x)
        x = init
        for i in range(iterations):
            d_x = f(x)
            x = x - learning_rate * d_x
        # Round final answer to 5 decimal places
        return round(x, 5)
