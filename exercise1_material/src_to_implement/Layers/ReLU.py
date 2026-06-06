import numpy as np
from .Base import BaseLayer

class ReLU(BaseLayer):
    def __init__(self):
        super().__init__()
        self._input_tensor = None

    def forward(self, input_tensor):
        self._input_tensor = input_tensor
        return np.maximum(0, input_tensor)

    def backward(self, error_tensor):
        # derivative is 1 if input > 0, else 0
        return error_tensor * (self._input_tensor > 0)
