import numpy as np
from .Base import BaseLayer

class SoftMax(BaseLayer):
    def __init__(self):
        super().__init__()
        self._pred = None

    def forward(self, input_tensor):
        # shift input linearly to negative domain
        shifted = input_tensor - np.max(input_tensor, axis=1, keepdims=True)
        exp_vals = np.exp(shifted)
        self._pred = exp_vals / np.sum(exp_vals, axis=1, keepdims=True)
        return self._pred

    def backward(self, error_tensor):
        return self._pred * (error_tensor - np.sum(error_tensor * self._pred, axis=1, keepdims=True))
