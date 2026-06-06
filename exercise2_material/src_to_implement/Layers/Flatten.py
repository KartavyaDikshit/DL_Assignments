import numpy as np
from .Base import BaseLayer

class Flatten(BaseLayer):
    def __init__(self):
        super().__init__()
        self._input_shape = None

    def forward(self, input_tensor):
        self._input_shape = input_tensor.shape
        # input_tensor: (batch, channels, h, w) or (batch, channels, length)
        # flatten everything except batch
        batch_size = input_tensor.shape[0]
        return input_tensor.reshape(batch_size, -1)

    def backward(self, error_tensor):
        return error_tensor.reshape(self._input_shape)
