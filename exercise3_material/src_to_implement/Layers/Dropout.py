import numpy as np
from .Base import Base

class Dropout(Base):
    def __init__(self, probability):
        super().__init__()
        self.probability = probability
        self.mask = None

    def forward(self, input_tensor):
        if not self.testing_phase:
            self.mask = (np.random.random(input_tensor.shape) < self.probability)
            return (input_tensor * self.mask) / self.probability
        return input_tensor

    def backward(self, error_tensor):
        if not self.testing_phase:
            return (error_tensor * self.mask) / self.probability
        return error_tensor
