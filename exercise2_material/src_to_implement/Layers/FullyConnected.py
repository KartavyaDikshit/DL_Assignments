import numpy as np
from .Base import BaseLayer

class FullyConnected(BaseLayer):
    def __init__(self, input_size, output_size):
        super().__init__()
        self.trainable = True
        self.input_size = input_size
        self.output_size = output_size
        self.weights = np.random.rand(self.input_size + 1, self.output_size)
        self.optimizer = None
        self._input_tensor = None
        self.gradient_weights = None

    def forward(self, input_tensor):
        batch_size = input_tensor.shape[0]
        bias_col = np.ones((batch_size, 1))
        self._input_tensor = np.hstack((input_tensor, bias_col))
        return self._input_tensor @ self.weights

    def backward(self, error_tensor):
        self.gradient_weights = self._input_tensor.T @ error_tensor
        
        if self.optimizer:
            self.weights = self.optimizer.calculate_update(self.weights, self.gradient_weights)
            
        return error_tensor @ self.weights[:-1, :].T

    def initialize(self, weights_initializer, bias_initializer):
        # weights_initializer.initialize(shape, fan_in, fan_out)
        # bias_initializer.initialize(shape, fan_in, fan_out)
        self.weights[:-1, :] = weights_initializer.initialize((self.input_size, self.output_size), self.input_size, self.output_size)
        self.weights[-1, :] = bias_initializer.initialize((1, self.output_size), self.input_size, self.output_size)
