import numpy as np
from .Base import BaseLayer

class FullyConnected(BaseLayer):
    def __init__(self, input_size, output_size):
        super().__init__()
        self.trainable = True
        self.input_size = input_size
        self.output_size = output_size
        # weights size: (input_size + 1, output_size) to include bias
        # initialized between 0 and 1
        self.weights = np.random.rand(self.input_size + 1, self.output_size)
        self.optimizer = None
        self._input_tensor = None
        self.gradient_weights = None

    def forward(self, input_tensor):
        # input_tensor: (batch_size, input_size)
        batch_size = input_tensor.shape[0]
        # append ones for bias
        bias_col = np.ones((batch_size, 1))
        self._input_tensor = np.hstack((input_tensor, bias_col))
        return self._input_tensor @ self.weights

    def backward(self, error_tensor):
        # error_tensor: (batch_size, output_size)
        # gradient w.r.t weights: input.T @ error
        self.gradient_weights = self._input_tensor.T @ error_tensor
        
        if self.optimizer:
            self.weights = self.optimizer.calculate_update(self.weights, self.gradient_weights)
            
        # gradient w.r.t input: error @ weights.T (without bias row)
        return error_tensor @ self.weights[:-1, :].T
