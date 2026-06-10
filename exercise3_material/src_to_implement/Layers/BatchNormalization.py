import numpy as np
from .Base import Base

class BatchNormalization(Base):
    def __init__(self, channels):
        super().__init__()
        self.trainable = True
        self.channels = channels
        self.weights = np.ones(channels) # gamma
        self.bias = np.zeros(channels)   # beta
        
        self.running_mean = None
        self.running_var = None
        self.momentum = 0.8
        
        self.optimizer = None
        self.bias_optimizer = None
        
        self.input_tensor = None
        self.input_tensor_reshaped = None
        self.norm_tensor = None
        self.mean = None
        self.var = None
        self.eps = 1e-10

    def initialize(self, weights_initializer, bias_initializer):
        self.weights = weights_initializer.initialize((self.channels,), self.channels, self.channels)
        self.bias = bias_initializer.initialize((self.channels,), self.channels, self.channels)

    def forward(self, input_tensor):
        self.input_tensor = input_tensor
        reshaped = self.reformat(input_tensor)
        self.input_tensor_reshaped = reshaped
        
        if not self.testing_phase:
            self.mean = np.mean(reshaped, axis=0)
            self.var = np.var(reshaped, axis=0)
            
            if self.running_mean is None:
                self.running_mean = self.mean
                self.running_var = self.var
            else:
                self.running_mean = self.momentum * self.running_mean + (1 - self.momentum) * self.mean
                self.running_var = self.momentum * self.running_var + (1 - self.momentum) * self.var
            
            mean = self.mean
            var = self.var
        else:
            mean = self.running_mean
            var = self.running_var
            
        self.norm_tensor = (reshaped - mean) / np.sqrt(var + self.eps)
        output = self.weights * self.norm_tensor + self.bias
        return self.reformat(output)

    def backward(self, error_tensor):
        error_tensor_reshaped = self.reformat(error_tensor)
        
        self._gradient_weights = np.sum(error_tensor_reshaped * self.norm_tensor, axis=0)
        self._gradient_bias = np.sum(error_tensor_reshaped, axis=0)
        
        if self.optimizer:
            self.weights = self.optimizer.calculate_update(self.weights, self._gradient_weights)
        if self.bias_optimizer:
            self.bias = self.bias_optimizer.calculate_update(self.bias, self._gradient_bias)
            
        # Error for input tensor (from DL lab helpers/formulas)
        m = self.input_tensor_reshaped.shape[0]
        grad_norm = error_tensor_reshaped * self.weights
        grad_var = np.sum(grad_norm * (self.input_tensor_reshaped - self.mean) * (-0.5) * (self.var + self.eps)**(-1.5), axis=0)
        grad_mean = np.sum(grad_norm * (-1) / np.sqrt(self.var + self.eps), axis=0) + grad_var * np.sum(-2 * (self.input_tensor_reshaped - self.mean), axis=0) / m
        
        grad_input = grad_norm / np.sqrt(self.var + self.eps) + grad_var * 2 * (self.input_tensor_reshaped - self.mean) / m + grad_mean / m
        
        return self.reformat(grad_input)

    def reformat(self, tensor):
        if len(tensor.shape) == 4:
            # (B, C, H, W) -> (B, H, W, C) -> (B*H*W, C)
            B, C, H, W = tensor.shape
            self.orig_shape = (B, C, H, W)
            return tensor.transpose(0, 2, 3, 1).reshape(-1, C)
        elif len(tensor.shape) == 2 and hasattr(self, 'orig_shape') and self.orig_shape is not None:
            # (B*H*W, C) -> (B, H, W, C) -> (B, C, H, W)
            B, C, H, W = self.orig_shape
            return tensor.reshape(B, H, W, C).transpose(0, 3, 1, 2)
        else:
            return tensor

    @property
    def gradient_weights(self):
        return self._gradient_weights

    @property
    def gradient_bias(self):
        return self._gradient_bias
