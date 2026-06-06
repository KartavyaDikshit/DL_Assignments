import numpy as np
from scipy import signal
from .Base import BaseLayer
import copy

class Conv(BaseLayer):
    def __init__(self, stride_shape, kernel_shape, num_kernels):
        super().__init__()
        self.trainable = True
        self.stride_shape = stride_shape
        self.kernel_shape = kernel_shape
        self.num_kernels = num_kernels
        
        # weights: (num_kernels, channels, h, w) or (num_kernels, channels, l)
        self.weights = np.random.rand(num_kernels, *kernel_shape)
        self.bias = np.random.rand(num_kernels)
        
        self._optimizer = None
        self._weights_optimizer = None
        self._bias_optimizer = None
        self._input_tensor = None
        self.gradient_weights = None
        self.gradient_bias = None

    @property
    def optimizer(self):
        return self._optimizer

    @optimizer.setter
    def optimizer(self, opt):
        self._optimizer = opt
        self._weights_optimizer = copy.deepcopy(opt)
        self._bias_optimizer = copy.deepcopy(opt)

    def forward(self, input_tensor):
        self._input_tensor = input_tensor
        batch_size = input_tensor.shape[0]
        channels = input_tensor.shape[1]
        
        if len(self.kernel_shape) == 3: # 2D
            h, w = input_tensor.shape[2], input_tensor.shape[3]
            kh, kw = self.kernel_shape[1], self.kernel_shape[2]
            sh, sw = self.stride_shape
            
            # Output size with 'same' padding
            out_h = int(np.ceil(h / sh))
            out_w = int(np.ceil(w / sw))
            
            output = np.zeros((batch_size, self.num_kernels, out_h, out_w))
            
            for b in range(batch_size):
                for k in range(self.num_kernels):
                    res = np.zeros((h, w))
                    for c in range(channels):
                        res += signal.correlate(input_tensor[b, c], self.weights[k, c], mode='same')
                    output[b, k] = res[::sh, ::sw] + self.bias[k]
                    
        else: # 1D
            l = input_tensor.shape[2]
            kl = self.kernel_shape[1]
            sl = self.stride_shape[0]
            
            out_l = int(np.ceil(l / sl))
            output = np.zeros((batch_size, self.num_kernels, out_l))
            
            for b in range(batch_size):
                for k in range(self.num_kernels):
                    res = np.zeros(l)
                    for c in range(channels):
                        res += signal.correlate(input_tensor[b, c], self.weights[k, c], mode='same')
                    output[b, k] = res[::sl] + self.bias[k]
                    
        return output

    def backward(self, error_tensor):
        batch_size = self._input_tensor.shape[0]
        channels = self._input_tensor.shape[1]
        
        if len(self.kernel_shape) == 3: # 2D
            h, w = self._input_tensor.shape[2], self._input_tensor.shape[3]
            sh, sw = self.stride_shape
            upsampled_error = np.zeros((batch_size, self.num_kernels, h, w))
            upsampled_error[:, :, ::sh, ::sw] = error_tensor
            
            kh, kw = self.kernel_shape[1], self.kernel_shape[2]
            self.gradient_weights = np.zeros_like(self.weights)
            self.gradient_bias = np.sum(error_tensor, axis=(0, 2, 3))
            
            gradient_input = np.zeros_like(self._input_tensor)
            
            pad_h = kh // 2
            pad_w = kw // 2
            
            for b in range(batch_size):
                for k in range(self.num_kernels):
                    for c in range(channels):
                        padded_input = np.pad(self._input_tensor[b, c], ((pad_h, kh - 1 - pad_h), (pad_w, kw - 1 - pad_w)))
                        self.gradient_weights[k, c] += signal.correlate(padded_input, upsampled_error[b, k], mode='valid')
                        gradient_input[b, c] += signal.convolve(upsampled_error[b, k], self.weights[k, c], mode='same')
                        
        else: # 1D
            l = self._input_tensor.shape[2]
            sl = self.stride_shape[0]
            upsampled_error = np.zeros((batch_size, self.num_kernels, l))
            upsampled_error[:, :, ::sl] = error_tensor
            
            kl = self.kernel_shape[1]
            self.gradient_weights = np.zeros_like(self.weights)
            self.gradient_bias = np.sum(error_tensor, axis=(0, 2))
            gradient_input = np.zeros_like(self._input_tensor)
            
            pad_l = kl // 2
            
            for b in range(batch_size):
                for k in range(self.num_kernels):
                    for c in range(channels):
                        padded_input = np.pad(self._input_tensor[b, c], (pad_l, kl - 1 - pad_l))
                        self.gradient_weights[k, c] += signal.correlate(padded_input, upsampled_error[b, k], mode='valid')
                        gradient_input[b, c] += signal.convolve(upsampled_error[b, k], self.weights[k, c], mode='same')

        if self._optimizer:
            self.weights = self._weights_optimizer.calculate_update(self.weights, self.gradient_weights)
            self.bias = self._bias_optimizer.calculate_update(self.bias, self.gradient_bias)
            
        return gradient_input

    def initialize(self, weights_initializer, bias_initializer):
        fan_in = np.prod(self.kernel_shape)
        fan_out = self.num_kernels * np.prod(self.kernel_shape[1:])
        self.weights = weights_initializer.initialize(self.weights.shape, fan_in, fan_out)
        self.bias = bias_initializer.initialize(self.bias.shape, fan_in, fan_out)
