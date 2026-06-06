import numpy as np
from .Base import BaseLayer

class Pooling(BaseLayer):
    def __init__(self, stride_shape, pooling_shape):
        super().__init__()
        self.stride_shape = stride_shape
        self.pooling_shape = pooling_shape
        self._input_tensor = None
        self._max_indices = None

    def forward(self, input_tensor):
        self._input_tensor = input_tensor
        batch_size, channels, h, w = input_tensor.shape
        sh, sw = self.stride_shape
        ph, pw = self.pooling_shape
        
        out_h = (h - ph) // sh + 1
        out_w = (w - pw) // sw + 1
        
        output = np.zeros((batch_size, channels, out_h, out_w))
        self._max_indices = np.zeros((batch_size, channels, out_h, out_w, 2), dtype=int)
        
        for i in range(out_h):
            for j in range(out_w):
                h_start = i * sh
                h_end = h_start + ph
                w_start = j * sw
                w_end = w_start + pw
                
                window = input_tensor[:, :, h_start:h_end, w_start:w_end]
                # Reshape to (batch, channels, ph*pw) to find max
                reshaped_window = window.reshape(batch_size, channels, -1)
                max_indices_in_window = np.argmax(reshaped_window, axis=2)
                
                # Get max values
                output[:, :, i, j] = np.max(reshaped_window, axis=2)
                
                # Store indices for backward
                # max_indices_in_window is (batch, channels)
                h_idx = max_indices_in_window // pw
                w_idx = max_indices_in_window % pw
                self._max_indices[:, :, i, j, 0] = h_start + h_idx
                self._max_indices[:, :, i, j, 1] = w_start + w_idx
                
        return output

    def backward(self, error_tensor):
        batch_size, channels, out_h, out_w = error_tensor.shape
        gradient_input = np.zeros_like(self._input_tensor)
        
        for b in range(batch_size):
            for c in range(channels):
                for i in range(out_h):
                    for j in range(out_w):
                        hi, wi = self._max_indices[b, c, i, j]
                        gradient_input[b, c, hi, wi] += error_tensor[b, c, i, j]
                        
        return gradient_input
