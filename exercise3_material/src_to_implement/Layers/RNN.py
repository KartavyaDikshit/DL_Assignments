import numpy as np
from .Base import Base
from .FullyConnected import FullyConnected
from .TanH import TanH
from .Sigmoid import Sigmoid

class RNN(Base):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.trainable = True
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.memorize = False
        
        self.fc_h = FullyConnected(input_size + hidden_size, hidden_size)
        self.fc_y = FullyConnected(hidden_size, output_size)
        
        self.tanh = TanH()
        self.sigmoid = Sigmoid()
        
        self.h_prev = None
        
        self.h_states = []
        self.x_states = []
        self.sigmoid_activations = []
        self.tanh_activations = []
        
        self._optimizer = None

    def forward(self, input_tensor):
        T = input_tensor.shape[0]
        if self.h_prev is None or not self.memorize:
            self.h_prev = np.zeros((1, self.hidden_size))
            
        self.h_states = [self.h_prev]
        self.x_states = []
        self.tanh_layers = []
        self.sigmoid_layers = []
        
        y_outputs = []
        
        h_t = self.h_prev
        for t in range(T):
            x_t = input_tensor[t:t+1, :]
            self.x_states.append(x_t)
            
            # Combine x_t and h_{t-1}
            combined = np.concatenate((x_t, h_t), axis=1)
            
            # Hidden state update
            h_raw = self.fc_h.forward(combined)
            tanh_layer = TanH()
            h_t = tanh_layer.forward(h_raw)
            self.tanh_layers.append(tanh_layer)
            self.h_states.append(h_t)
            
            # Output update
            y_raw = self.fc_y.forward(h_t)
            sigmoid_layer = Sigmoid()
            y_t = sigmoid_layer.forward(y_raw)
            self.sigmoid_layers.append(sigmoid_layer)
            y_outputs.append(y_t)
            
        self.h_prev = h_t
        return np.concatenate(y_outputs, axis=0)

    def backward(self, error_tensor):
        T = error_tensor.shape[0]
        grad_x = np.zeros((T, self.input_size))
        
        accum_grad_weights_h = np.zeros_like(self.fc_h.weights)
        accum_grad_weights_y = np.zeros_like(self.fc_y.weights)
        
        dh_next = np.zeros((1, self.hidden_size))
        
        for t in reversed(range(T)):
            # dy_t is error_tensor[t]
            dy_t = error_tensor[t:t+1, :]
            
            # Backprop through sigmoid
            dy_raw = self.sigmoid_layers[t].backward(dy_t)
            
            # Backprop through fc_y
            self.fc_y._input_tensor = np.concatenate((self.h_states[t+1], np.ones((1, 1))), axis=1)
            dh_from_y = self.fc_y.backward(dy_raw)
            accum_grad_weights_y += self.fc_y.gradient_weights
            
            # Combined gradient for h_t
            dh_total = dh_from_y + dh_next
            
            # Backprop through tanh
            dh_raw = self.tanh_layers[t].backward(dh_total)
            
            # Backprop through fc_h
            combined_input = np.concatenate((self.x_states[t], self.h_states[t]), axis=1)
            self.fc_h._input_tensor = np.concatenate((combined_input, np.ones((1, 1))), axis=1)
            d_combined = self.fc_h.backward(dh_raw)
            accum_grad_weights_h += self.fc_h.gradient_weights
            
            # Split d_combined into dx_t and dh_{t-1}
            grad_x[t:t+1, :] = d_combined[:, :self.input_size]
            dh_next = d_combined[:, self.input_size:]
            
        self.fc_h.gradient_weights = accum_grad_weights_h
        self.fc_y.gradient_weights = accum_grad_weights_y

        if self.optimizer:
            self.fc_h.weights = self.optimizer.calculate_update(self.fc_h.weights, self.fc_h.gradient_weights)
            self.fc_y.weights = self.optimizer.calculate_update(self.fc_y.weights, self.fc_y.gradient_weights)
            
        return grad_x

    def initialize(self, weights_initializer, bias_initializer):
        self.fc_h.initialize(weights_initializer, bias_initializer)
        self.fc_y.initialize(weights_initializer, bias_initializer)

    @property
    def weights(self):
        return self.fc_h.weights

    @weights.setter
    def weights(self, value):
        self.fc_h.weights = value

    @property
    def gradient_weights(self):
        return self.fc_h.gradient_weights
    
    @gradient_weights.setter
    def gradient_weights(self, value):
        self.fc_h.gradient_weights = value

    @property
    def optimizer(self):
        return self._optimizer

    @optimizer.setter
    def optimizer(self, value):
        self._optimizer = value
        # We don't set it directly on sub-layers because we manage updates in backward to accumulate gradients
        # Wait, if I set it on sub-layers, they will update on every backward call.
        # But RNN backward calls sub-layer backward multiple times (once per time step).
        # We should accumulate gradients across time steps and update once.
        # So we keep sub-layer optimizer as None.
        self.fc_h.optimizer = None
        self.fc_y.optimizer = None
