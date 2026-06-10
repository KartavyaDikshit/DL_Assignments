import numpy as np
from .Base import Base
from .FullyConnected import FullyConnected
from .TanH import TanH
from .Sigmoid import Sigmoid

class LSTM(Base):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.trainable = True
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.memorize = False
        
        self.fc_gates = FullyConnected(input_size + hidden_size, 4 * hidden_size)
        self.fc_y = FullyConnected(hidden_size, output_size)
        
        self.h_prev = None
        self.c_prev = None
        
        self.h_states = []
        self.c_states = []
        self.x_states = []
        self.gate_states = [] # (i, f, o, c_tilde)
        self.sigmoid_layers_y = []
        
        self._optimizer = None

    def forward(self, input_tensor):
        T = input_tensor.shape[0]
        if self.h_prev is None or not self.memorize:
            self.h_prev = np.zeros((1, self.hidden_size))
            self.c_prev = np.zeros((1, self.hidden_size))
            
        self.h_states = [self.h_prev]
        self.c_states = [self.c_prev]
        self.x_states = []
        self.gate_states = []
        self.sigmoid_layers_y = []
        
        y_outputs = []
        h_t = self.h_prev
        c_t = self.c_prev
        
        for t in range(T):
            x_t = input_tensor[t:t+1, :]
            self.x_states.append(x_t)
            
            combined = np.concatenate((x_t, h_t), axis=1)
            gates_raw = self.fc_gates.forward(combined)
            
            i_t_raw = gates_raw[:, 0:self.hidden_size]
            f_t_raw = gates_raw[:, self.hidden_size:2*self.hidden_size]
            o_t_raw = gates_raw[:, 2*self.hidden_size:3*self.hidden_size]
            c_tilde_raw = gates_raw[:, 3*self.hidden_size:]
            
            i_t = 1 / (1 + np.exp(-i_t_raw))
            f_t = 1 / (1 + np.exp(-f_t_raw))
            o_t = 1 / (1 + np.exp(-o_t_raw))
            c_tilde = np.tanh(c_tilde_raw)
            
            self.gate_states.append((i_t, f_t, o_t, c_tilde))
            
            c_t = f_t * self.c_states[-1] + i_t * c_tilde
            self.c_states.append(c_t)
            
            h_t = o_t * np.tanh(c_t)
            self.h_states.append(h_t)
            
            y_raw = self.fc_y.forward(h_t)
            sigmoid_layer_y = Sigmoid()
            y_t = sigmoid_layer_y.forward(y_raw)
            self.sigmoid_layers_y.append(sigmoid_layer_y)
            y_outputs.append(y_t)
            
        self.h_prev = h_t
        self.c_prev = c_t
        return np.concatenate(y_outputs, axis=0)

    def backward(self, error_tensor):
        T = error_tensor.shape[0]
        grad_x = np.zeros((T, self.input_size))
        
        accum_grad_weights_gates = np.zeros_like(self.fc_gates.weights)
        accum_grad_weights_y = np.zeros_like(self.fc_y.weights)
        
        dh_next = np.zeros((1, self.hidden_size))
        dc_next = np.zeros((1, self.hidden_size))
        
        for t in reversed(range(T)):
            dy_t = error_tensor[t:t+1, :]
            dy_raw = self.sigmoid_layers_y[t].backward(dy_t)
            
            self.fc_y._input_tensor = np.concatenate((self.h_states[t+1], np.ones((1, 1))), axis=1)
            dh_from_y = self.fc_y.backward(dy_raw)
            accum_grad_weights_y += self.fc_y.gradient_weights
            
            dh_total = dh_from_y + dh_next
            
            i_t, f_t, o_t, c_tilde = self.gate_states[t]
            tanh_c_t = np.tanh(self.c_states[t+1])
            
            do_t = dh_total * tanh_c_t
            dtanh_c_t = dh_total * o_t
            dc_t = dtanh_c_t * (1 - tanh_c_t**2) + dc_next
            
            df_t = dc_t * self.c_states[t]
            di_t = dc_t * c_tilde
            dc_tilde = dc_t * i_t
            
            di_raw = di_t * i_t * (1 - i_t)
            df_raw = df_t * f_t * (1 - f_t)
            do_raw = do_t * o_t * (1 - o_t)
            dc_tilde_raw = dc_tilde * (1 - c_tilde**2)
            
            dgates_raw = np.concatenate((di_raw, df_raw, do_raw, dc_tilde_raw), axis=1)
            
            combined_input = np.concatenate((self.x_states[t], self.h_states[t]), axis=1)
            self.fc_gates._input_tensor = np.concatenate((combined_input, np.ones((1, 1))), axis=1)
            d_combined = self.fc_gates.backward(dgates_raw)
            accum_grad_weights_gates += self.fc_gates.gradient_weights
            
            grad_x[t:t+1, :] = d_combined[:, :self.input_size]
            dh_next = d_combined[:, self.input_size:]
            dc_next = dc_t * f_t
            
        self.fc_gates.gradient_weights = accum_grad_weights_gates
        self.fc_y.gradient_weights = accum_grad_weights_y

        if self.optimizer:
            self.fc_gates.weights = self.optimizer.calculate_update(self.fc_gates.weights, self.fc_gates.gradient_weights)
            self.fc_y.weights = self.optimizer.calculate_update(self.fc_y.weights, self.fc_y.gradient_weights)
            
        return grad_x

    def initialize(self, weights_initializer, bias_initializer):
        self.fc_gates.initialize(weights_initializer, bias_initializer)
        self.fc_y.initialize(weights_initializer, bias_initializer)

    @property
    def weights(self):
        return self.fc_gates.weights

    @weights.setter
    def weights(self, value):
        self.fc_gates.weights = value

    @property
    def gradient_weights(self):
        return self.fc_gates.gradient_weights

    @gradient_weights.setter
    def gradient_weights(self, value):
        self.fc_gates.gradient_weights = value

    @property
    def optimizer(self):
        return self._optimizer

    @optimizer.setter
    def optimizer(self, value):
        self._optimizer = value
        self.fc_gates.optimizer = None
        self.fc_y.optimizer = None
