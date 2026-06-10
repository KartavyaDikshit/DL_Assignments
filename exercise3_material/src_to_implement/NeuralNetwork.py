import copy
import numpy as np

class NeuralNetwork:
    def __init__(self, optimizer, weights_initializer, bias_initializer):
        self.optimizer = optimizer
        self.weights_initializer = weights_initializer
        self.bias_initializer = bias_initializer
        self.loss = []
        self.layers = []
        self.data_layer = None
        self.loss_layer = None
        self.label_tensor = None
        self._phase = False

    @property
    def phase(self):
        return self._phase

    @phase.setter
    def phase(self, value):
        self._phase = value
        for layer in self.layers:
            layer.testing_phase = value

    def forward(self):
        input_tensor, self.label_tensor = self.data_layer.next()
        out = input_tensor
        reg_loss = 0
        for layer in self.layers:
            layer.testing_phase = self.phase
            out = layer.forward(out)
            if layer.trainable and layer.optimizer and layer.optimizer.regularizer:
                reg_loss += layer.optimizer.regularizer.norm(layer.weights)
        
        data_loss = self.loss_layer.forward(out, self.label_tensor)
        self.loss.append(data_loss + reg_loss)
        return out

    def backward(self):
        error_tensor = self.loss_layer.backward(self.label_tensor)
        for layer in reversed(self.layers):
            error_tensor = layer.backward(error_tensor)

    def append_layer(self, layer):
        if layer.trainable:
            layer.optimizer = copy.deepcopy(self.optimizer)
            layer.initialize(self.weights_initializer, self.bias_initializer)
        self.layers.append(layer)

    def train(self, iterations):
        self.phase = False
        for _ in range(iterations):
            self.forward()
            self.backward()

    def test(self, input_tensor):
        self.phase = True
        out = input_tensor
        for layer in self.layers:
            out = layer.forward(out)
        return out
