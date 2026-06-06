import numpy as np

class CrossEntropyLoss:
    def __init__(self):
        self._pred = None

    def forward(self, prediction_tensor, label_tensor):
        self._pred = prediction_tensor
        # ylog(y')
        return -np.sum(label_tensor * np.log(prediction_tensor + np.finfo(float).eps))

    def backward(self, label_tensor):
        return -(label_tensor / (self._pred + np.finfo(float).eps))
