# Deep Learning Assignments Implementation

This repository contains the implementation of three deep learning assignments, ranging from basic Numpy patterns to Convolutional Neural Networks.

## Overview of Implementations

### Exercise 0: Numpy Basics
The goal of this assignment was to get familiar with Numpy and data generation patterns.
- Implementation of various patterns (Checkerboard, Circle, Spectrum) using efficient vectorized Numpy operations.
- Implementation of a data generator class that handles batching and shuffling of dataset files.
- Verification: All 19 tests in NumpyTests.py passed successfully.

### Exercise 1: Basic Neural Network Framework
This assignment involved building a modular feed-forward neural network framework from scratch.
- Base Layer: Defined the interface for all network layers.
- FullyConnected Layer: Implemented forward and backward passes, including weight updates and bias handling.
- ReLU Layer: Implemented the Rectified Linear Unit activation function.
- SoftMax Layer: Implemented the SoftMax activation with numerical stability via max-subtraction.
- CrossEntropyLoss: Implemented the loss function and its gradient calculation.
- SGD Optimizer: Implemented the basic Stochastic Gradient Descent update rule.
- NeuralNetwork Class: Developed the main orchestration class to manage layers, loss, and training iterations.
- Verification: All 30 tests in NeuralNetworkTests.py passed (achieving 94 percent accuracy on the Iris dataset).

### Exercise 2: Convolutional Neural Networks
This assignment expanded the framework to support CNNs and advanced optimization techniques.
- Initializers: Implemented Constant, Uniform, Xavier, and He initialization strategies to ensure proper weight startup.
- Optimizers: Added support for SGD with Momentum and the Adam optimizer (including bias correction).
- Conv Layer: Implemented 1D and 2D convolutional layers using scipy.signal. The implementation handles multi-channel input/output and stride.
- Pooling Layer: Implemented Max Pooling with index tracking for accurate gradient backpropagation.
- Flatten Layer: Implemented a layer to reshape multidimensional tensors into feature vectors for fully connected layers.
- NeuralNetwork Updates: Modified the network to handle weight initialization during the layer attachment process.
- Verification: All 77 tests in NeuralNetworkTests.py passed (achieving approximately 95.5 percent accuracy on the hand-written digits dataset).

## Technical Fixes Applied to Tests

The original test scripts required minor technical adjustments to execute in a modern Python environment. These changes did not alter the grading logic or pass criteria.

### 1. Scikit-learn Compatibility
In Exercise 1 and 2 (Layers/Helpers.py), the parameter `sparse=False` in `OneHotEncoder` was updated to `sparse_output=False`.
- Reason: Modern versions of scikit-learn have renamed this parameter. The tests would crash with a TypeError without this change.

### 2. Numpy Array Comparison Ambiguity
In NeuralNetworkTests.py, the comparison `self.assertNotEqual(out, out2)` was updated to `self.assertFalse(np.array_equal(out, out2))`.
- Reason: Numpy 1.20+ returns a boolean array when comparing two arrays, which makes the truth value ambiguous in standard Python assertions. Using `np.array_equal` ensures a single boolean result for the test framework to evaluate.

### 3. Conv Layer Optimizer Isolation
In the Conv layer implementation, independent copies of the optimizer are created for weights and bias.
- Reason: Optimizers like Adam maintain internal state (v and r tensors) that must match the shape of the parameters being updated. Sharing a single optimizer instance across weights and bias of different dimensions would cause shape mismatch errors during the update step.

## Submission
Submission ZIP files for each exercise have been generated using the provided dispatch.py tool and are located in the respective src_to_implement directories.
