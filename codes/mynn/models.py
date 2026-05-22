from .op import *
import pickle
import numpy as np

class Flatten(Layer):
    def __init__(self):
        super().__init__()
        self.input_shape = None
        self.optimizable = False

    def __call__(self, X):
        return self.forward(X)

    def forward(self, X):
        self.input_shape = X.shape
        return X.reshape(X.shape[0], -1)

    def backward(self, loss_grad):
        return loss_grad.reshape(self.input_shape)

class Model_MLP(Layer):
    """
    A model with linear layers. We provied you with this example about a structure of a model.
    """
    def __init__(self, size_list=None, act_func=None, lambda_list=None):
        self.size_list = size_list
        self.act_func = act_func

        if size_list is not None and act_func is not None:
            self.layers = []
            for i in range(len(size_list) - 1):
                layer = Linear(in_dim=size_list[i], out_dim=size_list[i + 1])
                if lambda_list is not None:
                    layer.weight_decay = True
                    layer.weight_decay_lambda = lambda_list[i]
                if act_func == 'Logistic':
                    raise NotImplementedError
                elif act_func == 'ReLU':
                    layer_f = ReLU()
                self.layers.append(layer)
                if i < len(size_list) - 2:
                    self.layers.append(layer_f)

    def __call__(self, X):
        return self.forward(X)

    def forward(self, X):
        assert self.size_list is not None and self.act_func is not None, 'Model has not initialized yet. Use model.load_model to load a model or create a new model with size_list and act_func offered.'
        outputs = X
        for layer in self.layers:
            outputs = layer(outputs)
        return outputs

    def backward(self, loss_grad):
        grads = loss_grad
        for layer in reversed(self.layers):
            grads = layer.backward(grads)
        return grads

    def load_model(self, param_list):
        with open(param_list, 'rb') as f:
            param_list = pickle.load(f)
        self.size_list = param_list[0]
        self.act_func = param_list[1]

        for i in range(len(self.size_list) - 1):
            self.layers = []
            for i in range(len(self.size_list) - 1):
                layer = Linear(in_dim=self.size_list[i], out_dim=self.size_list[i + 1])
                layer.W = param_list[i + 2]['W']
                layer.b = param_list[i + 2]['b']
                layer.params['W'] = layer.W
                layer.params['b'] = layer.b
                layer.weight_decay = param_list[i + 2]['weight_decay']
                layer.weight_decay_lambda = param_list[i+2]['lambda']
                if self.act_func == 'Logistic':
                    raise NotImplemented
                elif self.act_func == 'ReLU':
                    layer_f = ReLU()
                self.layers.append(layer)
                if i < len(self.size_list) - 2:
                    self.layers.append(layer_f)
        
    def save_model(self, save_path):
        param_list = [self.size_list, self.act_func]
        for layer in self.layers:
            if layer.optimizable:
                param_list.append({'W' : layer.params['W'], 'b' : layer.params['b'], 'weight_decay' : layer.weight_decay, 'lambda' : layer.weight_decay_lambda})
        
        with open(save_path, 'wb') as f:
            pickle.dump(param_list, f)
        

class Model_CNN(Layer):
    """
    A model with conv2D layers. Implement it using the operators you have written in op.py
    """
    def __init__(self, in_shape=(1, 28, 28), channels=8, hidden=64, max_classes=10, weight_decay_lambda=1e-4):
        self.in_shape = in_shape
        self.channels = channels
        self.hidden = hidden
        self.max_classes = max_classes
        self.weight_decay_lambda = weight_decay_lambda
        self.layers = []
        if in_shape is not None:
            _, height, width = in_shape
            conv = conv2D(
                in_channels=in_shape[0],
                out_channels=channels,
                kernel_size=3,
                stride=2,
                padding=1,
                weight_decay=True,
                weight_decay_lambda=weight_decay_lambda,
            )
            out_h = (height + 2 * conv.padding - conv.kernel_size) // conv.stride + 1
            out_w = (width + 2 * conv.padding - conv.kernel_size) // conv.stride + 1
            self.layers = [
                conv,
                ReLU(),
                Flatten(),
                Linear(channels * out_h * out_w, hidden, weight_decay=True, weight_decay_lambda=weight_decay_lambda),
                ReLU(),
                Linear(hidden, max_classes, weight_decay=True, weight_decay_lambda=weight_decay_lambda),
            ]

    def __call__(self, X):
        return self.forward(X)

    def forward(self, X):
        if X.ndim == 2:
            X = X.reshape(X.shape[0], *self.in_shape)
        outputs = X
        for layer in self.layers:
            outputs = layer(outputs)
        return outputs

    def backward(self, loss_grad):
        grads = loss_grad
        for layer in reversed(self.layers):
            grads = layer.backward(grads)
        return grads
    
    def load_model(self, param_list):
        with open(param_list, 'rb') as f:
            state = pickle.load(f)
        self.__init__(
            in_shape=state['in_shape'],
            channels=state['channels'],
            hidden=state['hidden'],
            max_classes=state['max_classes'],
            weight_decay_lambda=state.get('weight_decay_lambda', 1e-4),
        )
        opt_layers = [layer for layer in self.layers if layer.optimizable]
        for layer, saved in zip(opt_layers, state['params']):
            layer.W[...] = saved['W']
            layer.b[...] = saved['b']
            layer.weight_decay = saved['weight_decay']
            layer.weight_decay_lambda = saved['lambda']
        
    def save_model(self, save_path):
        state = {
            'model': 'Model_CNN',
            'in_shape': self.in_shape,
            'channels': self.channels,
            'hidden': self.hidden,
            'max_classes': self.max_classes,
            'weight_decay_lambda': self.weight_decay_lambda,
            'params': [],
        }
        for layer in self.layers:
            if layer.optimizable:
                state['params'].append({
                    'W': layer.params['W'],
                    'b': layer.params['b'],
                    'weight_decay': layer.weight_decay,
                    'lambda': layer.weight_decay_lambda,
                })
        with open(save_path, 'wb') as f:
            pickle.dump(state, f)


class Model_CNN2(Layer):
    """
    A slightly deeper CNN used for comparison experiments.
    Architecture: Conv-ReLU-Conv-ReLU-Flatten-Linear-ReLU-Linear.
    """
    def __init__(self, in_shape=(1, 28, 28), channels1=8, channels2=16, hidden=64, max_classes=10, weight_decay_lambda=1e-4):
        self.in_shape = in_shape
        self.channels1 = channels1
        self.channels2 = channels2
        self.hidden = hidden
        self.max_classes = max_classes
        self.weight_decay_lambda = weight_decay_lambda
        self.layers = []
        if in_shape is not None:
            _, height, width = in_shape
            conv1 = conv2D(
                in_channels=in_shape[0],
                out_channels=channels1,
                kernel_size=3,
                stride=2,
                padding=1,
                weight_decay=True,
                weight_decay_lambda=weight_decay_lambda,
            )
            h1 = (height + 2 * conv1.padding - conv1.kernel_size) // conv1.stride + 1
            w1 = (width + 2 * conv1.padding - conv1.kernel_size) // conv1.stride + 1
            conv2 = conv2D(
                in_channels=channels1,
                out_channels=channels2,
                kernel_size=3,
                stride=2,
                padding=1,
                weight_decay=True,
                weight_decay_lambda=weight_decay_lambda,
            )
            h2 = (h1 + 2 * conv2.padding - conv2.kernel_size) // conv2.stride + 1
            w2 = (w1 + 2 * conv2.padding - conv2.kernel_size) // conv2.stride + 1
            self.layers = [
                conv1,
                ReLU(),
                conv2,
                ReLU(),
                Flatten(),
                Linear(channels2 * h2 * w2, hidden, weight_decay=True, weight_decay_lambda=weight_decay_lambda),
                ReLU(),
                Linear(hidden, max_classes, weight_decay=True, weight_decay_lambda=weight_decay_lambda),
            ]

    def __call__(self, X):
        return self.forward(X)

    def forward(self, X):
        if X.ndim == 2:
            X = X.reshape(X.shape[0], *self.in_shape)
        outputs = X
        for layer in self.layers:
            outputs = layer(outputs)
        return outputs

    def backward(self, loss_grad):
        grads = loss_grad
        for layer in reversed(self.layers):
            grads = layer.backward(grads)
        return grads

    def load_model(self, param_list):
        with open(param_list, 'rb') as f:
            state = pickle.load(f)
        self.__init__(
            in_shape=state['in_shape'],
            channels1=state['channels1'],
            channels2=state['channels2'],
            hidden=state['hidden'],
            max_classes=state['max_classes'],
            weight_decay_lambda=state.get('weight_decay_lambda', 1e-4),
        )
        opt_layers = [layer for layer in self.layers if layer.optimizable]
        for layer, saved in zip(opt_layers, state['params']):
            layer.W[...] = saved['W']
            layer.b[...] = saved['b']
            layer.weight_decay = saved['weight_decay']
            layer.weight_decay_lambda = saved['lambda']

    def save_model(self, save_path):
        state = {
            'model': 'Model_CNN2',
            'in_shape': self.in_shape,
            'channels1': self.channels1,
            'channels2': self.channels2,
            'hidden': self.hidden,
            'max_classes': self.max_classes,
            'weight_decay_lambda': self.weight_decay_lambda,
            'params': [],
        }
        for layer in self.layers:
            if layer.optimizable:
                state['params'].append({
                    'W': layer.params['W'],
                    'b': layer.params['b'],
                    'weight_decay': layer.weight_decay,
                    'lambda': layer.weight_decay_lambda,
                })
        with open(save_path, 'wb') as f:
            pickle.dump(state, f)


class Model_CNN3(Layer):
    """
    A three-convolution-layer CNN used for depth comparison experiments.
    Architecture: Conv-ReLU-Conv-ReLU-Conv-ReLU-Flatten-Linear-ReLU-Linear.
    """
    def __init__(self, in_shape=(1, 28, 28), channels1=8, channels2=16, channels3=24, hidden=64, max_classes=10, weight_decay_lambda=1e-4):
        self.in_shape = in_shape
        self.channels1 = channels1
        self.channels2 = channels2
        self.channels3 = channels3
        self.hidden = hidden
        self.max_classes = max_classes
        self.weight_decay_lambda = weight_decay_lambda
        self.layers = []
        if in_shape is not None:
            _, height, width = in_shape
            conv1 = conv2D(in_shape[0], channels1, 3, stride=2, padding=1, weight_decay=True, weight_decay_lambda=weight_decay_lambda)
            h1 = (height + 2 * conv1.padding - conv1.kernel_size) // conv1.stride + 1
            w1 = (width + 2 * conv1.padding - conv1.kernel_size) // conv1.stride + 1
            conv2 = conv2D(channels1, channels2, 3, stride=2, padding=1, weight_decay=True, weight_decay_lambda=weight_decay_lambda)
            h2 = (h1 + 2 * conv2.padding - conv2.kernel_size) // conv2.stride + 1
            w2 = (w1 + 2 * conv2.padding - conv2.kernel_size) // conv2.stride + 1
            conv3 = conv2D(channels2, channels3, 3, stride=2, padding=1, weight_decay=True, weight_decay_lambda=weight_decay_lambda)
            h3 = (h2 + 2 * conv3.padding - conv3.kernel_size) // conv3.stride + 1
            w3 = (w2 + 2 * conv3.padding - conv3.kernel_size) // conv3.stride + 1
            self.layers = [
                conv1,
                ReLU(),
                conv2,
                ReLU(),
                conv3,
                ReLU(),
                Flatten(),
                Linear(channels3 * h3 * w3, hidden, weight_decay=True, weight_decay_lambda=weight_decay_lambda),
                ReLU(),
                Linear(hidden, max_classes, weight_decay=True, weight_decay_lambda=weight_decay_lambda),
            ]

    def __call__(self, X):
        return self.forward(X)

    def forward(self, X):
        if X.ndim == 2:
            X = X.reshape(X.shape[0], *self.in_shape)
        outputs = X
        for layer in self.layers:
            outputs = layer(outputs)
        return outputs

    def backward(self, loss_grad):
        grads = loss_grad
        for layer in reversed(self.layers):
            grads = layer.backward(grads)
        return grads

    def load_model(self, param_list):
        with open(param_list, 'rb') as f:
            state = pickle.load(f)
        self.__init__(
            in_shape=state['in_shape'],
            channels1=state['channels1'],
            channels2=state['channels2'],
            channels3=state['channels3'],
            hidden=state['hidden'],
            max_classes=state['max_classes'],
            weight_decay_lambda=state.get('weight_decay_lambda', 1e-4),
        )
        opt_layers = [layer for layer in self.layers if layer.optimizable]
        for layer, saved in zip(opt_layers, state['params']):
            layer.W[...] = saved['W']
            layer.b[...] = saved['b']
            layer.weight_decay = saved['weight_decay']
            layer.weight_decay_lambda = saved['lambda']

    def save_model(self, save_path):
        state = {
            'model': 'Model_CNN3',
            'in_shape': self.in_shape,
            'channels1': self.channels1,
            'channels2': self.channels2,
            'channels3': self.channels3,
            'hidden': self.hidden,
            'max_classes': self.max_classes,
            'weight_decay_lambda': self.weight_decay_lambda,
            'params': [],
        }
        for layer in self.layers:
            if layer.optimizable:
                state['params'].append({
                    'W': layer.params['W'],
                    'b': layer.params['b'],
                    'weight_decay': layer.weight_decay,
                    'lambda': layer.weight_decay_lambda,
                })
        with open(save_path, 'wb') as f:
            pickle.dump(state, f)
