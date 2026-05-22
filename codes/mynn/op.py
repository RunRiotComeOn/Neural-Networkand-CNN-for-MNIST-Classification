from abc import abstractmethod
import numpy as np

class Layer():
    def __init__(self) -> None:
        self.optimizable = True
    
    @abstractmethod
    def forward():
        pass

    @abstractmethod
    def backward():
        pass


class Linear(Layer):
    """
    The linear layer for a neural network. You need to implement the forward function and the backward function.
    """
    def __init__(self, in_dim, out_dim, initialize_method=np.random.normal, weight_decay=False, weight_decay_lambda=1e-8) -> None:
        super().__init__()
        self.W = initialize_method(size=(in_dim, out_dim)) * np.sqrt(2.0 / in_dim)
        self.b = np.zeros((1, out_dim))
        self.grads = {'W' : None, 'b' : None}
        self.input = None # Record the input for backward process.

        self.params = {'W' : self.W, 'b' : self.b}

        self.weight_decay = weight_decay # whether using weight decay
        self.weight_decay_lambda = weight_decay_lambda # control the intensity of weight decay
            
    
    def __call__(self, X) -> np.ndarray:
        return self.forward(X)

    def forward(self, X):
        """
        input: [batch_size, in_dim]
        out: [batch_size, out_dim]
        """
        self.input = X
        return X @ self.W + self.b

    def backward(self, grad : np.ndarray):
        """
        input: [batch_size, out_dim] the grad passed by the next layer.
        output: [batch_size, in_dim] the grad to be passed to the previous layer.
        This function also calculates the grads for W and b.
        """
        batch_size = max(1, grad.shape[0])
        self.grads['W'] = self.input.T @ grad / batch_size
        self.grads['b'] = np.sum(grad, axis=0, keepdims=True) / batch_size
        return grad @ self.W.T
    
    def clear_grad(self):
        self.grads = {'W' : None, 'b' : None}

class conv2D(Layer):
    """
    The 2D convolutional layer. Try to implement it on your own.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, initialize_method=np.random.normal, weight_decay=False, weight_decay_lambda=1e-8) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size if isinstance(kernel_size, int) else kernel_size[0]
        self.stride = stride
        self.padding = padding
        scale = np.sqrt(2.0 / (in_channels * self.kernel_size * self.kernel_size))
        self.W = initialize_method(size=(out_channels, in_channels, self.kernel_size, self.kernel_size)) * scale
        self.b = np.zeros((1, out_channels, 1, 1))
        self.params = {'W': self.W, 'b': self.b}
        self.grads = {'W': None, 'b': None}
        self.weight_decay = weight_decay
        self.weight_decay_lambda = weight_decay_lambda
        self.input = None
        self.input_padded = None
        self.cols = None
        self.out_hw = None

    def __call__(self, X) -> np.ndarray:
        return self.forward(X)

    def _im2col(self, X):
        batch, channels, height, width = X.shape
        k = self.kernel_size
        out_h = (height - k) // self.stride + 1
        out_w = (width - k) // self.stride + 1
        shape = (batch, channels, k, k, out_h, out_w)
        strides = (
            X.strides[0],
            X.strides[1],
            X.strides[2],
            X.strides[3],
            X.strides[2] * self.stride,
            X.strides[3] * self.stride,
        )
        windows = np.lib.stride_tricks.as_strided(X, shape=shape, strides=strides)
        return windows.transpose(0, 4, 5, 1, 2, 3).reshape(batch * out_h * out_w, -1), out_h, out_w
    
    def forward(self, X):
        """
        input X: [batch, channels, H, W]
        W : [out, in, k, k]
        """
        self.input = X
        if self.padding > 0:
            X = np.pad(
                X,
                ((0, 0), (0, 0), (self.padding, self.padding), (self.padding, self.padding)),
                mode='constant',
            )
        self.input_padded = X
        self.cols, out_h, out_w = self._im2col(X)
        self.out_hw = (out_h, out_w)
        out = self.cols @ self.W.reshape(self.out_channels, -1).T
        out += self.b.reshape(1, self.out_channels)
        return out.reshape(X.shape[0], out_h, out_w, self.out_channels).transpose(0, 3, 1, 2)

    def backward(self, grads):
        """
        grads : [batch_size, out_channel, new_H, new_W]
        """
        batch, _, out_h, out_w = grads.shape
        grad_out = grads.transpose(0, 2, 3, 1).reshape(-1, self.out_channels)
        self.grads['W'] = (grad_out.T @ self.cols).reshape(self.W.shape) / batch
        self.grads['b'] = np.sum(grads, axis=(0, 2, 3), keepdims=True) / batch

        dcols = grad_out @ self.W.reshape(self.out_channels, -1)
        k = self.kernel_size
        dx_padded = np.zeros_like(self.input_padded)
        dcols = dcols.reshape(batch, out_h, out_w, self.in_channels, k, k)
        for i in range(out_h):
            hs = i * self.stride
            for j in range(out_w):
                ws = j * self.stride
                dx_padded[:, :, hs:hs + k, ws:ws + k] += dcols[:, i, j].transpose(0, 1, 2, 3)
        if self.padding > 0:
            return dx_padded[:, :, self.padding:-self.padding, self.padding:-self.padding]
        return dx_padded
    
    def clear_grad(self):
        self.grads = {'W' : None, 'b' : None}
        
class ReLU(Layer):
    """
    An activation layer.
    """
    def __init__(self) -> None:
        super().__init__()
        self.input = None

        self.optimizable =False

    def __call__(self, X):
        return self.forward(X)

    def forward(self, X):
        self.input = X
        output = np.where(X<0, 0, X)
        return output
    
    def backward(self, grads):
        assert self.input.shape == grads.shape
        output = np.where(self.input < 0, 0, grads)
        return output

class MultiCrossEntropyLoss(Layer):
    """
    A multi-cross-entropy loss layer, with Softmax layer in it, which could be cancelled by method cancel_softmax
    """
    def __init__(self, model = None, max_classes = 10) -> None:
        super().__init__()
        self.model = model
        self.max_classes = max_classes
        self.has_softmax = True
        self.probs = None
        self.labels = None
        self.grads = None
        self.optimizable = False

    def __call__(self, predicts, labels):
        return self.forward(predicts, labels)
    
    def forward(self, predicts, labels):
        """
        predicts: [batch_size, D]
        labels : [batch_size, ]
        This function generates the loss.
        """
        self.labels = labels.astype(np.int64)
        batch_size = predicts.shape[0]
        if self.has_softmax:
            self.probs = softmax(predicts)
        else:
            self.probs = predicts
        eps = 1e-12
        return -np.mean(np.log(self.probs[np.arange(batch_size), self.labels] + eps))
    
    def backward(self):
        # first compute the grads from the loss to the input
        batch_size = self.probs.shape[0]
        self.grads = self.probs.copy()
        self.grads[np.arange(batch_size), self.labels] -= 1
        # Then send the grads to model for back propagation
        self.model.backward(self.grads)

    def cancel_soft_max(self):
        self.has_softmax = False
        return self
    
class L2Regularization(Layer):
    """
    L2 Reg can act as weight decay that can be implemented in class Linear.
    """
    pass
       
def softmax(X):
    x_max = np.max(X, axis=1, keepdims=True)
    x_exp = np.exp(X - x_max)
    partition = np.sum(x_exp, axis=1, keepdims=True)
    return x_exp / partition
