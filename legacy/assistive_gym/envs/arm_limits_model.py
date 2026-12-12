"""NumPy evaluation of the human arm joint-limit model (realistic_arm_limits_model.h5).

The model is a 4-64-64-64-1 MLP (tanh, tanh, tanh, sigmoid) saved by Keras 2.
Loading it through Keras needs TensorFlow (Keras 3 on the torch backend rejects
its legacy (None, None, 4) input shape), and a full deep-learning framework in
every PyBullet worker process is heavy for an 8.7k-parameter network. This
reads the weights with h5py and runs the forward pass in NumPy. It keeps the
`predict(x, verbose=0)` call used by agents/human.py.
"""
import json
import h5py
import numpy as np


class ArmLimitsModel:
    def __init__(self, path):
        with h5py.File(path, 'r') as f:
            layers = json.loads(f.attrs['model_config'])['config']['layers']
            weights = f['model_weights']
            self.layers = []
            for layer in layers:
                c = layer['config']
                g = weights[c['name']][c['name']]
                kernel = np.array(g['kernel:0'], dtype=np.float64)
                bias = np.array(g['bias:0'], dtype=np.float64)
                self.layers.append((kernel, bias, c['activation']))

    def predict(self, x, verbose=0):
        h = np.asarray(x, dtype=np.float64)
        for kernel, bias, act in self.layers:
            h = h @ kernel + bias
            if act == 'tanh':
                h = np.tanh(h)
            elif act == 'sigmoid':
                h = 1.0 / (1.0 + np.exp(-h))
            elif act != 'linear':
                raise ValueError('unsupported activation %r' % act)
        return h

    __call__ = predict


def load_model(path, compile=False):
    return ArmLimitsModel(path)
