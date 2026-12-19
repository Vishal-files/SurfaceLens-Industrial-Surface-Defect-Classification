"""A trainable 4-layer convolutional neural network, implemented from scratch.

All learnable convolution, batch-normalization and dense parameters receive
analytical backpropagation gradients and are updated using Adam.
"""
import json
from pathlib import Path
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from .config import CLASSES, IMAGE_SIZE


def softmax(logits):
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def cross_entropy(logits, y):
    probs = softmax(logits)
    loss = -np.log(np.maximum(probs[np.arange(len(y)), y], 1e-12)).mean()
    grad = probs.copy()
    grad[np.arange(len(y)), y] -= 1
    grad /= len(y)
    return float(loss), grad


class Conv:
    def __init__(self, cin, cout, kernel, stride, rng):
        self.k, self.s, self.p = kernel, stride, kernel // 2
        self.W = (rng.standard_normal((kernel, kernel, cin, cout)) *
                  np.sqrt(2 / (kernel * kernel * cin))).astype(np.float32)
        self.b = np.zeros(cout, dtype=np.float32)

    def forward(self, x, training):
        xp = np.pad(x, ((0,0),(self.p,self.p),(self.p,self.p),(0,0)))
        w = sliding_window_view(xp, (self.k,self.k), axis=(1,2))
        w = w[:, ::self.s, ::self.s].transpose(0,1,2,4,5,3)
        n, h, width = w.shape[:3]
        col = np.ascontiguousarray(w).reshape(n*h*width, -1)
        out = col @ self.W.reshape(-1, self.W.shape[-1]) + self.b
        if training:
            self.cache = (col, x.shape, xp.shape, h, width)
        return out.reshape(n,h,width,-1)

    def backward(self, dy):
        col, shape, padded, h, w = self.cache
        n, _, _, cin = shape
        d = dy.reshape(-1, dy.shape[-1])
        self.dW = (col.T @ d).reshape(self.W.shape)
        self.db = d.sum(axis=0)
        dcol = (d @ self.W.reshape(-1, self.W.shape[-1]).T).reshape(n,h,w,self.k,self.k,cin)
        dx = np.zeros(padded, dtype=np.float32)
        for i in range(self.k):
            for j in range(self.k):
                dx[:, i:i+self.s*h:self.s, j:j+self.s*w:self.s, :] += dcol[:,:,:,i,j,:]
        return dx[:, self.p:self.p+shape[1], self.p:self.p+shape[2], :]


class BatchNorm:
    def __init__(self, channels):
        self.gamma = np.ones(channels, dtype=np.float32)
        self.beta = np.zeros(channels, dtype=np.float32)
        self.mean = np.zeros(channels, dtype=np.float32)
        self.var = np.ones(channels, dtype=np.float32)

    def forward(self, x, training):
        if training:
            mu = x.mean(axis=(0,1,2))
            var = x.var(axis=(0,1,2))
            self.mean = .95*self.mean + .05*mu
            self.var = .95*self.var + .05*var
        else:
            mu, var = self.mean, self.var
        inv = 1 / np.sqrt(var + 1e-5)
        z = (x - mu) * inv
        if training:
            self.cache = (z, inv)
        return self.gamma*z + self.beta

    def backward(self, dy):
        z, inv = self.cache
        axes = (0,1,2)
        self.dgamma = (dy*z).sum(axis=axes)
        self.dbeta = dy.sum(axis=axes)
        dz = dy*self.gamma
        return inv*(dz - dz.mean(axis=axes) - z*(dz*z).mean(axis=axes))


class Dense:
    def __init__(self, din, dout, rng):
        self.W = (rng.standard_normal((din,dout))*np.sqrt(2/din)).astype(np.float32)
        self.b = np.zeros(dout, dtype=np.float32)

    def forward(self, x, training):
        if training:
            self.x = x
        return x @ self.W + self.b

    def backward(self, dy):
        self.dW = self.x.T @ dy
        self.db = dy.sum(axis=0)
        return dy @ self.W.T


class SurfaceCNN:
    """64×64 grayscale input, four trainable conv blocks, dense classifier."""
    def __init__(self, seed=42):
        self.rng = np.random.default_rng(seed)
        channels = [1, 12, 24, 40, 64]
        self.convs = [Conv(channels[i],channels[i+1],5 if i==0 else 3,2,self.rng)
                      for i in range(4)]
        self.norms = [BatchNorm(c) for c in channels[1:]]
        self.hidden = Dense(4*4*64, 96, self.rng)
        self.output = Dense(96, len(CLASSES), self.rng)

    def forward(self, x, training=False):
        masks = []
        for conv, bn in zip(self.convs, self.norms):
            x = bn.forward(conv.forward(x, training), training)
            if training:
                masks.append(x > 0)
            x = np.maximum(x, 0)
        if training:
            self.feature_shape = x.shape
            self.masks = masks
        h = self.hidden.forward(x.reshape(len(x),-1), training)
        if training:
            self.hmask = h > 0
        h = np.maximum(h,0)
        if training:
            self.drop = (self.rng.random(h.shape) >= .2).astype(np.float32) / .8
            h *= self.drop
        return self.output.forward(h, training)

    def backward(self, dy):
        dx = self.output.backward(dy)*self.drop*self.hmask
        dx = self.hidden.backward(dx).reshape(self.feature_shape)
        for conv,bn,mask in reversed(list(zip(self.convs, self.norms,self.masks))):
            dx = conv.backward(bn.backward(dx*mask))
        return dx

    def params(self):
        for i,(conv,bn) in enumerate(zip(self.convs,self.norms)):
            for obj, prefix, attrs in [(conv,f"conv{i}",("W","b")), (bn,f"bn{i}",("gamma","beta"))]:
                for key in attrs:
                    yield f"{prefix}.{key}", obj, key
        for name,obj in [("hidden",self.hidden),("output",self.output)]:
            for key in ("W","b"):
                yield f"{name}.{key}", obj, key

    def state_dict(self):
        state = {name:getattr(obj,key) for name,obj,key in self.params()}
        for i,bn in enumerate(self.norms):
            state[f"bn{i}.mean"] = bn.mean
            state[f"bn{i}.var"] = bn.var
        return state

    def parameter_count(self):
        return int(sum(getattr(obj,key).size for _,obj,key in self.params()))

    def save(self, path):
        np.savez_compressed(path, **self.state_dict())

    @classmethod
    def load(cls,path):
        model = cls()
        with np.load(path,allow_pickle=False) as data:
            for name,obj,key in model.params():
                arr = data[name]
                if arr.shape != getattr(obj,key).shape:
                    raise ValueError(f"Incorrect model shape: {name}")
                setattr(obj,key,arr.copy())
            for i,bn in enumerate(model.norms):
                bn.mean = data[f"bn{i}.mean"].copy()
                bn.var = data[f"bn{i}.var"].copy()
        return model

    def predict(self,x,batch_size=64):
        return np.concatenate([softmax(self.forward(x[i:i+batch_size])) for i in range(0,len(x),batch_size)])


class Adam:
    def __init__(self,lr=.001,weight_decay=1e-4):
        self.lr,self.weight_decay=lr,weight_decay
        self.t=0
        self.m,self.v={},{}
    def step(self,model):
        self.t += 1
        for name,obj,key in model.params():
            p = getattr(obj,key)
            g = getattr(obj,"d"+key)
            if key == "W":
                g = g + self.weight_decay*p
            self.m[name] = .9*self.m.get(name,np.zeros_like(p)) + .1*g
            self.v[name] = .999*self.v.get(name,np.zeros_like(p)) + .001*g*g
            p -= self.lr*(self.m[name]/(1-.9**self.t))/(np.sqrt(self.v[name]/(1-.999**self.t))+1e-8)
