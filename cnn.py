import numpy as np

# ================================================================
# 1. CONVOLUTION LAYER (The Feature Extractor)
# ================================================================

def conv2d_forward(x, w, b, stride, pad):
    """
    Forward pass for a convolutional layer.
    """
    N, C, H, W = x.shape
    F, C, HH, WW = w.shape
    
    # Calculate Output Dimensions
    H_out = 1 + (H + 2 * pad - HH) // stride
    W_out = 1 + (W + 2 * pad - WW) // stride
    
    out = np.zeros((N, F, H_out, W_out))
    x_pad = np.pad(x, ((0,0), (0,0), (pad, pad), (pad, pad)), 'constant')

    for n in range(N):
        for f in range(F):
            for i in range(H_out):
                for j in range(W_out):
                    vert_start = i * stride
                    vert_end = vert_start + HH
                    horiz_start = j * stride
                    horiz_end = horiz_start + WW
                    
                    window = x_pad[n, :, vert_start:vert_end, horiz_start:horiz_end]
                    out[n, f, i, j] = np.sum(window * w[f]) + b[f]
    
    cache = (x, w, b, stride, pad)
    return out, cache

def conv2d_backward(dout, cache):

    x, w, b, stride, pad = cache
    N, C, H, W = x.shape
    F, C, HH, WW = w.shape
    N, F, H_out, W_out = dout.shape
    
    x_pad = np.pad(x, ((0,0), (0,0), (pad, pad), (pad, pad)), 'constant')
    dx_pad = np.zeros_like(x_pad)
    dw = np.zeros_like(w)
    db = np.sum(dout, axis=(0, 2, 3))
    
    for n in range(N):
        for f in range(F):
            for i in range(H_out):
                for j in range(W_out):
                    vert_start = i * stride
                    vert_end = vert_start + HH
                    horiz_start = j * stride
                    horiz_end = horiz_start + WW
                    
                    dout_pixel = dout[n, f, i, j]
                    
                 
                    dw[f] += x_pad[n, :, vert_start:vert_end, horiz_start:horiz_end] * dout_pixel
                    
                
                    dx_pad[n, :, vert_start:vert_end, horiz_start:horiz_end] += w[f] * dout_pixel
    

    dx = dx_pad[:, :, pad:pad+H, pad:pad+W]
    return dx, dw, db



def relu_forward(x):
  
    out = np.maximum(0, x)
    cache = x
    return out, cache

def relu_backward(dout, cache):
   
    x = cache
    dx = dout.copy()
    
    dx[x <= 0] = 0
    return dx


def max_pool_forward(x, pool_height, pool_width, stride):
    N, C, H, W = x.shape
    H_out = 1 + (H - pool_height) // stride
    W_out = 1 + (W - pool_width) // stride
    
    out = np.zeros((N, C, H_out, W_out))
    
    for n in range(N):
        for c in range(C):
            for i in range(H_out):
                for j in range(W_out):
                    vert_start = i * stride
                    vert_end = vert_start + pool_height
                    horiz_start = j * stride
                    horiz_end = horiz_start + pool_width
                    
                    x_slice = x[n, c, vert_start:vert_end, horiz_start:horiz_end]
                    out[n, c, i, j] = np.max(x_slice)
    
    cache = (x, pool_height, pool_width, stride)
    return out, cache

def max_pool_backward(dout, cache):
    x, pool_height, pool_width, stride = cache
    N, C, H, W = x.shape
    N, C, H_out, W_out = dout.shape
    
    dx = np.zeros_like(x)
    
    for n in range(N):
        for c in range(C):
            for i in range(H_out):
                for j in range(W_out):
                    vert_start = i * stride
                    vert_end = vert_start + pool_height
                    horiz_start = j * stride
                    horiz_end = horiz_start + pool_width
                    
                   
                    x_slice = x[n, c, vert_start:vert_end, horiz_start:horiz_end]
         
                    mask = (x_slice == np.max(x_slice))
                    
                    dx[n, c, vert_start:vert_end, horiz_start:horiz_end] += mask * dout[n, c, i, j]
                    
    return dx


def flatten_forward(x):
    """
    Reshapes input (N, C, H, W) into (N, D) so it can go into a Linear Layer.
    """
    N = x.shape[0]

    out = x.reshape(N, -1) 
    cache = x.shape 
    return out, cache

def flatten_backward(dout, cache):
    
    x_shape = cache
    return dout.reshape(x_shape)


def linear_forward(x, w, b):
  
    out = x.dot(w) + b
    cache = (x, w, b)
    return out, cache

def linear_backward(dout, cache):
   
    x, w, b = cache
    
  
    dx = dout.dot(w.T)
    
    
    dw = x.T.dot(dout)
    

    db = np.sum(dout, axis=0)
    
    return dx, dw, db


def softmax_loss(x, y):
   
  
    shifted_logits = x - np.max(x, axis=1, keepdims=True)
    Z = np.sum(np.exp(shifted_logits), axis=1, keepdims=True)
    log_probs = shifted_logits - np.log(Z)
    probs = np.exp(log_probs)
    
   
    N = x.shape[0]
    loss = -np.sum(log_probs[np.arange(N), y]) / N
    
   
    dx = probs.copy()
    dx[np.arange(N), y] -= 1
    dx /= N
    
    return loss, dx