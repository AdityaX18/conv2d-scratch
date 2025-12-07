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
    """
    Backward pass for a convolutional layer.
    """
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
                    
                    # Gradient for Weights (Input * Error)
                    dw[f] += x_pad[n, :, vert_start:vert_end, horiz_start:horiz_end] * dout_pixel
                    
                    # Gradient for Input (Weight * Error)
                    dx_pad[n, :, vert_start:vert_end, horiz_start:horiz_end] += w[f] * dout_pixel
    
    # Remove padding
    dx = dx_pad[:, :, pad:pad+H, pad:pad+W]
    return dx, dw, db

# ================================================================
# 2. RELU LAYER (The Activation)
# ================================================================

def relu_forward(x):
    """
    Computes the forward pass for a layer of rectified linear units (ReLUs).
    Input: Any shape
    Output: Same shape, but all negatives are 0.
    """
    out = np.maximum(0, x)
    cache = x
    return out, cache

def relu_backward(dout, cache):
    """
    Computes the backward pass for a layer of ReLUs.
    Input: dout (Upstream derivative)
    Output: dx (Gradient with respect to x)
    """
    x = cache
    dx = dout.copy()
    # If the original input was <= 0, the gradient is killed (0).
    dx[x <= 0] = 0
    return dx

# ================================================================
# 3. MAX POOL LAYER (The Downsampler)
# ================================================================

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
                    
                    # Re-grab input to find the max index
                    x_slice = x[n, c, vert_start:vert_end, horiz_start:horiz_end]
                    
                    # Create Mask (True at max pos, False elsewhere)
                    mask = (x_slice == np.max(x_slice))
                    
                    # Route gradient ONLY to the max position
                    dx[n, c, vert_start:vert_end, horiz_start:horiz_end] += mask * dout[n, c, i, j]
                    
    return dx

# ================================================================
# 4. FLATTEN LAYER (The Bridge)
# ================================================================

def flatten_forward(x):
    """
    Reshapes input (N, C, H, W) into (N, D) so it can go into a Linear Layer.
    """
    N = x.shape[0]
    # -1 tells NumPy: "Figure out the rest of the size automatically"
    # It multiplies C*H*W to get the total features per image.
    out = x.reshape(N, -1) 
    cache = x.shape # Save original shape to restore it later
    return out, cache

def flatten_backward(dout, cache):
    """
    Reshapes the gradient (N, D) back into (N, C, H, W).
    """
    x_shape = cache
    return dout.reshape(x_shape)

# ================================================================
# 5. LINEAR LAYER (The Classifier)
# ================================================================

def linear_forward(x, w, b):
    """
    Computes the forward pass for an affine (fully-connected) layer.
    Input: x (N, D) flattened data
           w (D, M) weights (D features -> M classes)
           b (M,) bias
    """
    out = x.dot(w) + b
    cache = (x, w, b)
    return out, cache

def linear_backward(dout, cache):
    """
    Computes the backward pass for an affine layer.
    """
    x, w, b = cache
    
    # Gradient of Input (dx = dout * w.T)
    dx = dout.dot(w.T)
    
    # Gradient of Weights (dw = x.T * dout)
    dw = x.T.dot(dout)
    
    # Gradient of Bias (Sum of dout)
    db = np.sum(dout, axis=0)
    
    return dx, dw, db

# ================================================================
# 6. SOFTMAX LOSS (The Judge)
# ================================================================

def softmax_loss(x, y):
    """
    Computes the loss and gradient for softmax classification.
    Inputs:
    - x: Input data, of shape (N, C) where x[i, j] is the score for the jth class for the ith input.
    - y: Vector of labels, of shape (N,) where y[i] is the label for x[i] and 0 <= y[i] < C
    
    Returns:
    - loss: Scalar giving the loss
    - dx: Gradient of the loss with respect to x
    """
    # 1. Stability trick (subtract max score) to prevent explosion
    shifted_logits = x - np.max(x, axis=1, keepdims=True)
    Z = np.sum(np.exp(shifted_logits), axis=1, keepdims=True)
    log_probs = shifted_logits - np.log(Z)
    probs = np.exp(log_probs)
    
    # 2. Calculate Loss (Negative Log Likelihood)
    N = x.shape[0]
    loss = -np.sum(log_probs[np.arange(N), y]) / N
    
    # 3. Calculate Gradient (Softmax Gradient is simply: Probabilities - 1 at correct class)
    dx = probs.copy()
    dx[np.arange(N), y] -= 1
    dx /= N
    
    return loss, dx