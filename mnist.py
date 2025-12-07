import os
# Set environment variables for common thread-related libraries
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['VECLIB_MAXIMUM_THREADS'] = '1'
os.environ['NUMEXPR_NUM_THREADS'] = '1'

import numpy as np
import cnn
from tensorflow.keras.datasets import mnist 
import tensorflow as tf
print(tf.config.list_physical_devices('GPU'))# Easiest way to get numpy arrays

# ==========================================
# 1. DATA LOADING & PREPROCESSING
# ==========================================
def load_data():
    print("Loading MNIST data...")
    (x_train, y_train), (x_test, y_test) = mnist.load_data()
    
    # 1. Normalize: Scale from [0, 255] to [0.0, 1.0]
    x_train = x_train.astype(float) / 255.0
    x_test = x_test.astype(float) / 255.0
    
    # 2. Reshape: Add the "Channel" dimension
    # Input is (60000, 28, 28) -> We want (60000, 1, 28, 28)
    x_train = x_train[:, np.newaxis, :, :]
    x_test = x_test[:, np.newaxis, :, :]
    
    print(f"Training Data Shape: {x_train.shape}")
    print(f"Test Data Shape: {x_test.shape}")
    
    return x_train, y_train, x_test, y_test

# ==========================================
# 2. BATCH GENERATOR
# ==========================================
def get_minibatch(x, y, batch_size):
    """
    Yields chunks of data.
    """
    indices = np.arange(x.shape[0])
    np.random.shuffle(indices) # Shuffle data every epoch!
    
    for start_idx in range(0, x.shape[0] - batch_size + 1, batch_size):
        excerpt = indices[start_idx : start_idx + batch_size]
        yield x[excerpt], y[excerpt]

# ==========================================
# 3. SETUP & TRAINING
# ==========================================
x_train, y_train, x_test, y_test = load_data()

# Hyperparameters
batch_size = 64
learning_rate = 0.1 # Slightly higher for real data
epochs = 3 

# Initialize Weights (Same as before)
print("Initializing Network...")
# Filter: 8 filters, 1 channel, 3x3
W1 = np.random.randn(8, 1, 3, 3) * 0.1 
b1 = np.zeros(8)

# Linear: 8 * 14 * 14 inputs -> 10 classes
input_dim = 8 * 14 * 14 
W2 = np.random.randn(input_dim, 10) * 0.01
b2 = np.zeros(10)
print(tf.config.list_physical_devices('GPU'))
print("Starting Training...")

np.random.shuffle(np.arange(1000)) 
print("NumPy initialized and stable.")

for epoch in range(epochs):
    
    total_loss = 0
    correct = 0
    total_samples = 0
    
    # --- MINI-BATCH LOOP ---
    for X_batch, y_batch in get_minibatch(x_train, y_train, batch_size):
        print("Processing batch...")
        # 1. FORWARD PASS
        # ----------------------------------------------
        out_conv, cache_conv = cnn.conv2d_forward(X_batch, W1, b1, stride=1, pad=1)
        out_relu, cache_relu = cnn.relu_forward(out_conv)
        out_pool, cache_pool = cnn.max_pool_forward(out_relu, pool_height=2, pool_width=2, stride=2)
        out_flat, cache_flat = cnn.flatten_forward(out_pool)
        scores, cache_linear = cnn.linear_forward(out_flat, W2, b2)
        
        # 2. LOSS & ACCURACY
        # ----------------------------------------------
        loss, dout = cnn.softmax_loss(scores, y_batch)
        
        # Track stats
        total_loss += loss
        predictions = np.argmax(scores, axis=1)
        correct += np.sum(predictions == y_batch)
        total_samples += batch_size

        # 3. BACKWARD PASS
        # ----------------------------------------------
        dout_flat, dW2, db2 = cnn.linear_backward(dout, cache_linear)
        dout_pool = cnn.flatten_backward(dout_flat, cache_flat)
        dout_relu = cnn.max_pool_backward(dout_pool, cache_pool)
        dout_conv = cnn.relu_backward(dout_relu, cache_relu)
        dx, dW1, db1 = cnn.conv2d_backward(dout_conv, cache_conv)
        
        # 4. UPDATE
        # ----------------------------------------------
        W1 -= learning_rate * dW1
        b1 -= learning_rate * db1
        W2 -= learning_rate * dW2
        b2 -= learning_rate * db2
        
    # End of Epoch Stats
    avg_loss = total_loss / (total_samples / batch_size)
    acc = correct / total_samples
    print(f"Epoch {epoch+1}/{epochs} | Loss: {avg_loss:.4f} | Accuracy: {acc*100:.2f}%")

print("Training Complete!")