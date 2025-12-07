import numpy as np
import cnn  # Import your library

# 1. SETUP DUMMY DATA
# -------------------
print("Initializing Dummy Data...")
N, C, H, W = 32, 1, 28, 28 # Batch of 32 grayscale images
num_classes = 10           # Digits 0-9

# Random inputs (Gaussian noise)
X = np.random.randn(N, C, H, W)
# Random labels (Integers 0-9)
y = np.random.randint(num_classes, size=N)

# 2. INITIALIZE WEIGHTS
# ---------------------
print("Initializing Weights...")

# Filter: 8 filters, 1 channel, 3x3 size
# Scale by 0.01 to keep initial numbers small (Prevent explosion)
W1 = np.random.randn(8, 1, 3, 3) * 0.01 
b1 = np.zeros(8)

# Linear Weights:
# Input size calculation:
# Conv (3x3, stride 1, pad 1) -> 28x28 (Size stays same)
# Pool (2x2, stride 2) -> 14x14 (Size halves)
# Flatten -> 8 filters * 14 * 14 = 1568 features
input_dim = 8 * 14 * 14 
W2 = np.random.randn(input_dim, num_classes) * 0.01
b2 = np.zeros(num_classes)

# Hyperparameters
learning_rate = 0.01
num_steps = 100

# 3. TRAINING LOOP
# ----------------
print("Starting Training Loop...")

for step in range(num_steps):
    
    # --- FORWARD PASS ---
    # 1. Conv
    out_conv, cache_conv = cnn.conv2d_forward(X, W1, b1, stride=1, pad=1)
    
    # 2. ReLU
    out_relu, cache_relu = cnn.relu_forward(out_conv)
    
    # 3. Max Pool
    out_pool, cache_pool = cnn.max_pool_forward(out_relu, pool_height=2, pool_width=2, stride=2)
    
    # 4. Flatten
    out_flat, cache_flat = cnn.flatten_forward(out_pool)
    
    # 5. Linear (Classifier)
    scores, cache_linear = cnn.linear_forward(out_flat, W2, b2)
    
    # 6. Loss
    loss, dout = cnn.softmax_loss(scores, y)
    
    if step % 10 == 0:
        print(f"Step {step}: Loss = {loss:.4f}")

    # --- BACKWARD PASS ---
    # Manually passing the bucket back up the hill!
    
    # 6. Loss Gradient (dout is already calculated by softmax_loss)
    
    # 5. Linear Backward
    dout_flat, dW2, db2 = cnn.linear_backward(dout, cache_linear)
    
    # 4. Flatten Backward
    dout_pool = cnn.flatten_backward(dout_flat, cache_flat)
    
    # 3. Pool Backward
    dout_relu = cnn.max_pool_backward(dout_pool, cache_pool)
    
    # 2. ReLU Backward
    dout_conv = cnn.relu_backward(dout_relu, cache_relu)
    
    # 1. Conv Backward
    dx, dW1, db1 = cnn.conv2d_backward(dout_conv, cache_conv)
    
    # --- UPDATE STEPS (Gradient Descent) ---
    W1 -= learning_rate * dW1
    b1 -= learning_rate * db1
    W2 -= learning_rate * dW2
    b2 -= learning_rate * db2

print("Done! If Loss went down, your engine is working.")