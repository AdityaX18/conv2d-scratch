import numpy as np
import cnn  


print("Initializing Dummy Data...")
N, C, H, W = 32, 1, 28, 28 
num_classes = 10          

X = np.random.randn(N, C, H, W)

y = np.random.randint(num_classes, size=N)


print("Initializing Weights...")

W1 = np.random.randn(8, 1, 3, 3) * 0.01 
b1 = np.zeros(8)

input_dim = 8 * 14 * 14 
W2 = np.random.randn(input_dim, num_classes) * 0.01
b2 = np.zeros(num_classes)


learning_rate = 0.01
num_steps = 100


print("Starting Training Loop...")

for step in range(num_steps):
    
   
    out_conv, cache_conv = cnn.conv2d_forward(X, W1, b1, stride=1, pad=1)
    
    
    out_relu, cache_relu = cnn.relu_forward(out_conv)
    
   
    out_pool, cache_pool = cnn.max_pool_forward(out_relu, pool_height=2, pool_width=2, stride=2)
    
    
    out_flat, cache_flat = cnn.flatten_forward(out_pool)
    
   
    scores, cache_linear = cnn.linear_forward(out_flat, W2, b2)
    
 
    loss, dout = cnn.softmax_loss(scores, y)
    
    if step % 10 == 0:
        print(f"Step {step}: Loss = {loss:.4f}")

   
    
   
    dout_flat, dW2, db2 = cnn.linear_backward(dout, cache_linear)
    
    
    dout_pool = cnn.flatten_backward(dout_flat, cache_flat)
    
   
    dout_relu = cnn.max_pool_backward(dout_pool, cache_pool)
    
    
    dout_conv = cnn.relu_backward(dout_relu, cache_relu)
    
    
    dx, dW1, db1 = cnn.conv2d_backward(dout_conv, cache_conv)
    
   
    W1 -= learning_rate * dW1
    b1 -= learning_rate * db1
    W2 -= learning_rate * dW2
    b2 -= learning_rate * db2

print("Done! If Loss went down, your engine is working.")