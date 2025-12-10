import cnn
import numpy as np



print("loading model weights from mnist_model.npz")
try:
    data=np.load("mnist_model.npz")
    W1=data['W1']
    b1=data['b1']
    W2=data['W2']
    b2=data['b2']

    print("----Weights verification----")
    print(f"W1 shape:{W1.shape}")
    print(f"b1 shape:{b1.shape}")

    print(f"mean value of W1:{np.mean(W1):.4f}")
    print('----sucessfully loaded weights----')
except FileNotFoundError:
    print("Error : mnist_model.npz not found")


from tensorflow.keras.datasets import mnist 


(x_train, y_train), (x_test, y_test) = mnist.load_data()
x_test=x_test.astype(float)/255.0
x_train=x_train.astype(float)/255.0


x_test=x_test[:,np.newaxis,:,:]
x_train=x_train[:,np.newaxis,:,:]

print(f'test data shape : {x_test.shape}')
print(f'train data shape : {x_train.shape}')

# Visualize some test images and their predicted labels
import matplotlib.pyplot as plt

def visualize_predictions(X, y_true, W1, b1, W2, b2, num_images=10):
    out_conv, cache_conv = cnn.conv2d_forward(X, W1, b1, stride=1, pad=1)
    out_relu, cache_relu = cnn.relu_forward(out_conv)
    out_pool, cache_pool = cnn.max_pool_forward(out_relu, pool_height=2, pool_width=2, stride=2)
    out_flat, cache_flat = cnn.flatten_forward(out_pool)
    scores, cache_linear = cnn.linear_forward(out_flat, W2, b2)
    
    y_pred = np.argmax(scores, axis=1)
    
    plt.figure(figsize=(15, 4))
    for i in range(num_images):
        plt.subplot(2, num_images//2, i+1)
        plt.imshow(X[i, 0], cmap='gray')
        plt.title(f"True: {y_true[i]}, Pred: {y_pred[i]}")
        plt.axis('off')
    plt.show()

visualize_predictions(x_test[0:10],y_test[0:10], W1, b1, W2, b2, num_images=10)








    