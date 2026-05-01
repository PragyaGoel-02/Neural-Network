import numpy as np

def conv2d(image, kernel):
    h, w = image.shape
    kh, kw = kernel.shape
    output = np.zeros((h - kh + 1, w - kw + 1))

    for i in range(output.shape[0]):
        for j in range(output.shape[1]):
            region = image[i:i+kh, j:j+kw]
            output[i, j] = np.sum(region * kernel)

    return output

def relu(x):
    return np.maximum(0, x)

def max_pool(image, size=2, stride=2):
    h, w = image.shape
    output = np.zeros((h//2, w//2))

    for i in range(0, h, stride):
        for j in range(0, w, stride):
            region = image[i:i+size, j:j+size]
            output[i//2, j//2] = np.max(region)

    return output

image = np.array([
    [1, 2, 0, 3, 1, 2],
    [4, 6, 6, 8, 4, 3],
    [3, 1, 1, 0, 2, 4],
    [1, 2, 2, 4, 1, 0],
    [5, 2, 1, 3, 2, 1],
    [0, 1, 3, 1, 7, 8]
])

kernel = np.array([
    [1, 0, -1],
    [1, 0, -1],
    [1, 0, -1]
])

conv = conv2d(image, kernel)
activated = relu(conv)
pooled = max_pool(activated)

print("Convolution Output:\n", conv)
print("\nAfter ReLU:\n", activated)
print("\nAfter Max Pooling:\n", pooled)