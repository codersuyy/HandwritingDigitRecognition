"""
Module xử lý và load dữ liệu MNIST
"""
import numpy as np
from keras.datasets import mnist
from keras.utils import to_categorical


def load_mnist_data():
    """
    Load dữ liệu MNIST từ Keras datasets
    
    Returns:
        tuple: (x_train, y_train), (x_test, y_test) - dữ liệu raw
    """
    print("Đang tải dữ liệu MNIST...")
    (x_train, y_train), (x_test, y_test) = mnist.load_data()
    print(f"x_train shape: {x_train.shape}")
    print(f"y_train shape: {y_train.shape}")
    print(f"x_test shape: {x_test.shape}")
    print(f"y_test shape: {y_test.shape}")
    return (x_train, y_train), (x_test, y_test)


def preprocess_data(x_train, y_train, x_test, y_test):
    """
    Tiền xử lý dữ liệu: reshape, normalize và one-hot encode
    
    Args:
        x_train: Dữ liệu training images
        y_train: Labels training
        x_test: Dữ liệu test images
        y_test: Labels test
        
    Returns:
        tuple: Dữ liệu đã được xử lý
    """
    # Reshape từ 28x28 thành vector 784
    x_train = x_train.reshape(60000, 784)
    x_test = x_test.reshape(10000, 784)
    
    # Chuyển sang float32 và normalize về [0, 1]
    x_train = x_train.astype('float32') / 255
    x_test = x_test.astype('float32') / 255
    
    # One-hot encode labels
    y_train = to_categorical(y_train, 10)
    y_test = to_categorical(y_test, 10)
    
    print("Dữ liệu đã được tiền xử lý!")
    print(f"x_train shape sau xử lý: {x_train.shape}")
    print(f"y_train shape sau xử lý: {y_train.shape}")
    
    return x_train, y_train, x_test, y_test


if __name__ == "__main__":
    # Test module
    (x_train, y_train), (x_test, y_test) = load_mnist_data()
    x_train, y_train, x_test, y_test = preprocess_data(x_train, y_train, x_test, y_test)
