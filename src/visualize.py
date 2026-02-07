"""
Module hiển thị và visualize dữ liệu, kết quả
"""
import numpy as np
import matplotlib.pyplot as plt
import random


def show_sample_images(x_train, y_train, num_images=9):
    """
    Hiển thị một số ảnh mẫu từ tập training
    
    Args:
        x_train: Dữ liệu training (raw, chưa reshape)
        y_train: Labels training (raw, chưa one-hot)
        num_images: Số ảnh muốn hiển thị (default: 9)
    """
    plt.rcParams['figure.figsize'] = [9, 9]
    
    rows = int(np.ceil(np.sqrt(num_images)))
    cols = rows
    
    plt.figure()
    for i in range(num_images):
        plt.subplot(rows, cols, i + 1)
        idx = random.randint(0, len(x_train) - 1)
        plt.imshow(x_train[idx], cmap='gray')
        plt.title(f"Label = {y_train[idx]}")
        plt.axis('off')
    
    plt.suptitle("Mẫu dữ liệu MNIST", fontsize=14)
    plt.tight_layout()
    plt.show()


def show_prediction(model, x_test, index=0):
    """
    Hiển thị ảnh và dự đoán của model
    
    Args:
        model: Keras model đã train
        x_test: Dữ liệu test (đã reshape thành 784)
        index: Index của ảnh muốn dự đoán
    """
    # Lấy ảnh và reshape để hiển thị
    image = x_test[index].reshape(28, 28)
    
    # Dự đoán
    prediction = model.predict(x_test[index].reshape(1, 784), verbose=0)
    predicted_digit = np.argmax(prediction)
    confidence = np.max(prediction) * 100
    
    # Hiển thị
    plt.figure(figsize=(6, 6))
    plt.imshow(image, cmap='gray')
    plt.title(f"Dự đoán: {predicted_digit} (Độ tin cậy: {confidence:.2f}%)")
    plt.axis('off')
    plt.show()
    
    print(f"Xác suất cho từng chữ số:")
    for i, prob in enumerate(prediction[0]):
        bar = "█" * int(prob * 30)
        print(f"  {i}: {prob*100:5.2f}% {bar}")


def show_multiple_predictions(model, x_test, y_test, num_images=9):
    """
    Hiển thị nhiều ảnh với dự đoán
    
    Args:
        model: Keras model đã train
        x_test: Dữ liệu test
        y_test: Labels test (one-hot encoded)
        num_images: Số ảnh muốn hiển thị
    """
    plt.rcParams['figure.figsize'] = [10, 10]
    
    rows = int(np.ceil(np.sqrt(num_images)))
    cols = rows
    
    # Random chọn các index
    indices = random.sample(range(len(x_test)), num_images)
    
    plt.figure()
    for i, idx in enumerate(indices):
        plt.subplot(rows, cols, i + 1)
        
        image = x_test[idx].reshape(28, 28)
        prediction = model.predict(x_test[idx].reshape(1, 784), verbose=0)
        predicted_digit = np.argmax(prediction)
        actual_digit = np.argmax(y_test[idx])
        
        plt.imshow(image, cmap='gray')
        
        # Màu xanh nếu đúng, đỏ nếu sai
        color = 'green' if predicted_digit == actual_digit else 'red'
        plt.title(f"Pred: {predicted_digit} | Actual: {actual_digit}", color=color)
        plt.axis('off')
    
    plt.suptitle("Kết quả dự đoán (Xanh=Đúng, Đỏ=Sai)", fontsize=14)
    plt.tight_layout()
    plt.show()


def plot_training_history(history):
    """
    Vẽ biểu đồ loss và accuracy trong quá trình training
    
    Args:
        history: History object từ model.fit()
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    # Plot loss
    axes[0].plot(history.history['loss'], 'b-', label='Loss')
    axes[0].set_title('Training Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].legend()
    axes[0].grid(True)
    
    # Plot accuracy
    axes[1].plot(history.history['accuracy'], 'g-', label='Accuracy')
    axes[1].set_title('Training Accuracy')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    axes[1].legend()
    axes[1].grid(True)
    
    plt.tight_layout()
    plt.show()
