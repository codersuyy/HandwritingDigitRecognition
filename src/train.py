"""
Module huấn luyện mô hình
"""


def train_model(model, x_train, y_train, batch_size=100, epochs=5):
    """
    Huấn luyện mô hình
    
    Args:
        model: Keras model đã compile
        x_train: Dữ liệu training
        y_train: Labels training
        batch_size: Kích thước batch (default: 100)
        epochs: Số epochs (default: 5)
        
    Returns:
        history: Lịch sử training
    """
    print("\n" + "="*50)
    print("BẮT ĐẦU HUẤN LUYỆN")
    print("="*50)
    print(f"Batch size: {batch_size}")
    print(f"Epochs: {epochs}")
    print("-"*50)
    
    history = model.fit(
        x_train, 
        y_train, 
        batch_size=batch_size, 
        epochs=epochs,
        verbose=1
    )
    
    print("\nHuấn luyện hoàn tất!")
    return history


def evaluate_model(model, x_test, y_test):
    """
    Đánh giá mô hình trên tập test
    
    Args:
        model: Keras model đã train
        x_test: Dữ liệu test
        y_test: Labels test
        
    Returns:
        tuple: (loss, accuracy)
    """
    print("\n" + "="*50)
    print("ĐÁNH GIÁ MÔ HÌNH")
    print("="*50)
    
    score = model.evaluate(x_test, y_test, verbose=0)
    
    print(f"Loss: {score[0]:.4f}")
    print(f"Accuracy: {score[1]*100:.2f}%")
    
    return score
