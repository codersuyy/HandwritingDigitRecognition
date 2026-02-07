"""
Module định nghĩa và xây dựng mô hình Neural Network
"""
from keras.models import Sequential
from keras.layers import Dense, Activation


def build_model():
    """
    Xây dựng mô hình Neural Network cho nhận dạng chữ số
    
    Kiến trúc:
        - Input: 784 neurons (28x28 pixels)
        - Hidden Layer 1: 10 neurons + ReLU
        - Hidden Layer 2: 20 neurons + ReLU
        - Output: 10 neurons + Softmax (0-9 digits)
    
    Returns:
        model: Keras Sequential model
    """
    model = Sequential()
    
    # Input layer + Hidden layer 1
    model.add(Dense(10, input_shape=(784,)))
    model.add(Activation('relu'))
    
    # Hidden layer 2
    model.add(Dense(20))
    model.add(Activation('relu'))
    
    # Output layer
    model.add(Dense(10))
    model.add(Activation('softmax'))
    
    return model


def compile_model(model):
    """
    Compile mô hình với optimizer và loss function
    
    Args:
        model: Keras model cần compile
        
    Returns:
        model: Model đã được compile
    """
    model.compile(
        loss='categorical_crossentropy',
        optimizer='adam',
        metrics=['accuracy']
    )
    print("Model đã được compile!")
    return model


def get_model_summary(model):
    """
    In ra summary của model
    
    Args:
        model: Keras model
    """
    print("\n" + "="*50)
    print("MODEL SUMMARY")
    print("="*50)
    model.summary()


if __name__ == "__main__":
    # Test module
    model = build_model()
    model = compile_model(model)
    get_model_summary(model)
