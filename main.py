"""
Main script - Chương trình chính để chạy nhận dạng chữ số viết tay

Bài học nhập môn Machine Learning và CNN
"""
from src.data_loader import load_mnist_data, preprocess_data
from src.model import build_model, compile_model, get_model_summary
from src.train import train_model, evaluate_model
from src.visualize import (
    show_sample_images, 
    show_prediction, 
    show_multiple_predictions,
    plot_training_history
)


def main():
    print("="*60)
    print("   NHẬN DẠNG CHỮ SỐ VIẾT TAY - MNIST DATASET")
    print("   Bài học nhập môn Machine Learning & CNN")
    print("="*60)
    
    # ===== BƯỚC 1: Load dữ liệu =====
    print("\n[BƯỚC 1] Tải dữ liệu MNIST...")
    (x_train_raw, y_train_raw), (x_test_raw, y_test_raw) = load_mnist_data()
    
    # Hiển thị một số ảnh mẫu
    print("\nHiển thị một số ảnh mẫu từ tập training...")
    show_sample_images(x_train_raw, y_train_raw, num_images=9)
    
    # ===== BƯỚC 2: Tiền xử lý dữ liệu =====
    print("\n[BƯỚC 2] Tiền xử lý dữ liệu...")
    x_train, y_train, x_test, y_test = preprocess_data(
        x_train_raw, y_train_raw, x_test_raw, y_test_raw
    )
    
    # ===== BƯỚC 3: Xây dựng model =====
    print("\n[BƯỚC 3] Xây dựng mô hình Neural Network...")
    model = build_model()
    model = compile_model(model)
    get_model_summary(model)
    
    # ===== BƯỚC 4: Huấn luyện model =====
    print("\n[BƯỚC 4] Huấn luyện mô hình...")
    history = train_model(model, x_train, y_train, batch_size=100, epochs=5)
    
    # Vẽ biểu đồ training
    plot_training_history(history)
    
    # ===== BƯỚC 5: Đánh giá model =====
    print("\n[BƯỚC 5] Đánh giá mô hình trên tập test...")
    score = evaluate_model(model, x_test, y_test)
    
    # ===== BƯỚC 6: Dự đoán =====
    print("\n[BƯỚC 6] Thử nghiệm dự đoán...")
    
    # Hiển thị dự đoán cho 1 ảnh
    print("\nDự đoán cho 1 ảnh:")
    show_prediction(model, x_test, index=10)
    
    # Hiển thị nhiều dự đoán
    print("\nHiển thị nhiều dự đoán:")
    show_multiple_predictions(model, x_test, y_test, num_images=9)
    
    print("\n" + "="*60)
    print("   HOÀN TẤT!")
    print("="*60)
    
    return model


if __name__ == "__main__":
    model = main()
