# 🌿 Ứng Dụng Nhận Diện Bệnh Lá Sắn

Ứng dụng web sử dụng Streamlit và Machine Learning để nhận diện các loại bệnh trên lá sắn từ ảnh tải lên.

## 📋 Mô tả

Ứng dụng này sử dụng mô hình ResNet50 kết hợp với SVM để phân loại ảnh lá sắn vào 5 lớp:
- **CBB** - Cassava Bacterial Blight (Bệnh héo vi khuẩn)
- **CBSD** - Cassava Brown Streak Disease (Bệnh sọc nâu)
- **CGM** - Cassava Green Mottle (Bệnh đốm xanh)
- **CMD** - Cassava Mosaic Disease (Bệnh khảm lá)
- **Healthy** - Lá khỏe mạnh

## 🚀 Cài đặt

### Yêu cầu hệ thống
- Python 3.8 trở lên
- Windows/Linux/MacOS

### Các bước cài đặt

1. **Clone hoặc tải repository về máy**

2. **Cài đặt các thư viện cần thiết:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Đảm bảo có đầy đủ các file:**
   - `app.py` - File chính của ứng dụng
   - `resnet50_svm_best_model.pkl` - File mô hình đã train (đặt ở thư mục gốc)
   - `raw/label_num_to_disease_map.json` - File mapping nhãn

## 📁 Cấu trúc thư mục

```
Project/
├── app.py                              # Ứng dụng Streamlit chính
├── requirements.txt                    # Danh sách thư viện Python
├── README.md                          # File hướng dẫn này
├── resnet50_svm_best_model.pkl       # Mô hình ML (cần có)
└── raw/
    ├── label_num_to_disease_map.json # Mapping các lớp bệnh
    └── train_images/                  # Thư mục ảnh training (không bắt buộc)
```

## ▶️ Chạy ứng dụng

Mở terminal/command prompt tại thư mục chứa `app.py` và chạy lệnh:

```bash
streamlit run app.py
```

Ứng dụng sẽ tự động mở trong trình duyệt tại địa chỉ: `http://localhost:8501`

## 🎯 Hướng dẫn sử dụng

1. **Tải ảnh lên:**
   - Click vào nút "Browse files" hoặc kéo thả ảnh vào vùng upload
   - Hỗ trợ định dạng: JPG, JPEG, PNG

2. **Xem kết quả:**
   - Ảnh gốc sẽ hiển thị bên trái
   - Kết quả dự đoán hiển thị bên phải với:
     - Tên loại bệnh được nhận diện
     - Độ tin cậy (confidence %)
     - Bảng chi tiết xác suất cho tất cả các lớp

3. **Thông tin bổ sung:**
   - Sidebar bên trái có giải thích về các loại bệnh
   - Hướng dẫn sử dụng đơn giản

## 🔧 Thông tin kỹ thuật

### Mô hình
- **Feature Extractor:** ResNet50 (pretrained trên ImageNet)
- **Classifier:** Support Vector Machine (SVM)
- **Input size:** 224x224 pixels
- **Preprocessing:** Normalize theo mean và std của ImageNet

### Thư viện chính
- `streamlit==1.28.0` - Framework web app
- `torch==2.0.1` - Deep learning framework
- `torchvision==0.15.2` - Computer vision với PyTorch
- `Pillow==10.0.0` - Xử lý ảnh
- `numpy==1.24.3` - Tính toán số học

## ❓ Xử lý lỗi thường gặp

### Lỗi: "File not found"
- Đảm bảo file `resnet50_svm_best_model.pkl` nằm ở thư mục gốc (cùng cấp với `app.py`)
- Kiểm tra file `raw/label_num_to_disease_map.json` có tồn tại

### Lỗi: "Module not found"
- Chạy lại lệnh: `pip install -r requirements.txt`
- Kiểm tra đã kích hoạt đúng Python environment chưa

### Lỗi khi tải mô hình
- File model có thể bị hỏng, cần tải lại
- Đảm bảo phiên bản Python và các thư viện tương thích

## 📊 Kết quả mong đợi

Ứng dụng sẽ hiển thị:
- ✅ Loại bệnh được nhận diện (hoặc Healthy nếu lá khỏe mạnh)
- 📊 Độ tin cậy của dự đoán (%)
- 📈 Bảng chi tiết xác suất của tất cả 5 lớp (sắp xếp giảm dần)

## 👨‍💻 Phát triển

Để chỉnh sửa hoặc cải thiện ứng dụng:
1. Mở file `app.py` trong editor
2. Thực hiện các thay đổi cần thiết
3. Lưu file và refresh trình duyệt (Streamlit sẽ tự động reload)

## 📝 Ghi chú

- Ứng dụng này chỉ nhận diện các bệnh lá sắn, không phù hợp cho các loại cây khác
- Độ chính xác phụ thuộc vào chất lượng ảnh đầu vào
- Nên chụp ảnh lá rõ ràng, có ánh sáng đầy đủ để có kết quả tốt nhất

## 📄 License

Dự án này được phát triển cho mục đích học tập và nghiên cứu.

---

**Chúc bạn sử dụng thành công! 🌿**
