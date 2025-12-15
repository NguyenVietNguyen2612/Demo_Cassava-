import streamlit as st
import joblib
import json
import numpy as np
from PIL import Image
import torch
import torchvision.transforms as transforms
from torchvision import models

# Load label mapping
@st.cache_data
def load_label_mapping():
    with open('raw/label_num_to_disease_map.json', 'r', encoding='utf-8') as f:
        return json.load(f)

# Load model
@st.cache_resource
def load_model():
    model = joblib.load('resnet50_svm_best_model.pkl')
    return model

# Preprocess image for ResNet50
def preprocess_image(image):
    # Define transforms for ResNet50
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])
    
    # Convert to RGB if needed
    if image.mode != 'RGB':
        image = image.convert('RGB')
    
    # Apply transforms
    img_tensor = transform(image)
    img_tensor = img_tensor.unsqueeze(0)  # Add batch dimension
    
    return img_tensor

# Extract features using ResNet50
@st.cache_resource
def load_feature_extractor():
    resnet = models.resnet50(pretrained=True)
    # Remove the final classification layer
    feature_extractor = torch.nn.Sequential(*list(resnet.children())[:-1])
    feature_extractor.eval()
    return feature_extractor

def extract_features(image_tensor, feature_extractor):
    with torch.no_grad():
        features = feature_extractor(image_tensor)
        features = features.view(features.size(0), -1)  # Flatten
    return features.numpy()

# Main app
def main():
    st.set_page_config(page_title="Cassava Disease Detection", page_icon="🌿", layout="wide")
    
    st.title("🌿 Nhận Diện Bệnh Lá Sắn")
    st.markdown("Tải lên ảnh lá sắn để nhận diện bệnh")
    
    # Load resources
    try:
        label_map = load_label_mapping()
        model = load_model()
        feature_extractor = load_feature_extractor()
    except FileNotFoundError as e:
        st.error(f"❌ Không tìm thấy file: {e}")
        st.info("Đảm bảo file 'resnet50_svm_best_model.pkl' và 'raw/label_num_to_disease_map.json' tồn tại")
        return
    
    # File uploader
    uploaded_files = st.file_uploader("Chọn ảnh lá sắn", type=['jpg', 'jpeg', 'png'], accept_multiple_files=True)
    
    if uploaded_files:
        st.write(f"📊 Đã tải lên {len(uploaded_files)} ảnh")
        
        with st.spinner("Đang phân tích..."):
            # Process each image
            results = []
            
            for uploaded_file in uploaded_files:
                try:
                    # Load image
                    image = Image.open(uploaded_file)
                    
                    # Preprocess image
                    img_tensor = preprocess_image(image)
                    
                    # Extract features
                    features = extract_features(img_tensor, feature_extractor)
                    
                    # Predict
                    prediction = model.predict(features)[0]
                    
                    # Get confidence scores
                    if hasattr(model, 'decision_function'):
                        decision_scores = model.decision_function(features)[0]
                        exp_scores = np.exp(decision_scores - np.max(decision_scores))
                        probabilities = exp_scores / exp_scores.sum()
                        confidence = probabilities[prediction] * 100
                    elif hasattr(model, 'predict_proba'):
                        probabilities = model.predict_proba(features)[0]
                        confidence = probabilities[prediction] * 100
                    else:
                        confidence = None
                        probabilities = None
                    
                    # Get disease name
                    disease_name = label_map[str(prediction)]
                    
                    results.append({
                        'file_name': uploaded_file.name,
                        'image': image,
                        'disease': disease_name,
                        'confidence': confidence,
                        'probabilities': probabilities,
                        'prediction': prediction
                    })
                except Exception as e:
                    st.error(f"❌ Lỗi xử lý {uploaded_file.name}: {str(e)}")
            
            # Display results in grid
            if results:
                # Display all images with results
                cols_per_row = 3
                num_rows = (len(results) + cols_per_row - 1) // cols_per_row
                
                for row in range(num_rows):
                    cols = st.columns(cols_per_row)
                    for col_idx in range(cols_per_row):
                        result_idx = row * cols_per_row + col_idx
                        if result_idx < len(results):
                            result = results[result_idx]
                            
                            with cols[col_idx]:
                                st.image(result['image'], use_column_width=True)
                                st.markdown(f"**📄 {result['file_name']}**")
                                
                                disease = result['disease']
                                if disease == "Healthy":
                                    st.success(f"✅ {disease}")
                                else:
                                    st.warning(f"⚠️ {disease}")
                                
                                if result['confidence'] is not None:
                                    st.metric("Độ tin cậy", f"{result['confidence']:.2f}%")
                
                # Summary table of all results
                st.divider()
                st.subheader("📊 Bảng tóm tắt kết quả")
                
                summary_data = []
                for result in results:
                    summary_data.append({
                        "Ảnh": result['file_name'],
                        "Loại bệnh": result['disease'],
                        "Độ tin cậy (%)": f"{result['confidence']:.2f}" if result['confidence'] is not None else "N/A"
                    })
                
                st.table(summary_data)
                
                # Detailed results for each image
                st.divider()
                st.subheader("📈 Chi tiết dự đoán từng ảnh")
                
                for result in results:
                    with st.expander(f"🔍 Chi tiết - {result['file_name']}"):
                        if result['probabilities'] is not None:
                            detail_data = []
                            for idx, prob in enumerate(result['probabilities']):
                                detail_data.append({
                                    "Loại bệnh": label_map[str(idx)],
                                    "Xác suất (%)": f"{prob * 100:.2f}"
                                })
                            
                            detail_data.sort(key=lambda x: float(x["Xác suất (%)"]), reverse=True)
                            st.table(detail_data)

    # Sidebar with info
    with st.sidebar:
        st.header("Thông tin")
        st.markdown("""
        ### Các loại bệnh:
        - 🦠 **CBB**: Cassava Bacterial Blight
        - 🟤 **CBSD**: Cassava Brown Streak Disease
        - 🟢 **CGM**: Cassava Green Mottle
        - 🔶 **CMD**: Cassava Mosaic Disease
        - ✅ **Healthy**: Lá khỏe mạnh
        
        ### Hướng dẫn:
        1. Chọn file ảnh lá sắn
        2. Chờ hệ thống phân tích
        3. Xem kết quả và độ tin cậy
        """)

if __name__ == "__main__":
    main()
