# SmartEdu_advisor

> **Student Academic Performance Classification with Explainable AI (XAI) & Generative AI Advisory**

SmartEdu_advisor là hệ thống phân loại kết quả học tập 4 mức (*Needs Improvement, Average, Good, Excellent*) kết hợp **Explainable AI (LIME)** để chẩn đoán nguyên nhân gốc rễ và **Generative AI (Gemini 2.0 Flash / Groq Llama 3.3 70B)** để tự động tạo lộ trình tư vấn học tập cá nhân hóa.

---

## Tính năng nổi bật

- **Phân loại 4 mức điểm (Soft-Voting Ensemble)**: Kết hợp xác suất từ 4 thuật toán (**Random Forest, XGBoost, CatBoost, Logistic Regression**) trên dữ liệu đã chia 80/20 và cân bằng lớp bằng **SMOTE** (trên tập train).
- **Chẩn đoán nguyên nhân gốc rễ (XAI - LIME)**: Tách bạch **Retention Factors** (yếu tố giữ vững điểm số) và **Risk Factors** (yếu tố kéo điểm xuống) cho từng sinh viên.
- **Tư vấn cá nhân hóa (GenAI)**: Chuyển hóa trọng số toán học từ LIME thành kế hoạch hành động cụ thể qua **Gemini 2.0 Flash** và **Groq Llama 3.3 70B**.
- **Dashboard & Báo cáo tự động**: Giao diện **Streamlit** trực quan hỗ trợ 3 nhóm hồ sơ điển hình (*Low Income, High Income, Burnout-risk*) cùng báo cáo chẩn đoán tự động.

---

## Kiến trúc Hệ thống (4-Layer Architecture)

```mermaid
flowchart LR
    A[Data Layer<br/>Preprocessing & SMOTE] --> B[Prediction Layer<br/>Soft-Voting Ensemble]
    B --> C[XAI Layer<br/>LIME Weights]
    C --> D[Advisory Layer<br/>Gemini 2.0 / Llama 3.3]
    D --> E[Streamlit Dashboard<br/>& Diagnostic Reports]
```

| Tầng xử lý | File | Vai trò chính |
| :--- | :--- | :--- |
| **Data Layer** | `src/data_layer.py` | Đọc dữ liệu, mã hóa, chuẩn hóa, chia 80/20 và áp dụng SMOTE trên tập train |
| **Prediction Layer** | `src/prediction_layer.py` | Huấn luyện & suy luận bằng Soft-Voting Ensemble (RF, XGBoost, CatBoost, LR) |
| **XAI Layer** | `src/xai_layer.py` | Tính trọng số LIME cục bộ, phân tách Retention Factors & Risk Factors |
| **Advisory Layer** | `src/advisory_layer.py` | Kết hợp `prompts/` và trọng số LIME để gọi Gemini 2.0 Flash / Groq Llama 3.3 70B |
| **UI & Pipeline** | `src/app/app.py`, `src/main.py` | Giao diện Streamlit Dashboard và luồng chạy backend tự động |

---

## Tech Stack

| Thành phần | Công nghệ sử dụng |
| :--- | :--- |
| **Ngôn ngữ** | Python |
| **Machine Learning** | Scikit-learn, XGBoost, CatBoost, imbalanced-learn (SMOTE) |
| **Explainable AI** | LIME |
| **Generative AI** | Google GenAI (`Gemini 2.0 Flash`), Groq API (`Llama-3.3-70b`) |
| **Giao diện** | Streamlit |
| **Xử lý dữ liệu** | Pandas, NumPy |

---

## Cấu trúc thư mục

```text
SmartEdu_advisor/
├── data/
│   └── raw/
│       └── StudentPerformanceFactors.csv   # Dữ liệu đầu vào chính
├── create_db.py                            # Khởi tạo cơ sở dữ liệu
├── config.yaml                             # Cấu hình tham số hệ thống & mô hình
├── requirements.txt                        # Danh sách thư viện phụ thuộc
├── prompts/
│   ├── format_constraints.txt              # Ràng buộc định dạng đầu ra cho LLM
│   └── meta_prompt.txt                     # System Prompt định danh vai trò cố vấn AI
├── src/
│   ├── app/
│   │   └── app.py                          # Giao diện Web Dashboard (Streamlit)
│   ├── advisory_layer.py                   # Tầng Tư vấn: Gọi API LLM (Gemini/Groq)
│   ├── data_layer.py                       # Tầng Dữ liệu: Tiền xử lý, mã hóa, SMOTE
│   ├── prediction_layer.py                 # Tầng Dự đoán: Soft-Voting Ensemble
│   ├── xai_layer.py                        # Tầng Giải thích: Thuật toán LIME
│   ├── main.py                             # Luồng xử lý backend tự động
│   └── utils.py                            # Các hàm tiện ích dùng chung
└── README.md
```

---

## Hướng dẫn cài đặt & Chạy ứng dụng

### 1. Khởi tạo môi trường ảo & Cài đặt thư viện
```bash
# Tạo môi trường ảo
python -m venv venv

# Kích hoạt trên Windows
venv\Scripts\activate
# Hoặc trên macOS/Linux
source venv/bin/activate

# Cài đặt thư viện
pip install -r requirements.txt
```

### 2. Cấu hình biến môi trường
Tạo file `.env` tại thư mục gốc của dự án:
```env
GEMINI_API_KEYS="your_google_gemini_api_key_here"
GROQ_API_KEY="your_groq_api_key_here"
```

### 3. Khởi tạo Database & Chạy hệ thống
```bash
# Khởi tạo database
python create_db.py

# Chạy luồng backend (tùy chọn)
python -m src.main

# Khởi chạy Streamlit Dashboard
streamlit run src/app/app.py
```
Nhấn `Ctrl + C` trong terminal để dừng ứng dụng.
