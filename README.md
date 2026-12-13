# Hệ thống phân loại mức độ khẩn cấp của ticket hỗ trợ (ITSM)

## Giới thiệu

Dự án tự động hóa khâu **tiếp nhận và điều phối ticket hỗ trợ kỹ thuật** bằng NLP và Machine Learning. Với mỗi ticket, hệ thống:

1. Lọc spam và gộp ticket trùng.
2. Chạy song song hai model: phân loại **loại vấn đề** và **mức độ khẩn cấp**, kèm confidence score.
3. Gắn cờ xem lại khi confidence thấp. Bước gọi LLM đang chờ tích hợp.
4. Áp dụng SLA rule để xác định priority (P1–P4), deadline và team xử lý.
5. Đưa ticket vào hàng đợi, ghi nhận phản hồi của nhân viên để train lại.

## Kiến trúc

<img width="8010" height="9360" alt="AI2027_Conquer_System_Pipeline_Final drawio" src="https://github.com/user-attachments/assets/848fd650-a877-45fb-acf8-fe3a52aa5fe5" />

## Công nghệ sử dụng

| Nhóm             | Công nghệ              |
| ---------------- | ---------------------- |
| Ngôn ngữ         | Python 3.10+           |
| Giao diện        | Streamlit              |
| Machine Learning | CatBoost, scikit-learn, fastembed (ONNX) |
| Xử lý dữ liệu    | pandas                 |
| Lưu trữ          | SQLite                 |
| Kiểm thử         | pytest                 |

## Kiến trúc hệ thống

[Polaris Support Tickets v2](https://huggingface.co/datasets/VladislavMarinovich/polaris-support-tickets-v2): ticket hỗ trợ **mô phỏng**, tiếng Anh. Chi tiết xem [data/README.md](data/README.md).

## Model 1: Phân loại loại vấn đề (problem type)

- **Đầu vào:** nội dung ticket (`content`).
- **Đầu ra:** một trong 8 nhãn (`alerts`, `attribution`, `billing`, `connectors`, `dashboards`, `northstar`, `reports`, `users_workspace`) và confidence score.
- **Tiền xử lý:** chuyển chữ thường; che email, URL, số; bỏ dấu câu; loại ticket trùng trong tập train.

### Thuật toán baseline: Decision Tree

Dùng đặc trưng TF-IDF (1–2 từ). Đơn giản, train nhanh, làm mốc so sánh.

### Thuật toán chính: CatBoost

Gradient boosting, nhận trực tiếp văn bản qua `text_features`. Cấu hình: 500 vòng, learning rate 0.15, depth 6, cân bằng trọng số lớp.

### Kết quả trên tập test

| Thuật toán                      | Accuracy  | Macro-F1  | ECE (càng thấp càng tốt) | Macro-F1 khi xóa từ khóa |
| ------------------------------- | --------- | --------- | ------------------------ | ------------------------ |
| Decision Tree (baseline)        | 0.975     | 0.971     | 0.025                    | 0.521                    |
| **CatBoost (chính)**            | **0.996** | **0.995** | **0.005**                | 0.965                    |
| Logistic Regression (đối chứng) | 0.999     | 0.999     | 0.027                    | 0.984                    |

_Xóa từ khóa:_ bỏ các từ như `dashboard`, `billing`, `connector` khỏi ticket test để xem model có phụ thuộc vào từ khóa không.

### Kết luận

**Sử dụng CatBoost** cho hệ thống:

- Tốt hơn baseline ở cả bốn chỉ số, và bền hơn rõ rệt khi thiếu từ khóa.
- Confidence sát với độ chính xác thực tế (ECE thấp nhất), phù hợp để quyết định khi nào gọi LLM.

**Hạn chế:** Logistic Regression có Accuracy và Macro-F1 cao hơn CatBoost một chút. Điểm số cao một phần do dữ liệu mô phỏng khá dễ, nên kết quả trên ticket thật có thể thấp hơn.

## Model 2: Phân loại mức độ khẩn cấp (urgent level)

- **Đầu vào** là nội dung tiếng Anh của ticket trong cột `content`.
- **Đầu ra** gồm điểm tin cậy và một trong bốn nhãn `critical`, `high`, `medium`, `low`. Luật SLA chuyển các nhãn này thành P1–P4.
- **Chuẩn bị dữ liệu** gồm lọc ticket trống, chuẩn hóa nội dung để nhận diện bản sao và loại các bản sao hoặc sự cố lặp qua các tập theo thời gian.

### Thuật toán baseline: TF-IDF + Logistic Regression

Dùng TF-IDF kết hợp theo từ (1–2 gram) và cụm 3–5 ký tự trong từ, kết hợp `LogisticRegression(C=0.25, class_weight="balanced")`. Mô hình đơn giản, chạy nhanh và làm mốc so sánh chính.

### Thuật toán chính: BGE-small + Logistic Regression

Dùng mô hình Sentence Embedding `BAAI/bge-small-en-v1.5` (chạy bản ONNX nhẹ trên CPU qua `fastembed`) để chuyển văn bản thành vector ngữ nghĩa 384 chiều, sau đó phân loại bằng `LogisticRegression(C=5.0, class_weight="balanced")`.

### Thuật toán đối chứng: TF-IDF + Random Forest

Random Forest dùng TF-IDF theo từ, độ sâu tối đa 64, ít nhất hai mẫu mỗi lá và cân bằng trọng số lớp.

### Kết quả trên tập validation và test

Ba mô hình được đánh giá trên cùng hai tập Polaris theo thời gian sau khi lọc trùng: tập **validation** (2.246 ticket, gồm **258 ca `critical`**) và tập **test** (2.286 ticket, gồm **24 ca `critical`**).

**Tập validation (2.246 ticket — 258 ca `critical`):**

| Thuật toán | Accuracy | Macro-F1 | Recall `critical` | ECE (càng thấp càng tốt) |
| --- | ---: | ---: | ---: | ---: |
| **BGE-small + Logistic Regression (model chính)** | 99,60% | 0,9950 | **100,00%** | **0,0256** |
| TF-IDF + Logistic Regression (baseline) | 99,78% | 0,9973 | 100,00% | 0,0822 |
| TF-IDF + Random Forest (đối chứng) | 99,64% | 0,9963 | 99,61% | 0,1659 |

**Tập test (2.286 ticket — 24 ca `critical`):**

| Thuật toán | Accuracy | Macro-F1 | Recall `critical` | ECE (càng thấp càng tốt) |
| --- | ---: | ---: | ---: | ---: |
| **BGE-small + Logistic Regression (model chính)** | 98,78% | 0,9735 | **95,83%** | **0,0316** |
| TF-IDF + Logistic Regression (baseline) | 99,13% | 0,9770 | 95,83% | 0,0929 |
| TF-IDF + Random Forest (đối chứng) | 99,13% | 0,9707 | 87,50% | 0,1848 |

### Kết luận

**Sử dụng BGE-small + Logistic Regression (`C=5.0`) cho hệ thống.**

- Trên cả hai tập validation và test, **BGE-small + Logistic Regression** giữ ổn định độ chính xác (~99%) và có **ECE thấp nhất** (`0,0256` trên validation và `0,0316` trên test) — thấp hơn khoảng **3 lần** so với baseline TF-IDF (`0,0822` / `0,0929`) và hơn **6 lần** so với Random Forest (`0,1659` / `0,1848`), giúp nhánh quyết định gọi LLM khi `confidence < 0,5` hoạt động tin cậy hơn.
- Đạt Recall `critical` **100,00%** (258/258) trên tập validation và **95,83%** (23/24) trên tập test (cao hơn **87,50%** của Random Forest), đồng thời chuyển văn bản bằng Sentence Embedding (`BAAI/bge-small-en-v1.5`) giúp mô hình nắm bắt ngữ nghĩa cả câu thay vì chỉ khớp từ khóa như TF-IDF.
- File classifier chỉ nặng ~6,9 KB, tốc độ suy luận trên CPU ~10–80 ms/ticket và dễ retrain định kỳ mà không cần GPU.

**Hạn chế.** Polaris là bộ dữ liệu mô phỏng với phân bố nhãn gắn chặt theo loại sự cố và một số chủ đề không có mẫu `high`/`critical`. Do đó, với các ticket quá ngắn (thiếu ngữ cảnh ảnh hưởng) hoặc tình huống lạ ngoài miền Polaris, hệ thống vẫn cần kết hợp nhánh **LLM fallback** và vòng lặp **Continuous Learning** từ phản hồi của nhân viên.

## Gọi LLM và SLA rule

**Xử lý confidence thấp.** Hệ thống dùng ngưỡng mặc định 0,5, có thể chỉnh trên giao diện. Với phiên bản hiện tại, LLM fallback đang chờ tích hợp và ticket có confidence thấp được gắn cờ để nhân viên xem lại.

**SLA rule:**

| Urgent level | Priority | Thời hạn gốc |
| ------------ | -------- | ------------ |
| critical     | P1       | 1 giờ        |
| high         | P2       | 4 giờ        |
| medium       | P3       | 24 giờ       |
| low          | P4       | 72 giờ       |

Thời hạn được nhân với hệ số theo khách hàng (enterprise 0.5, growth 0.75, starter 1.0), tính từ lúc khách gửi. Các hệ số và tên team là giá trị tạm, sửa trong `ticket_system/config.py`.

## Cấu trúc thư mục

```
.
├── Dashboard/
│   └── Web_UI.py              # Giao diện Streamlit (file chạy chính)
├── ticket_system/             # Logic xử lý
│   ├── config.py              # Ngưỡng, SLA, team
│   ├── pipeline.py            # Luồng xử lý chính
│   ├── preprocessing.py       # Làm sạch văn bản
│   ├── filters.py             # Lọc spam, ticket trùng
│   ├── sla.py                 # Priority, deadline, team
│   ├── storage.py             # Lưu ticket vào SQLite
│   ├── report.py              # Bảng dữ liệu, xuất CSV
│   ├── llm_fallback.py        # Chỗ gọi API LLM (đang trống)
│   └── classifiers/
│       ├── base.py            # Khuôn chung cho model
│       ├── problem_type.py    # Model 1
│       └── urgency.py         # Model 2
├── models/                    # Model Problem Type và Urgency
├── data/                      # Dữ liệu train, validation, test
├── training/                  # Script train lại hai model
├── tests/                     # Kiểm thử
├── docs/                      # Ảnh kiến trúc, kế hoạch
├── notebooks/                 # Notebook thử nghiệm
└── requirements.txt
```

## Cài đặt và chạy

```bash
pip install -r requirements.txt
```

Nhánh này có sẵn hai model trong `models/problem_type/` và `models/urgency/`. Nếu cần train lại, chạy các lệnh sau.

```bash
python training/train_problem_type.py
python training/train_urgency.py
```

Chạy ứng dụng và kiểm thử:

```bash
streamlit run Dashboard/Web_UI.py
python -m pytest
```

Ví dụ file JSON đầu vào:

```json
{
  "content": "I was double charged on my latest invoice.",
  "customer_tier": "growth",
  "time_at": "2026-12-10T10:00:00+07:00"
}
```
