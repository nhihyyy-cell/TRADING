# 📈 HOSE RSI + MACD → Top 5 → Minimum Variance Portfolio Optimizer

Ứng dụng web **Streamlit** tối ưu hóa danh mục cổ phiếu HOSE theo đúng quy trình định lượng từ notebook `RSI_MACD_Top5_MinimumVariance_HOSE_2020_2023.ipynb`, tích hợp **trợ lý phân tích AI bằng Gemini API** (`google-genai` & Interactions API).

> **Lưu ý:** Toàn bộ kết quả là mô phỏng nghiên cứu lịch sử trên dữ liệu đầu vào, **không phải khuyến nghị đầu tư tài chính**.

---

## ✨ Tính năng chính

1. **Chuẩn xác theo Notebook gốc**:
   - Đọc CSV giá cổ phiếu (hỗ trợ cả cột thừa cuối dòng như `HOSE_2020_2023.csv`), tùy chọn giá điều chỉnh (`adj_open`/`adj_close`), lịch sử thành viên Universe (point-in-time) và chế độ dữ liệu giả định (**DEMO**).
   - Tính **Wilder RSI** và **MACD** chuẩn hóa histogram (`hist / close`), cache theo chu kỳ.
   - Sàng lọc động lượng (`rsi_min ≤ RSI ≤ rsi_max`, `MACD histogram > 0`, đủ cửa sổ lợi suất `lookback`), xếp hạng percentile và chọn tối đa **Top 5** mã.
   - Phân bổ **Minimum Variance** có giới hạn tỷ trọng (`max_weight`), ước lượng hiệp phương sai bằng **Ledoit–Wolf shrinkage**, giải bằng `SLSQP`.
   - Mô phỏng **tái cân bằng hàng tháng** (tín hiệu cuối tháng `T`, khớp lệnh `Open T+1`), phương trình cân bằng phí `brentq`, và quy tắc bảo thủ **không khớp lệnh vào phiên `volume = 0`**.
   - **Grid Search** trên tập Training (khóa tham số tốt nhất theo Sharpe Training trước khi đánh giá ngoài mẫu Test) và đối chứng với **Equal Weight (Top 5)**.
2. **Giao diện Web tương tác (Plotly)**:
   - Đường cong vốn (Base 100), Drawdown (%), lợi suất theo tháng.
   - Phân bổ danh mục gần nhất (bar & donut), lịch sử tỷ trọng qua các tháng, nhật ký lệnh chi tiết.
   - Phân tích Grid Search (biểu đồ thanh Top cấu hình, heatmap `weight_rsi × lookback`, scatter Risk–Return).
   - Soi chỉ báo kỹ thuật (Close, RSI, MACD/Signal/Histogram) cho từng mã cổ phiếu.
3. **Kiểm thử tự động & Xuất Excel 12 sheet**:
   - Hiển thị đầy đủ kiểm tra tính toàn vẹn giống Cell 15 trong notebook (không rò rỉ dữ liệu, không âm tiền mặt, không vượt trần tỷ trọng, không khớp phiên `volume = 0`).
   - Tải xuống file `RSI_MACD_Portfolio_Results.xlsx` gồm đầy đủ 12 sheet: `Summary`, `Config`, `Training_Grid`, `Train_Equity`, `Test_Equity`, `Equal_Equity`, `Test_Weights`, `Test_Trades`, `Train_Weights`, `Train_Trades`, `Equal_Weights`, `Equal_Trades`.
4. **🤖 Trợ lý phân tích AI Gemini API** *(tùy chọn)*:
   - Sử dụng SDK chính thức `google-genai>=3.8.0` và **Interactions API** (`gemini-4-hydrogen` / `gemini-3.5-flash-lite`) với streaming thời gian thực.
   - **Báo cáo phân tích tự động**: Giải thích hiệu suất Min Variance vs Equal Weight, đánh giá rủi ro overfitting & dữ liệu, nhận xét danh mục tái cân bằng gần nhất.
   - **Chat nhiều lượt (`previous_interaction_id`)**: Hỏi đáp trực tiếp xoay quanh kết quả backtest hiện tại.

---

## 📁 Cấu trúc thư mục khi tải lên GitHub

```text
your-repo/
├── app.py
├── requirements.txt
├── README.md
└── HOSE_2020_2023.csv   # (tùy chọn — hoặc upload trực tiếp trên web)
```

---

## 🚀 Hướng dẫn triển khai lên Streamlit Community Cloud

1. Tạo một repository mới trên **GitHub** và tải lên 3 file: `app.py`, `requirements.txt`, `README.md` (có thể tải kèm `HOSE_2020_2023.csv` nếu muốn app tự động nạp sẵn).
2. Truy cập [share.streamlit.io](https://share.streamlit.io/) và đăng nhập bằng GitHub.
3. Chọn **Create app** → chọn repository, nhánh (`main`), và **Main file path**: `app.py`.
4. *(Tùy chọn – bật Trợ lý AI Gemini)*: Vào **App Settings → Secrets**, thêm:
   ```toml
   GEMINI_API_KEY = "AIza..."
   ```
   Bạn có thể lấy API key miễn phí/trả phí tại [Google AI Studio](https://aistudio.google.com/apikey).
   **Không bao giờ commit API key trực tiếp lên GitHub.**
5. Nhấn **Deploy** và chờ ứng dụng khởi chạy.

---

## 💻 Chạy thử trên máy cá nhân (Local)

```bash
pip install -r requirements.txt
streamlit run app.py
```

Hoặc đặt biến môi trường trước khi chạy nếu muốn dùng Gemini AI:

```bash
# Windows PowerShell
$env:GEMINI_API_KEY="AIza..."
streamlit run app.py

# macOS / Linux
export GEMINI_API_KEY="AIza..."
streamlit run app.py
```

---

## 📊 Định dạng dữ liệu CSV

- Bắt buộc: `date`, `ticker`, `adj_open`, `adj_close` (hoặc `open`, `close` nếu tắt tùy chọn giá điều chỉnh).
- Khuyến nghị: `volume` (để bật kiểm tra không khớp lệnh vào phiên `volume = 0`).
- Định dạng ngày mặc định: `%m/%d/%Y` (phù hợp với `HOSE_2020_2023.csv`, ví dụ `1/2/2020`, `12/29/2023`). Có thể đổi sang `%Y-%m-%d`, `%d/%m/%Y` hoặc chế độ tự động ngay trên sidebar.

---

## 📌 Kết quả tham chiếu (từ Notebook gốc trên HOSE 2020–2023)

- **Dữ liệu:** 100 mã × 1.000 phiên (100.000 bản ghi; 383 dòng `volume = 0`).
- **Phân chia:** Warm-up 2020 | Training: `04/01/2021 → 31/01/2023` | Test: `01/02/2023 → 29/12/2023`.
- **Cấu hình tốt nhất (49 cấu hình):** RSI `14`, MACD `8/21/5`, RSI weight `70%` / MACD `30%`, `max_weight = 30%`, `lookback = 63`, Top `5`.
- **Training Min Variance:** Return `265,72%`, Sharpe `2,0291`, MDD `-32,73%`.
- **Test Min Variance:** Return `10,21%`, Sharpe `0,5096`, MDD `-22,55%`.
- **Test Equal Weight:** Return `1,80%`, Sharpe `0,2174`, MDD `-24,88%`.

---

## 🔮 Gợi ý mở rộng với Gemini API

- **Decisions API (`gemini-decision-2`)**: Chấm điểm xác suất có hiệu chỉnh (calibrated score/choice) cho rủi ro chế độ thị trường hoặc kiểm duyệt chất lượng bộ tham số trước khi triển khai.
- **Deep Research Agent (`deep-research-preview-04-2026`)**: Tự động tổng hợp tin tức ngành và báo cáo tài chính gần nhất của 5 mã cổ phiếu trong danh mục Top 5 HOSE.
- **Structured Output (JSON Schema)**: Xuất báo cáo kiểm toán rủi ro danh mục dưới dạng JSON chuẩn để lưu trữ hoặc tích hợp vào quy trình báo cáo nội bộ.
