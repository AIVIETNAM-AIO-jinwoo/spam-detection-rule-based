"""Phase 2 – Giải pháp học máy (nhóm B: Logistic Regression).

Mọi thứ chỉ dùng thư viện chuẩn Python, để đọc được từng dòng:
  features.py      Biến tin nhắn thành vector thưa (TF-IDF, n-gram ký tự, đặc trưng tự thiết kế)
  linear.py        Logistic Regression và Linear SVM, học bằng gradient descent
  naive_bayes.py   Multinomial Naive Bayes, để so sánh
  selection.py     Chia k-fold phân tầng, chọn ngưỡng, quét siêu tham số
  classifier.py    Ghép đặc trưng + mô hình thành bộ lọc trả về Prediction (hợp đồng chung)

Vector thưa là dict {chỉ số đặc trưng: giá trị}, chỉ lưu các giá trị khác 0.
"""
