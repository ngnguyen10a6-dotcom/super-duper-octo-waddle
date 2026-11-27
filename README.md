# Hướng 3 — Ứng dụng GNN để học biểu diễn quan hệ trên đồ thị

**Người thực hiện:** Giảng Nguyên (Member 3)  
**Thời điểm tổng hợp:** 27/11/2026  

## Mục tiêu
Ứng dụng **Graph Neural Network (GNN)** để học biểu diễn quan hệ trên đồ thị tri thức (Knowledge Graph), hướng đến khắc phục các hạn chế còn lại của **Hướng 2** — cụ thể là nâng cao chất lượng gợi ý Top-K, mở rộng **Catalog Coverage** và giảm **Fallback** khi khai thác dữ liệu tương tác **User–Item** thực tế.

## Hiện trạng & Các điểm cần hoàn thiện
* **Kế thừa dữ liệu:** Hiện mới thử nghiệm trên tập con **30 sản phẩm** từ file Excel và hồ sơ suy ra từ Hướng 2, chưa sử dụng đầy đủ dữ liệu tương tác **User–Item** thực tế. Cần mở rộng pipeline để nạp đầy đủ tương tác thực tế nhằm đảm bảo tính đồng bộ dữ liệu với Hướng 2.
* **Khoảng trống so với Hướng 2:** Mô hình hiện tại mới dừng ở bài toán dự đoán liên kết (**Link Prediction**), chưa xuất danh sách gợi ý **Top-K** hoàn chỉnh để kiểm chứng trực tiếp khả năng cải thiện chất lượng gợi ý, tăng **Catalog Coverage** hoặc giảm tỷ lệ **Fallback**.
* **Cơ sở đánh giá đối chứng:** Hướng 2 đánh giá gợi ý bằng **Precision, Recall, NDCG,
