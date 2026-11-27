HỆ THỐNG GỢI Ý SẢN PHẨM ỨNG DỤNG GRAPH NEURAL NETWORK (GNN)

1. Giới thiệu

Dự án nghiên cứu và ứng dụng mạng nơ-ron đồ thị (Graph Neural Network – GNN) trong hệ thống gợi ý sản phẩm dựa trên dữ liệu tương tác giữa người dùng và sản phẩm (User–Item).

2. Mục tiêu

* Xây dựng đồ thị tương tác User–Item.
* Học biểu diễn người dùng và sản phẩm bằng GNN.
* Tạo danh sách gợi ý sản phẩm Top-K.
* Cải thiện chất lượng gợi ý và độ bao phủ danh mục sản phẩm.
* Giảm tỷ lệ sử dụng gợi ý dự phòng (Fallback).
* So sánh hiệu quả với mô hình Hướng 2.

3. Phương pháp thực hiện

1. Tiền xử lý dữ liệu tương tác User–Item.
2. Xây dựng đồ thị người dùng – sản phẩm.
3. Áp dụng mô hình LightGCN để học biểu diễn trên đồ thị.
4. Dự đoán mức độ phù hợp giữa người dùng và sản phẩm.
5. Sinh danh sách gợi ý Top-5 và Top-10.
6. Đánh giá và so sánh kết quả thực nghiệm.

4. Các chỉ số đánh giá

* Precision@K: Độ chính xác của danh sách gợi ý.
* Recall@K: Khả năng tìm lại sản phẩm phù hợp.
* NDCG@K: Chất lượng thứ hạng gợi ý.
* Catalog Coverage: Độ bao phủ danh mục sản phẩm.
* Fallback Rate: Tỷ lệ sử dụng gợi ý dự phòng.

5. Cấu trúc dự án

* data/: Dữ liệu đầu vào.
* notebooks/: Notebook triển khai GNN.
* predictions/: Kết quả dự đoán Top-K.
* evaluation/: Kết quả đánh giá mô hình.
* visualizations/: Biểu đồ và kết quả so sánh.

6. Công nghệ sử dụng

* Python
* Pandas, NumPy
* PyTorch
* PyTorch Geometric
* Matplotlib

7. Kết quả hướng đến

Đánh giá khả năng ứng dụng GNN trong hệ thống gợi ý sản phẩm, tập trung vào cải thiện chất lượng gợi ý Top-K, tăng độ bao phủ danh mục và giảm tỷ lệ Fallback so với Hướng 2.

8. Định hướng nghiên cứu

Hướng 3 kế thừa dữ liệu và kết quả từ Hướng 2, đồng thời ứng dụng GNN để học biểu diễn quan hệ trên đồ thị, hướng đến khắc phục những hạn chế còn tồn tại của hệ thống gợi ý trước đó.
