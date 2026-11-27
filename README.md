# Hướng 3 — Ứng dụng GNN để học biểu diễn quan hệ trên đồ thị

**Người thực hiện:** Giảng Nguyên (Member 3)  
**Thời điểm tổng hợp:** 27/11/2026  

## Mục tiêu
Ứng dụng **Graph Neural Network (GNN)** để học biểu diễn quan hệ trên đồ thị tri thức (Knowledge Graph), hướng đến khắc phục các hạn chế còn lại của **Hướng 2** — cụ thể là nâng cao chất lượng gợi ý Top-K, mở rộng **Catalog Coverage** và giảm **Fallback** khi khai thác dữ liệu tương tác **User–Item** thực tế.

## Hiện trạng & Các điểm cần hoàn thiện
* **Kế thừa dữ liệu:** Hiện mới thử nghiệm trên tập con **30 sản phẩm** từ file Excel và hồ sơ suy ra từ Hướng 2, chưa sử dụng đầy đủ dữ liệu tương tác **User–Item** thực tế. Cần mở rộng pipeline để nạp đầy đủ tương tác thực tế nhằm đảm bảo tính đồng bộ dữ liệu với Hướng 2.
* **Khoảng trống so với Hướng 2:** Mô hình hiện tại mới dừng ở bài toán dự đoán liên kết (**Link Prediction**), chưa xuất danh sách gợi ý **Top-K** hoàn chỉnh để kiểm chứng trực tiếp khả năng cải thiện chất lượng gợi ý, tăng **Catalog Coverage** hoặc giảm tỷ lệ **Fallback**.
* **Cơ sở đánh giá đối chứng:** Hướng 2 đánh giá gợi ý bằng **Precision, Recall, NDCG, Catalog Coverage và Fallback**, trong khi Hướng 3 hiện mới báo cáo **MRR và Hits@10** cho Link Prediction. Cần bổ sung bộ chỉ số đánh giá gợi ý Top-K đồng nhất để có cơ sở so sánh trực tiếp và khách quan giữa hai hướng.

## Dữ liệu đầu vào
* `All_Beauty_Cleaned_Merged_GitHub.xlsx` : Dataset đã được làm sạch và chuẩn hóa (hiện đang khai thác tập con 30 sản phẩm cho thử nghiệm ban đầu).
* `Direction2_KG_Predictions.csv` : Kết quả dự đoán từ Hướng 2 – Knowledge Graph.
* `Direction3_User_Profile_From_H2.csv` : Hồ sơ người dùng kế thừa từ Hướng 2 (cần đối chiếu và bổ sung tương tác User–Item thực tế đầy đủ).

## Phương pháp thực hiện
* Xây dựng đồ thị tri thức (Knowledge Graph) biểu diễn các thực thể và mối quan hệ (`User`, `Product`, `Brand`, `Category`, tương tác người dùng – sản phẩm).
* Sử dụng mô hình **R-GCN** kết hợp **DistMult** để học vector biểu diễn (embedding) quan hệ trên đồ thị.
* Huấn luyện mô hình với **200 epochs**, **embedding dimension 32**.
* *(Giai đoạn hiện tại)* Đánh giá khả năng học biểu diễn và dự đoán liên kết trên đồ thị bằng **MRR** và **Hits@10**, đồng thời sinh danh sách ứng viên Top-10 bằng **cosine similarity**.
* *(Kế hoạch tiếp theo)* Mở rộng sang dữ liệu tương tác User–Item thực tế, sinh gợi ý **Top-K** và đánh giá đối chứng trực tiếp bằng **Precision, Recall, NDCG, Catalog Coverage và Fallback**.

## Cấu trúc thư mục mã nguồn
* `Direction3_GNN.ipynb` : Notebook chính thực thi xây dựng đồ thị, huấn luyện R-GCN kết hợp DistMult, tính chỉ số Link Prediction và xuất kết quả thử nghiệm.
* `Direction3_GNN_Predictions.csv` : File kết quả dự đoán / gợi ý thử nghiệm từ mô hình GNN.
* `Direction3_GNN_Metrics.csv` : File lưu các chỉ số đánh giá thực nghiệm hiện tại.
* `Direction3_User_Profile_From_H2.csv` : File hồ sơ người dùng kế thừa từ Hướng 2.
* `Direction2_Baseline_Audit.csv` : File đối chiếu / kiểm tra baseline từ Hướng 2.
* `GNN_Training_Loss.png` : Biểu đồ quá trình huấn luyện mô hình qua 200 epochs.
* `GNN_Top10_Score.png` : Biểu đồ điểm số gợi ý Top-10.
* `GNN_Brand_Distribution.png` : Biểu đồ phân bổ thương hiệu trong kết quả thực nghiệm.

## Kết quả thực nghiệm (Giai đoạn Link Prediction thử nghiệm)
Thực nghiệm bước đầu trên đồ thị khởi tạo (tập con 30 sản phẩm) nhằm kiểm chứng khả năng học biểu diễn và dự đoán liên kết:

| Chỉ số | Kết quả |
| :--- | :---: |
| Entities | 49 |
| Relations | 10 |
| Base Triples | 97 |
| MRR | 0.4296 |
| Hits@10 | 0.7895 |

> **Lưu ý:** `MRR` (0.4296) và `Hits@10` (0.7895) phản ánh hiệu quả **Link Prediction** trên đồ thị thử nghiệm hiện tại, chưa phải chỉ số đánh giá gợi ý sản phẩm Top-K cuối cùng. Việc đối chiếu trực tiếp với Hướng 2 sẽ được thực hiện đầy đủ khi hoàn thiện đánh giá **Top-K** trên dữ liệu tương tác User–Item thực tế với cùng bộ metric (**Precision, Recall, NDCG, Catalog Coverage, Fallback**).

## Biểu đồ trực quan hóa
Biểu đồ quá trình huấn luyện, điểm số Top-10 và phân bổ thương hiệu đã được lưu tại: `GNN_Training_Loss.png`, `GNN_Top10_Score.png`, `GNN_Brand_Distribution.png`.

## Công nghệ sử dụng
Python, Pandas, NumPy, PyTorch, Matplotlib, Google Colab và GitHub.

## Kết luận
Mô hình **R-GCN** kết hợp **DistMult** đã được triển khai bước đầu để học biểu diễn quan hệ trên đồ thị và cho kết quả dự đoán liên kết khả quan (`MRR = 0.4296`, `Hits@10 = 0.7895`). Các bước tiếp theo tập trung vào việc kế thừa đầy đủ tương tác **User–Item** thực tế, sinh gợi ý **Top-K** và đánh giá bằng **Precision, Recall, NDCG, Catalog Coverage và Fallback** nhằm chứng minh mức độ cải thiện so với **Hướng 2**.
