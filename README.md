# HƯỚNG 3 – ỨNG DỤNG GRAPH NEURAL NETWORK (GNN) VÀ LIGHTGCN TRONG HỆ THỐNG GỢI Ý SẢN PHẨM

**Đề tài:** Xây dựng hệ thống gợi ý sản phẩm dựa trên dữ liệu tương tác User–Item

**Người thực hiện:** Giảng Nguyễn (Member 3)

**Phương pháp:** Graph Neural Network – LightGCN

**Nền tảng thực nghiệm:** Python, Google Colab

---

# 1. GIỚI THIỆU ĐỀ TÀI

## 1.1. Bối cảnh

Trong các hệ thống thương mại điện tử hiện nay, số lượng sản phẩm ngày càng lớn khiến người dùng gặp khó khăn khi tìm kiếm sản phẩm phù hợp với nhu cầu cá nhân. Việc hiển thị quá nhiều sản phẩm không liên quan có thể làm giảm trải nghiệm người dùng và hiệu quả của hệ thống.

Để giải quyết vấn đề này, hệ thống gợi ý sản phẩm (Recommendation System) được sử dụng nhằm phân tích dữ liệu tương tác giữa người dùng và sản phẩm, từ đó dự đoán những sản phẩm mà người dùng có khả năng quan tâm.

Các phương pháp gợi ý truyền thống thường dựa trên Collaborative Filtering (lọc cộng tác), trong đó mức độ tương đồng giữa người dùng hoặc sản phẩm được khai thác để tạo ra đề xuất.

Tuy nhiên, các phương pháp này có thể gặp khó khăn khi dữ liệu tương tác có cấu trúc phức tạp, thưa hoặc chứa nhiều mối quan hệ gián tiếp.

Vì vậy, hướng tiếp cận sử dụng Graph Neural Network (GNN) được nghiên cứu nhằm khai thác cấu trúc quan hệ giữa người dùng và sản phẩm dưới dạng đồ thị.

## 1.2. Lý do lựa chọn LightGCN

LightGCN là một mô hình Graph Neural Network được thiết kế cho bài toán gợi ý dựa trên tương tác User–Item.

Thay vì sử dụng các phép biến đổi phức tạp như một số kiến trúc GNN khác, LightGCN tập trung vào việc lan truyền embedding thông qua cấu trúc đồ thị.

Mô hình giúp:

- Khai thác mối quan hệ giữa người dùng và sản phẩm.
- Học biểu diễn đặc trưng của người dùng.
- Học biểu diễn đặc trưng của sản phẩm.
- Khai thác thông tin từ các nút lân cận.
- Tính toán mức độ phù hợp giữa người dùng và sản phẩm.
- Tạo danh sách sản phẩm gợi ý theo thứ tự ưu tiên.

## 1.3. Mục tiêu thực hiện

Hướng 3 được triển khai với các mục tiêu chính:

1. Xây dựng mô hình gợi ý sản phẩm dựa trên đồ thị User–Item.
2. Ứng dụng Graph Neural Network để học biểu diễn quan hệ.
3. Sử dụng LightGCN nhằm khai thác thông tin từ cấu trúc đồ thị.
4. Huấn luyện mô hình bằng phương pháp Bayesian Personalized Ranking (BPR).
5. Tính toán điểm dự đoán mức độ phù hợp giữa người dùng và sản phẩm.
6. Xây dựng danh sách đề xuất Top-K.
7. Đánh giá hiệu quả mô hình thông qua các chỉ số Precision@10, Recall@10, NDCG@10, Catalog Coverage và Fallback Rate.
8. Phân tích kết quả thực nghiệm và đề xuất hướng cải thiện.

---

# 2. CƠ SỞ LÝ THUYẾT

## 2.1. Hệ thống gợi ý sản phẩm (Recommendation System)

Recommendation System là hệ thống có nhiệm vụ đề xuất các sản phẩm, dịch vụ hoặc nội dung phù hợp với sở thích và hành vi của từng người dùng.

Trong đề tài này, hệ thống tập trung vào bài toán gợi ý sản phẩm dựa trên dữ liệu tương tác giữa User và Item.

Các thành phần chính gồm:

- User: Người dùng tương tác với hệ thống.
- Item: Sản phẩm được cung cấp trên hệ thống.
- Interaction: Mối quan hệ tương tác giữa người dùng và sản phẩm.
- Recommendation: Danh sách sản phẩm được hệ thống đề xuất.

Thông qua dữ liệu tương tác, mô hình có thể học được những đặc trưng tiềm ẩn của người dùng và sản phẩm.

## 2.2. Collaborative Filtering

Collaborative Filtering là phương pháp gợi ý dựa trên hành vi tương tác của nhiều người dùng.

Nguyên lý cơ bản:

- Người dùng có hành vi tương tác tương tự có thể có sở thích tương đồng.
- Những sản phẩm thường được các nhóm người dùng tương tự lựa chọn có thể được đề xuất cho nhau.
- Hệ thống sử dụng lịch sử tương tác để dự đoán sở thích chưa được quan sát.

Tuy nhiên, Collaborative Filtering truyền thống có thể gặp các vấn đề:

- Dữ liệu tương tác thưa.
- Khó khai thác các quan hệ nhiều bước.
- Vấn đề Cold Start đối với người dùng hoặc sản phẩm mới.
- Khả năng biểu diễn quan hệ phức tạp còn hạn chế.

## 2.3. Graph Neural Network (GNN)

Graph Neural Network là nhóm mô hình học sâu hoạt động trên dữ liệu có cấu trúc đồ thị.

Một đồ thị được biểu diễn bởi:

G = (V, E)

Trong đó:

- V là tập hợp các nút (Nodes).
- E là tập hợp các cạnh (Edges) biểu diễn quan hệ giữa các nút.

Đối với bài toán gợi ý sản phẩm:

- Nút User đại diện cho người dùng.
- Nút Item đại diện cho sản phẩm.
- Cạnh User–Item biểu diễn tương tác giữa người dùng và sản phẩm.

GNN có khả năng khai thác thông tin từ các nút lân cận thông qua cơ chế lan truyền thông tin (Message Passing).

Thông tin từ các nút lân cận được tổng hợp để tạo ra biểu diễn mới cho mỗi nút.

Điều này cho phép mô hình khai thác không chỉ tương tác trực tiếp mà còn các mối quan hệ gián tiếp trong đồ thị.

## 2.4. LightGCN

LightGCN là mô hình Graph Convolutional Network được thiết kế chuyên biệt cho bài toán Collaborative Filtering.

Điểm đặc biệt của LightGCN là loại bỏ một số thành phần biến đổi phi tuyến và các phép biến đổi đặc trưng phức tạp, tập trung vào việc lan truyền embedding trên đồ thị tương tác.

### Nguyên lý hoạt động

**Bước 1: Khởi tạo Embedding**

Mỗi người dùng và sản phẩm được biểu diễn bằng một vector embedding có thể học được.

Ký hiệu:

- eᵤ: Vector biểu diễn người dùng u.
- eᵢ: Vector biểu diễn sản phẩm i.

**Bước 2: Xây dựng đồ thị User–Item**

Các tương tác được sử dụng để xây dựng đồ thị hai phía.

Một người dùng có thể kết nối với nhiều sản phẩm và một sản phẩm cũng có thể kết nối với nhiều người dùng.

**Bước 3: Lan truyền thông tin**

LightGCN thực hiện lan truyền embedding giữa các nút lân cận.

Công thức lan truyền:

\[
E^{(k+1)}=D^{-\frac12}AD^{-\frac12}E^{(k)}
\]

Trong đó:

- A: Ma trận kề của đồ thị.
- D: Ma trận bậc của các nút.
- E: Ma trận embedding.
- k: Số lớp lan truyền.

**Bước 4: Tổng hợp Embedding**

Embedding cuối cùng được tổng hợp từ các tầng lan truyền:

\[
E^*=\sum_{k=0}^{K}\alpha_k E^{(k)}
\]

Trong đó:

- K: Số lớp lan truyền.
- αk: Trọng số kết hợp embedding tại tầng k.
- E*: Biểu diễn cuối cùng của người dùng và sản phẩm.

**Bước 5: Tính điểm dự đoán**

Mức độ phù hợp giữa người dùng u và sản phẩm i được tính bằng tích vô hướng:

\[
\hat y_{ui}=e_u^T e_i
\]

Điểm dự đoán càng cao thì sản phẩm càng có khả năng được xếp ở thứ hạng cao trong danh sách đề xuất.

---

# 3. PHƯƠNG PHÁP HUẤN LUYỆN MÔ HÌNH

## 3.1. Bayesian Personalized Ranking (BPR)

BPR là phương pháp tối ưu thường được sử dụng trong các hệ thống gợi ý dựa trên dữ liệu tương tác.

Mục tiêu của BPR là giúp mô hình xếp hạng sản phẩm mà người dùng đã tương tác cao hơn những sản phẩm chưa tương tác.

Giả sử:

- u: Người dùng.
- i: Sản phẩm tích cực (Positive Item).
- j: Sản phẩm tiêu cực (Negative Item).

Mô hình cần học để:

\[
\hat y_{ui}>\hat y_{uj}
\]

Hàm mất mát BPR được biểu diễn:

\[
L_{BPR}=-\sum_{(u,i,j)}
\ln \sigma(\hat y_{ui}-\hat y_{uj})
+\lambda ||\Theta||^2
\]

Trong đó:

- σ: Hàm Sigmoid.
- ŷui: Điểm dự đoán của sản phẩm tích cực.
- ŷuj: Điểm dự đoán của sản phẩm tiêu cực.
- λ: Hệ số điều chuẩn.
- Θ: Các tham số của mô hình.

Mục tiêu huấn luyện là giảm giá trị BPR Loss, đồng thời giúp mô hình phân biệt tốt hơn giữa sản phẩm phù hợp và sản phẩm không phù hợp.

## 3.2. Quy trình huấn luyện

Quy trình huấn luyện mô hình LightGCN gồm:

1. Chuẩn bị dữ liệu tương tác User–Item.
2. Xây dựng đồ thị tương tác.
3. Khởi tạo embedding cho người dùng và sản phẩm.
4. Thực hiện lan truyền embedding trên đồ thị.
5. Tính điểm dự đoán cho các cặp User–Item.
6. Lựa chọn các cặp Positive Item và Negative Item.
7. Tính toán BPR Loss.
8. Cập nhật tham số mô hình thông qua quá trình tối ưu.
9. Lặp lại quá trình huấn luyện qua nhiều Epoch.
10. Lưu lại kết quả huấn luyện và sử dụng mô hình để tạo danh sách gợi ý.

## 3.3. Theo dõi quá trình huấn luyện

Trong thực nghiệm, mô hình được huấn luyện qua 100 Epoch.

Giá trị BPR Loss được ghi nhận tại từng Epoch và lưu trong file `Training_Loss.csv`.

Kết quả được sử dụng để phân tích sự thay đổi của hàm mất mát trong suốt quá trình huấn luyện.

---

# 4. QUY TRÌNH THỰC NGHIỆM

## 4.1. Chuẩn bị dữ liệu

Dữ liệu đầu vào của bài toán gợi ý cần thể hiện mối quan hệ tương tác giữa người dùng và sản phẩm.

Các thông tin cơ bản gồm:

| Trường dữ liệu | Ý nghĩa |
|---|---|
| User ID | Mã định danh người dùng |
| Product ID | Mã định danh sản phẩm |
| Interaction | Thông tin tương tác |
| Rating | Điểm đánh giá nếu có |

Dữ liệu tương tác là cơ sở để xây dựng đồ thị User–Item.

*Lưu ý: Gói kết quả hiện tại không chứa dữ liệu đầu vào gốc, vì vậy phần này mô tả yêu cầu và vai trò của dữ liệu, không khẳng định số lượng User hoặc Item của tập dữ liệu.*

## 4.2. Xây dựng đồ thị

Sau khi chuẩn bị dữ liệu, các tương tác được chuyển thành cấu trúc đồ thị.

Đồ thị gồm hai nhóm nút:

- Nhóm người dùng (User Nodes).
- Nhóm sản phẩm (Item Nodes).

Các cạnh kết nối người dùng với sản phẩm mà họ đã tương tác.

Cấu trúc đồ thị giúp mô hình học các mối quan hệ giữa người dùng và sản phẩm thay vì chỉ xem xét từng tương tác riêng biệt.

## 4.3. Huấn luyện LightGCN

Mô hình sử dụng cơ chế lan truyền embedding để học biểu diễn các nút.

Trong quá trình huấn luyện, BPR Loss được tính toán và theo dõi qua từng Epoch.

Kết quả huấn luyện được xuất ra hai dạng:

- CSV: Lưu giá trị Loss theo từng Epoch.
- PNG: Biểu diễn trực quan quá trình thay đổi Loss.

## 4.4. Sinh danh sách gợi ý Top-10

Sau khi học được embedding, mô hình tính điểm phù hợp giữa người dùng và các sản phẩm.

Các sản phẩm được sắp xếp theo điểm dự đoán giảm dần.

Hệ thống sử dụng danh sách đã xếp hạng để tạo đề xuất Top-K.

Trong thực nghiệm hiện tại, kết quả được lưu trong:

`Direction3_GNN_Top10.csv`

Các trường dữ liệu:

| Trường | Ý nghĩa |
|---|---|
| user_id | Mã người dùng |
| rank | Thứ hạng sản phẩm |
| product_id | Mã sản phẩm được đề xuất |
| model | Mô hình tạo ra đề xuất |

---

# 5. KẾT QUẢ THỰC NGHIỆM

## 5.1. Kết quả huấn luyện

Dữ liệu từ `Training_Loss.csv` ghi nhận quá trình huấn luyện gồm 100 Epoch.

| Epoch | BPR Loss |
|---:|---:|
| 1 | 0.662082 |
| 10 | 0.523935 |
| 20 | 0.332900 |
| 30 | 0.192092 |
| 40 | 0.109404 |
| 50 | 0.060553 |
| 60 | 0.032486 |
| 70 | 0.019745 |
| 80 | 0.014195 |
| 90 | 0.010641 |
| 100 | 0.008161 |

Nhận xét:

- BPR Loss giảm rõ rệt trong quá trình huấn luyện.
- Giá trị Loss giảm từ 0.662082 tại Epoch 1 xuống 0.008161 tại Epoch 100.
- Quá trình giảm Loss diễn ra tương đối liên tục.
- Có một số Epoch xuất hiện dao động nhẹ, nhưng xu hướng tổng thể vẫn giảm.
- Kết quả cho thấy mô hình đang tối ưu mục tiêu xếp hạng trên dữ liệu huấn luyện.

## 5.2. Biểu đồ Training Loss

Biểu đồ được lưu trong file:

`Training_Loss.png`

![Training Loss](Training_Loss.png)

Biểu đồ giúp quan sát trực quan sự thay đổi BPR Loss theo số Epoch.

Ở giai đoạn đầu, Loss giảm tương đối nhanh. Sau đó, giá trị Loss tiếp tục giảm và tiến dần đến mức thấp hơn ở các Epoch cuối.

Điều này cho thấy mô hình đã học được các quan hệ xếp hạng trên dữ liệu huấn luyện.

Tuy nhiên, để đánh giá khả năng tổng quát hóa, cần kiểm tra thêm Loss trên tập Validation hoặc tập Test.

## 5.3. Kết quả đánh giá mô hình

Kết quả được trích xuất từ file `Model_Comparison_TopK.csv`.

| Chỉ số | Kết quả |
|---|---:|
| Precision@10 | 0.100000 |
| Recall@10 | 1.000000 |
| NDCG@10 | 0.644532 |
| Catalog Coverage | 0.440000 |
| Fallback Rate | 0.000000 |

### 5.3.1. Precision@10

Precision@10 đo tỷ lệ sản phẩm phù hợp trong danh sách 10 sản phẩm được đề xuất.

Công thức:

\[
Precision@K=\frac{|Relevant \cap Recommended|}{K}
\]

Kết quả:

\[
Precision@10=0.10
\]

Điều này tương ứng với mức Precision trung bình 10% theo cách tính được sử dụng trong thực nghiệm.

Chỉ số này phản ánh mức độ chính xác của danh sách đề xuất ở vị trí Top-10.

### 5.3.2. Recall@10

Recall@10 đo tỷ lệ sản phẩm liên quan được tìm thấy trong danh sách đề xuất.

Công thức:

\[
Recall@K=\frac{|Relevant \cap Recommended|}{|Relevant|}
\]

Kết quả:

\[
Recall@10=1.00
\]

Kết quả cho thấy Recall đạt 100% theo tập đánh giá và cách tính hiện tại.

Điều này cho thấy mô hình đã tìm được toàn bộ sản phẩm liên quan thuộc phạm vi đánh giá tương ứng.

Cần lưu ý rằng Recall cao không đồng nghĩa với việc tất cả sản phẩm được đề xuất đều phù hợp.

### 5.3.3. NDCG@10

NDCG@10 đánh giá chất lượng thứ tự xếp hạng của các sản phẩm liên quan.

Khác với Precision và Recall, NDCG có xét đến vị trí xuất hiện của sản phẩm trong danh sách đề xuất.

Công thức:

\[
DCG@K=\sum_{i=1}^{K}
\frac{2^{rel_i}-1}{\log_2(i+1)}
\]

\[
NDCG@K=\frac{DCG@K}{IDCG@K}
\]

Kết quả:

\[
NDCG@10=0.644532
\]

Chỉ số này cho thấy chất lượng xếp hạng của mô hình đạt 0.644532 theo quy trình đánh giá được sử dụng.

Giá trị NDCG càng cao thì các sản phẩm liên quan càng có xu hướng xuất hiện ở vị trí ưu tiên trong danh sách đề xuất.

### 5.3.4. Catalog Coverage

Catalog Coverage đo tỷ lệ sản phẩm khác nhau được hệ thống đề xuất so với tổng danh mục sản phẩm được xét.

Công thức:

\[
Coverage=\frac{|Recommended\ Items|}{|Catalog\ Items|}
\]

Kết quả:

\[
Catalog\ Coverage=0.44
\]

Tương đương 44%.

Điều này cho thấy hệ thống đã khai thác được 44% danh mục sản phẩm theo phạm vi tính toán trong thực nghiệm.

Catalog Coverage giúp đánh giá mức độ đa dạng của danh sách đề xuất trên toàn hệ thống.

### 5.3.5. Fallback Rate

Fallback Rate đo tỷ lệ trường hợp hệ thống phải sử dụng phương án dự phòng thay vì đưa ra đề xuất từ mô hình chính.

Kết quả:

\[
Fallback\ Rate=0.00
\]

Điều này cho thấy không ghi nhận trường hợp fallback trong kết quả đánh giá hiện tại.

---

# 6. PHÂN TÍCH DANH SÁCH GỢI Ý TOP-10

Kết quả được lưu trong `Direction3_GNN_Top10.csv`.

File có 11 bản ghi, thuộc 2 User ID.

## 6.1. Kết quả User_1001

| Rank | Product ID | Model |
|---:|---|---|
| 1 | B00005ND18 | LightGCN |

Trong file kết quả hiện tại, User_1001 có một sản phẩm được ghi nhận ở vị trí đầu tiên.

## 6.2. Kết quả User_1002

| Rank | Product ID | Model |
|---:|---|---|
| 1 | B00005ND06 | LightGCN |
| 2 | B00005ND07 | LightGCN |
| 3 | B00005ND1C | LightGCN |
| 4 | B00005ND0A | LightGCN |
| 5 | B00005ND01 | LightGCN |
| 6 | B00005ND05 | LightGCN |
| 7 | B00005ND12 | LightGCN |
| 8 | B00005ND0E | LightGCN |
| 9 | B00005ND04 | LightGCN |
| 10 | B00005ND14 | LightGCN |

## 6.3. Nhận xét

Danh sách đề xuất cho thấy mô hình LightGCN có khả năng tạo ra các sản phẩm được xếp hạng theo từng người dùng.

Mỗi bản ghi chứa mã người dùng, thứ hạng, mã sản phẩm và tên mô hình.

Đối với User_1002, kết quả có đầy đủ 10 vị trí đề xuất.

Đối với User_1001, file hiện tại chỉ ghi nhận một sản phẩm. Do đó, cần kiểm tra thêm quy trình xuất kết quả nếu mục tiêu là tạo đầy đủ Top-10 cho tất cả người dùng.

Ngoài ra, để đánh giá chất lượng của từng sản phẩm đề xuất, cần đối chiếu danh sách với dữ liệu tương tác thực tế và nhãn đánh giá.

---

# 7. ĐÁNH GIÁ TỔNG QUAN MÔ HÌNH

## 7.1. Ưu điểm

**Thứ nhất, khai thác cấu trúc quan hệ.**

LightGCN sử dụng đồ thị User–Item để học các mối quan hệ giữa người dùng và sản phẩm.

**Thứ hai, học biểu diễn người dùng và sản phẩm.**

Mô hình sử dụng embedding để biểu diễn các đặc trưng tiềm ẩn, từ đó tính toán điểm phù hợp.

**Thứ ba, hỗ trợ gợi ý theo thứ hạng.**

Mô hình có thể tính điểm dự đoán và sắp xếp sản phẩm để tạo danh sách Top-K.

**Thứ tư, có thể theo dõi quá trình huấn luyện.**

BPR Loss được lưu theo từng Epoch, giúp phân tích diễn biến tối ưu mô hình.

**Thứ năm, có bộ chỉ số đánh giá.**

Precision@10, Recall@10, NDCG@10, Catalog Coverage và Fallback Rate cung cấp nhiều góc nhìn về chất lượng hệ thống.

## 7.2. Hạn chế

Bên cạnh những kết quả đạt được, mô hình vẫn có một số hạn chế cần tiếp tục nghiên cứu:

1. Dữ liệu tương tác thưa có thể ảnh hưởng đến khả năng học biểu diễn.
2. Hiệu quả mô hình phụ thuộc vào chất lượng và số lượng tương tác đầu vào.
3. Người dùng mới và sản phẩm mới có thể gặp vấn đề Cold Start.
4. Catalog Coverage hiện tại mới đạt 44%.
5. Danh sách Top-10 xuất ra chưa đầy đủ cho tất cả người dùng trong file hiện tại.
6. Chưa có dữ liệu Validation Loss trong gói kết quả để đối chiếu khả năng tổng quát hóa.
7. Chưa có kết quả nhiều mô hình trong file so sánh để đưa ra kết luận mô hình nào tốt hơn.
8. Cần kiểm tra thêm độ ổn định khi thay đổi tham số và dữ liệu huấn luyện.

## 7.3. Hướng cải thiện

Để nâng cao chất lượng mô hình, có thể thực hiện:

- Mở rộng dữ liệu tương tác User–Item.
- Kiểm tra và loại bỏ các bản ghi không hợp lệ.
- Điều chỉnh số lớp lan truyền của LightGCN.
- Thử nghiệm các kích thước embedding khác nhau.
- Điều chỉnh hệ số điều chuẩn.
- Kiểm tra phương pháp Negative Sampling.
- Thực hiện đánh giá trên tập Validation và Test.
- Tối ưu quy trình sinh danh sách Top-10.
- Cải thiện Catalog Coverage.
- So sánh LightGCN với các phương pháp gợi ý khác trên cùng một tập dữ liệu và cùng giao thức đánh giá.

---

# 8. SO SÁNH VỚI CÁC PHƯƠNG PHÁP GỢI Ý TRUYỀN THỐNG

LightGCN có cách tiếp cận khác với những phương pháp Collaborative Filtering truyền thống.

| Tiêu chí | Collaborative Filtering truyền thống | LightGCN |
|---|---|---|
| Dữ liệu đầu vào | Tương tác User–Item | Đồ thị User–Item |
| Cách biểu diễn | Ma trận tương tác hoặc embedding | Embedding trên đồ thị |
| Khai thác quan hệ | Quan hệ tương đồng | Lan truyền thông tin qua các nút |
| Quan hệ nhiều bước | Hạn chế tùy phương pháp | Có thể khai thác qua nhiều tầng |
| Mục tiêu | Dự đoán sở thích | Học biểu diễn và xếp hạng |
| Khả năng mở rộng | Phụ thuộc phương pháp | Phụ thuộc kích thước đồ thị và tài nguyên |

Điểm khác biệt quan trọng là LightGCN sử dụng cấu trúc đồ thị để truyền thông tin giữa người dùng và sản phẩm.

Qua đó, mô hình có thể khai thác các mối quan hệ gián tiếp mà không chỉ dựa trên từng cặp tương tác độc lập.

---

# 9. CẤU TRÚC REPOSITORY

Repository lưu trữ kết quả thực nghiệm của Hướng 3 gồm các thành phần:

| File | Mô tả |
|---|---|
| `Direction3_GNN.ipynb` | Notebook triển khai và thực nghiệm mô hình |
| `Direction3_GNN_Metrics.csv` | File chỉ số đánh giá GNN (nếu có trong repository) |
| `Direction3_GNN_Predictions.csv` | File kết quả dự đoán GNN (nếu có trong repository) |
| `Direction3_GNN_Top10.csv` | Danh sách gợi ý Top-10 |
| `Model_Comparison_TopK.csv` | Kết quả đánh giá Top-K |
| `Training_Loss.csv` | Dữ liệu BPR Loss theo Epoch |
| `Training_Loss.png` | Biểu đồ quá trình huấn luyện |
| `README_Direction3_LightGCN.md` | Tài liệu mô tả phương pháp và kết quả |

Các file có chữ "nếu có" cần được đối chiếu với phiên bản repository thực tế trước khi hoàn thiện danh mục.

---

# 10. HƯỚNG DẪN THỰC NGHIỆM

## 10.1. Môi trường thực hiện

Môi trường thực nghiệm được sử dụng:

- Python.
- Google Colab.
- Jupyter Notebook.
- Pandas.
- NumPy.
- Matplotlib.
- Các thư viện phục vụ triển khai mô hình học sâu và xử lý đồ thị.

## 10.2. Các bước thực hiện

**Bước 1: Chuẩn bị dữ liệu**

Đưa dữ liệu tương tác User–Item vào môi trường Google Colab.

**Bước 2: Tiền xử lý dữ liệu**

Thực hiện kiểm tra dữ liệu, chuẩn hóa mã người dùng và sản phẩm, đồng thời xây dựng dữ liệu phục vụ huấn luyện.

**Bước 3: Xây dựng đồ thị**

Tạo đồ thị hai phía User–Item từ dữ liệu tương tác.

**Bước 4: Khởi tạo mô hình**

Khởi tạo embedding và các thành phần cần thiết của LightGCN.

**Bước 5: Huấn luyện**

Thực hiện quá trình lan truyền embedding và tối ưu bằng BPR Loss.

**Bước 6: Đánh giá**

Tính toán các chỉ số đánh giá Top-K.

**Bước 7: Sinh đề xuất**

Tạo danh sách sản phẩm gợi ý cho người dùng.

**Bước 8: Xuất kết quả**

Lưu các kết quả thành file CSV và biểu đồ PNG.

**Bước 9: Lưu trữ trên GitHub**

Đưa notebook, dữ liệu kết quả và README vào repository để phục vụ việc quản lý và trình bày kết quả.

*Lưu ý: Các bước trên mô tả quy trình thực nghiệm. Để chạy lại chính xác, cần sử dụng notebook và dữ liệu đầu vào tương ứng.*

---

# 11. KẾT LUẬN

Trong Hướng 3, mô hình LightGCN được sử dụng để giải quyết bài toán gợi ý sản phẩm dựa trên đồ thị tương tác User–Item.

Thông qua cơ chế lan truyền embedding, mô hình có khả năng học biểu diễn của người dùng và sản phẩm dựa trên cấu trúc quan hệ trong đồ thị.

Quá trình thực nghiệm ghi nhận BPR Loss giảm từ 0.662082 tại Epoch 1 xuống 0.008161 tại Epoch 100.

Các chỉ số đánh giá được ghi nhận gồm:

- Precision@10: 0.100000.
- Recall@10: 1.000000.
- NDCG@10: 0.644532.
- Catalog Coverage: 0.440000.
- Fallback Rate: 0.000000.

Những kết quả này cho thấy mô hình đã thực hiện được quá trình học biểu diễn, tính toán điểm dự đoán và tạo danh sách sản phẩm đề xuất.

Tuy nhiên, để đánh giá đầy đủ hiệu quả thực tế, cần tiếp tục kiểm tra dữ liệu đầu vào, hoàn thiện danh sách Top-10, đánh giá khả năng tổng quát hóa và thực hiện so sánh với các phương pháp khác trên cùng điều kiện thực nghiệm.

Nhìn chung, Hướng 3 là bước phát triển từ phương pháp gợi ý truyền thống sang hướng tiếp cận dựa trên Graph Neural Network, mở ra khả năng khai thác sâu hơn các mối quan hệ giữa người dùng và sản phẩm trong hệ thống Recommendation System.

---

# 12. TÀI LIỆU THAM KHẢO

1. He, X., Deng, K., Wang, X., Li, Y., Zhang, Y., & Wang, M. (2020). *LightGCN: Simplifying and Powering Graph Convolution Network for Recommendation*. Proceedings of the 43rd International ACM SIGIR Conference on Research and Development in Information Retrieval.

   https://arxiv.org/abs/2002.02126

2. Rendle, S., Freudenthaler, C., Gantner, Z., & Schmidt-Thieme, L. (2009). *BPR: Bayesian Personalized Ranking from Implicit Feedback*. Proceedings of the 25th Conference on Uncertainty in Artificial Intelligence.

3. Wu, L., et al. (2022). *A Survey on Graph Neural Networks in Recommender Systems*. ACM Computing Surveys.

---

**THÔNG TIN THỰC NGHIỆM**

- Hướng thực hiện: Hướng 3.
- Thành viên: Giảng Nguyễn (Member 3).
- Mô hình: LightGCN.
- Phương pháp tối ưu: Bayesian Personalized Ranking (BPR).
- Số Epoch ghi nhận: 100.
- Kết quả: Lưu trong các file CSV và PNG của repository.
- Nền tảng lưu trữ mã nguồn: GitHub.

**Kết thúc tài liệu README – Hướng 3: Ứng dụng LightGCN trong hệ thống gợi ý sản phẩm.**
