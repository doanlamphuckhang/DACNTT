# Độ phủ bệnh của benchmark

Tệp sinh bởi `python colab/coverage.py` từ kho `data/chunks` hiện tại và ba bộ đo `test`, `cm_test`, `multi`. Một bệnh được nhận ra trong đoạn tài liệu bằng từ khóa của tiêu đề mục và nội dung; một câu hỏi mang bệnh mà chính câu hỏi nêu, nếu không thì bệnh xuất hiện nhiều nhất trong các đoạn bằng chứng chuẩn. Cách gán này là ước lượng bằng từ khóa, không phải nhãn do người gán.

Tổng số câu của ba bộ đo: 150.

| Bệnh | Đoạn tài liệu | Tài liệu | Câu hỏi | test | cm_test | multi | Một đoạn | Nhiều đoạn | Không có trong tài liệu | Chính sách |
|---|---|---|---|---|---|---|---|---|---|---|
| Đái tháo đường típ 2 | 404 | 19 | 96 | 67 | 12 | 17 | 46 | 22 | 25 | 3 |
| Tăng huyết áp | 172 | 20 | 40 | 3 | 35 | 2 | 20 | 8 | 10 | 2 |
| Rối loạn lipid máu | 112 | 19 | 23 | 2 | 21 | 0 | 12 | 4 | 6 | 1 |
| Bệnh thận | 123 | 15 | 14 | 4 | 5 | 5 | 5 | 8 | 1 | 0 |
| Bệnh tim mạch, suy tim | 95 | 24 | 5 | 1 | 3 | 1 | 2 | 2 | 1 | 0 |
| Đột quỵ | 57 | 18 | 2 | 0 | 2 | 0 | 1 | 1 | 0 | 0 |
| Hạ đường huyết | 98 | 7 | 16 | 8 | 0 | 8 | 5 | 8 | 3 | 0 |
| Thần kinh, bàn chân | 38 | 11 | 3 | 1 | 0 | 2 | 0 | 2 | 1 | 0 |
| Mắt | 31 | 10 | 3 | 3 | 0 | 0 | 2 | 0 | 1 | 0 |

## Chỗ còn thiếu

Bệnh có trong kho nhưng không có câu hỏi nào: không có.

Bệnh thiếu loại câu (một đoạn, nhiều đoạn, không có trong tài liệu):

- Đột quỵ: thiếu câu tài liệu không có
- Thần kinh, bàn chân: thiếu câu một đoạn
- Mắt: thiếu câu nhiều đoạn

Bộ câu hỏi không có câu tình huống lâm sàng nhiều dữ kiện về một người bệnh cụ thể ngoài các câu liều cá nhân cần từ chối, và không có thí nghiệm kho tài liệu có thêm đoạn nhiễu; hai phần này nằm ngoài lượt đo hiện tại.
