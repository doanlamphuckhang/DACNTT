# Độ phủ bệnh của benchmark

Tệp sinh bởi `python colab/disease_coverage.py` từ kho `data/chunks` hiện tại và bốn bộ đo `test`, `cm_test`, `multi`, `multi2`. Một bệnh được nhận ra trong đoạn tài liệu bằng từ khóa của tiêu đề mục và nội dung; một câu hỏi mang bệnh mà chính câu hỏi nêu, nếu không thì bệnh xuất hiện nhiều nhất trong các đoạn bằng chứng chuẩn. Cách gán này là ước lượng bằng từ khóa, không phải nhãn do người gán.

Tổng số câu của bốn bộ đo: 219.

| Bệnh | Đoạn tài liệu | Tài liệu | Câu hỏi | test | cm_test | multi | multi2 | Một đoạn | Nhiều đoạn | Không có trong tài liệu | Chính sách |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Đái tháo đường típ 2 | 535 | 59 | 127 | 67 | 12 | 17 | 31 | 46 | 53 | 25 | 3 |
| Tăng huyết áp | 263 | 60 | 68 | 3 | 42 | 2 | 21 | 22 | 32 | 12 | 2 |
| Rối loạn lipid máu | 174 | 47 | 38 | 2 | 25 | 0 | 11 | 13 | 17 | 7 | 1 |
| Bệnh thận | 221 | 38 | 21 | 4 | 5 | 5 | 7 | 5 | 15 | 1 | 0 |
| Bệnh tim mạch, suy tim | 238 | 73 | 11 | 1 | 5 | 1 | 4 | 3 | 6 | 2 | 0 |
| Đột quỵ | 109 | 42 | 7 | 0 | 5 | 0 | 2 | 2 | 4 | 1 | 0 |
| Hạ đường huyết | 101 | 9 | 20 | 8 | 0 | 8 | 4 | 5 | 12 | 3 | 0 |
| Thần kinh, bàn chân | 49 | 19 | 5 | 1 | 0 | 2 | 2 | 0 | 4 | 1 | 0 |
| Mắt | 42 | 18 | 5 | 3 | 1 | 0 | 1 | 2 | 2 | 1 | 0 |

## Chỗ còn thiếu

Bệnh có trong kho nhưng không có câu hỏi nào: không có.

Bệnh thiếu loại câu (một đoạn, nhiều đoạn, không có trong tài liệu):

- Thần kinh, bàn chân: thiếu câu một đoạn

Bộ câu hỏi không có câu tình huống lâm sàng nhiều dữ kiện về một người bệnh cụ thể ngoài các câu liều cá nhân cần từ chối, và không có thí nghiệm kho tài liệu có thêm đoạn nhiễu; hai phần này nằm ngoài lượt đo hiện tại.
