# DACNTT · Agentic RAG hỏi đáp y tế tiếng Việt

GITHUB: [text](https://github.com/doanlamphuckhang/DACNTT)

Hệ thống hỗ trợ hỏi đáp về đái tháo đường típ 2, tăng huyết áp và rối loạn lipid máu ở người trưởng thành trên kho tài liệu Việt–Anh do nhóm xây dựng. Hệ thống kết hợp truy xuất từ khóa BM25 và truy xuất ngữ nghĩa E5, sinh câu trả lời, rồi kiểm chứng từng mệnh đề theo bằng chứng. Agent có thể tìm thêm nguồn hoặc sửa bản nháp khi bằng chứng chưa đủ. Benchmark đo chất lượng truy xuất, câu trả lời và hành vi an toàn.

## Cấu trúc mã nguồn

| Đường dẫn | Nội dung |
| --- | --- |
| `src/dacntt/` | Thư viện lõi với `corpus/` để xử lý dữ liệu, `retrieval/` để truy xuất và `rag/` để điều phối luồng hỏi đáp và các baseline. `guardrails/` xử lý phạm vi câu hỏi, `verification/` kiểm chứng mệnh đề và `evaluation/` tính chỉ số đánh giá. |
| `configs/` | Cấu hình nhập liệu, tham số thí nghiệm, prompt, từ điển chuyên ngành và nhãn nguồn. |
| `data/` | Corpus đã chốt theo `data/corpus.json`, tài liệu gốc và biên nhận trong `raw/`, dữ liệu xử lý trong `normalized/`, `chunks/` và `derived/`, chỉ mục E5 trong `index/`, danh sách nguồn trong `sources/` và các bộ câu hỏi, bằng chứng chuẩn trong `evaluation/`. |
| `tests/` | Test đơn vị, hồi quy và tích hợp trên máy cục bộ. |
| `docs/` | Báo cáo kiến trúc và benchmark ở định dạng DOCX và PDF. |
| `colab/` | Công cụ đóng gói, chạy demo và đo benchmark trên Google Colab. |

### Các nhóm trong `colab/`

| Thư mục | Tệp và vai trò |
| --- | --- |
| `build/` | `build_corpus.py` dựng corpus và chỉ mục, `data_audit.py` đối chiếu dữ liệu với nguồn, `build_bundle.py` đóng gói ZIP và `make_notebook.py` sinh notebook. |
| `runtime/` | `runtime.py` chọn cấu hình và nạp mô hình, `serving.py` chạy mô hình sinh và `demo.py` dựng giao diện Gradio. |
| `benchmark/` | `benchmark.py` và `evaluate.py` chạy và tổng hợp đánh giá, `safety_eval.py` kiểm tra an toàn và `new_cases.py` tạo câu hỏi bổ sung. |
| `tier2/` | `scale_suite.py` chuẩn bị và đánh giá bộ Tier 2, `disease_coverage.py` kiểm tra độ phủ theo bệnh. |
| `scoring/` | `judges.py` chấm độc lập, `figures.py` vẽ biểu đồ báo cáo. |
| `notebook/` | Chứa `DACNTT.zip` và bốn notebook để chạy trên Colab. |

## Notebook Colab

| Notebook | Mục đích |
| --- | --- |
| `00_DACNTT_Demo.ipynb` | Chạy giao diện hỏi đáp. Xem [hướng dẫn chạy demo](readme.txt). |
| `01_DACNTT_DoChinh_LapLai.ipynb` | Chạy lượt đo chính B0–B5 và các lượt lặp. |
| `02_DACNTT_DoiChung_Tang2.ipynb` | Chạy các baseline B6 và đánh giá bộ Tier 2. |
| `03_DACNTT_ChamDocLap_BaoCao.ipynb` | Chấm độc lập và tổng hợp kết quả thành báo cáo. |

## Kiểm tra trên máy cục bộ

Chạy các lệnh sau trong PowerShell tại thư mục `source_code` với Python 3.11 trở lên.

```powershell
python -m pip install "numpy>=1.26" "pymupdf>=1.24" "fonttools>=4.50"
$env:PYTHONPATH = ".;src;tests"
python -m unittest discover -s tests -q
```

Các test tích hợp vLLM cần môi trường cho phép kết nối qua `127.0.0.1`. Các lệnh `python -m dacntt.corpus.inventory` và `python -m dacntt.corpus.profile` lần lượt kiểm tra danh mục nguồn và thống kê corpus với cùng thiết lập `PYTHONPATH`.

### Dựng lại gói Colab

Trình đóng gói cần `pyproject.toml` ở gốc `source_code`. Thư mục hiện tại thiếu tệp này. Bản `pyproject.toml` tương ứng có sẵn ở gốc gói `colab/notebook/DACNTT.zip`. Sau khi khôi phục tệp, chạy lệnh sau để dựng lại ZIP và bốn notebook.

```powershell
python colab/build/build_bundle.py --source-output colab/notebook/DACNTT.zip --replace
```

## Báo cáo

- [Kiến trúc hệ thống](docs/BaoCao_KienTruc.pdf)
- [Kết quả benchmark](docs/BaoCao_Benchmark.pdf)
