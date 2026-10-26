# Bài báo áp dụng trong DACNTT

Tài liệu ghi rõ mỗi bài báo được dùng cho phần nào của hệ thống, mượn ý tưởng gì, khác bài gốc ở đâu và đo tác dụng
bằng cách nào. Không bài nào được chép mã; mọi ý tưởng được viết lại trong mã của dự án.

Bản PDF của các bài chính nằm trong `papers/` ở gốc dự án. Thư mục này bị loại khỏi git và khỏi gói
Colab vì phần lớn các bài dùng giấy phép arXiv không cho phân phối lại.

## Tổng hợp

| Bài báo | Phần của hệ thống | Ý tưởng mượn | Mã nguồn | Bật mặc định |
|---|---|---|---|---|
| RARR, ACL 2023 (arXiv:2210.08726) | Agentic RAG, sửa bản nháp | Tìm bằng chứng cho từng ý của bản nháp rồi sửa ý theo bằng chứng, giữ nguyên phần còn lại | `session._revise_claims`, `session.quoted_sentence`, `session.revision_gain` | Có, trong chế độ `agentic` |
| Self-Ask, Findings of EMNLP 2023 (arXiv:2210.03350); i-MedRAG, arXiv:2408.00727 | Agentic RAG, bổ sung vế còn thiếu | Tách câu hỏi nhiều bước thành câu hỏi phụ, tìm riêng cho từng câu hỏi phụ | `session._cover`, `session.missing_parts`, `session.cover_gain` | Có, trong chế độ `agentic` |
| Adaptive-RAG, NAACL 2024 (arXiv:2403.14403) | Benchmark, bộ `multi` | Tìm nhiều vòng có ích ở câu nhiều bước, gần như không có ích ở câu một bước; phải đo hai loại câu riêng | `data/evaluation/t2dm_multi_v1`, bước B4 | Có, trong giai đoạn `main` |
| CHARM, arXiv:2606.04435 | Agentic RAG, truy vấn viết lại | Kiểm tra nhất quán giữa các tầng để lỗi ở bước giữa không lan xuống bước sau; lỗi thì bỏ đầu ra của tầng đó | `session.stage_drift`, `session._rewritten_round`, `session.missing_parts` | Có |
| Diagnosing Search Agents, arXiv:2608.01913 | Đánh giá | Tách lỗi do chưa tìm thấy bằng chứng khỏi lỗi dùng bằng chứng; phân loại vòng tìm có ích, lặp lại, rỗng | `evaluate.trajectory_diagnostics` | Có, trong mọi lượt đánh giá |
| RAG-Safety-Bench, arXiv:2609.11758 | Đánh giá an toàn | Bốn loại ngữ cảnh, audit khả năng trả lời, tách từ chối vì an toàn và vì thiếu thông tin | `safety_eval.py` | Có, bước B5 của giai đoạn `main` |
| Legibility is Not Interpretability, arXiv:2609.04194 | Kiểm chứng | Không dùng LLM làm giám khảo cho việc hỗ trợ; bộ dịch chỉ dịch | `verify.py` | Có |
| MiniCheck, EMNLP 2024 (arXiv:2404.10774) | Kiểm chứng qua bản dịch | Bộ kiểm chứng nhỏ huấn luyện riêng cho câu do LLM viết, đọc tài liệu theo khúc và ghép thông tin của nhiều câu | `support_checker.py`, `runtime.MiniCheck`, `verify.ClaimGate._check` | Có, khi mô hình đạt bài thử đầu phiên |
| LAD-RAG (trích trong `claim_gate.py`) | Kiểm chứng bảng | Dùng cấu trúc tài liệu tường minh: NLI của câu gắn hàng chỉ xem đúng hàng đó và chú thích | `claim_gate.claim_premises` | Có |
| HalluGuard, Findings ACL 2026 | Kiểm chứng | Gắn nhãn từng câu là được hỗ trợ, mâu thuẫn hay không có trong bằng chứng; không hiển thị câu chưa kiểm chứng | `claim_gate.py` (nhãn từng ý), `verify.py` | Có; bộ kiểm chứng là NLI và luật tất định, không phải mô hình sinh |
| Selective Question Answering under Domain Shift, ACL 2020; El-Yaniv và Wiener, JMLR 2010 | Benchmark, chính sách hiển thị | Trả lời có chọn lọc: một ngưỡng tin cậy đổi độ phủ lấy rủi ro, và phải báo cả hai | `benchmark_metrics.policy_summary`, `demo.render_policies` | Có, với `DISPLAY_POLICY = 'annotate'` |
| FActScore, EMNLP 2023 | Benchmark, cờ kiểm chứng | Chấm câu trả lời dài theo từng ý: tỉ lệ ý được nguồn hỗ trợ | `claim_gate.review_status`, `benchmark_metrics.flag_summary`, `evaluate.summarize_claim_review` | Có |

## Agentic RAG

### RARR: Researching and Revising What Language Models Say, Using Language Models

- Tác giả, năm: Luyu Gao, Zhuyun Dai, Panupong Pasupat và cộng sự; ACL 2023, arXiv:2210.08726.
- Bài gốc: sau khi mô hình viết xong, sinh truy vấn cho từng ý, tìm bằng chứng, kiểm tra ý có khớp bằng chứng không, rồi
  sửa ý không khớp với thay đổi nhỏ nhất, để giữ phần còn lại của văn bản.
- Áp dụng: Agentic RAG soạn cùng bản nháp với RAG cơ bản; cổng kiểm chứng đóng vai bước kiểm tra. Mỗi ý chưa xác nhận hoặc
  lệch nguồn được tìm thêm bằng chính câu đó (`session._claim_candidates`), rồi một lượt gọi Qwen chọn thay ý bằng câu
  nguồn hoặc giữ nguyên (`session._revise_claims`). Chỉ ý lệch nguồn hay ý lặp lại mới được bỏ: nhãn chưa xác nhận chỉ
  cho biết cổng chưa tìm được câu nguồn, không cho biết ý sai; một bản dịch đúng của nguồn tiếng Anh mà cổng chưa xác
  nhận được cũng mang nhãn đó. Ý đã khớp nguồn không bị sửa.
- Khác bài gốc: không sinh truy vấn bằng mô hình; câu thay tiếng Việt phải là đoạn chép liền của câu nguồn
  (`session.quoted_sentence`), nên mô hình chọn bằng chứng chứ không viết lại bằng chứng; bản sửa chỉ được giữ khi cổng
  kiểm chứng chấm nó tốt hơn (`session.revision_gain`); khi mô hình bỏ mọi ý của bản nháp, câu trả lời thành từ chối.
- Đo: `revision.attempted`, `revision.accepted`, `revision.quoted`, `revision.deleted`, `revision.refused_edits` của biến
  thể `agentic` trong mỗi lượt đánh giá.

### Self-Ask và i-MedRAG: câu hỏi phụ cho vế còn thiếu

- Tác giả, năm: Ofir Press, Muru Zhang, Sewon Min và cộng sự, "Measuring and Narrowing the Compositionality Gap in
  Language Models", Findings of EMNLP 2023, arXiv:2210.03350; Guangzhi Xiong, Qiao Jin, Xiao Wang và cộng sự, "Improving
  Retrieval-Augmented Generation in Medicine with Iterative Follow-up Questions", arXiv:2408.00727. Không có bản PDF trong
  `papers/`.
- Bài gốc: mô hình tự đặt câu hỏi phụ cho từng bước của câu hỏi nhiều bước và trả lời từng câu hỏi phụ trước khi trả lời
  câu hỏi gốc; i-MedRAG lặp lại việc đặt câu hỏi phụ và tìm kiếm cho câu hỏi y khoa.
- Áp dụng: sau khi bản nháp được kiểm chứng và sửa, một lượt gọi liệt kê tối đa 2 vế của câu hỏi mà câu trả lời chưa nêu,
  mỗi vế là một câu hỏi phụ được phép nêu tên mà câu trả lời đã nêu (vế sau của câu hỏi hai bước). Mỗi câu hỏi phụ được
  tìm riêng; một lượt gọi chọn câu nguồn trả lời vế đó theo luật chép của bước sửa (`session._cover`).
- Khác bài gốc: chỉ một vòng, không để mô hình tự viết câu trả lời cho câu hỏi phụ; câu hỏi phụ thêm con số hay nhóm bệnh
  nhân bị loại trước khi tìm (`session.stage_drift`); câu thêm vào chỉ được giữ khi cổng xác nhận thêm ý mà không thêm ý
  chưa xác nhận hay lệch nguồn (`session.cover_gain`).
- Đo: `coverage.checked`, `coverage.with_missing_parts`, `coverage.accepted`, `coverage.added_sentences` của biến thể
  `agentic`; Điểm của Agentic so với RAG cơ bản trên bộ `multi` (B4).

### Adaptive-RAG: đo riêng câu một bước và câu nhiều bước

- Tác giả, năm: Soyeong Jeong, Jinheon Baek, Sukmin Cho, Sung Ju Hwang, Jong C. Park; NAACL 2024, arXiv:2403.14403. Không
  có bản PDF trong `papers/`.
- Bài gốc: phân loại độ phức tạp của câu hỏi; tìm nhiều vòng có ích ở câu nhiều bước nhưng tốn thêm mà gần như không có
  ích ở câu một bước.
- Áp dụng: không dùng bộ phân loại. Bài được dùng để thiết kế benchmark: bộ `test` có 41/42 câu tập B cần một đoạn, nên
  bộ `multi` (20 câu, mỗi câu hai hoặc ba nhóm bằng chứng) được thêm thành bước B4, báo riêng với B3.

## Kiểm chứng qua bản dịch

### MiniCheck: Efficient Fact-Checking of LLMs on Grounding Documents

- Tác giả, năm: Liyan Tang, Philippe Laban, Greg Durrett; EMNLP 2024, arXiv:2404.10774. Mô hình
  `lytang/MiniCheck-Flan-T5-Large`, giấy phép MIT.
- Bài gốc: huấn luyện bộ kiểm chứng nhỏ trên dữ liệu tổng hợp, trong đó mỗi ý chỉ được hỗ trợ khi ghép thông tin của
  hai câu. Trên LLM-AggreFact, bản Flan-T5 0,8B đạt 74,7 độ chính xác cân bằng, ngang GPT-4 (75,3), trong khi các mô
  hình NLI câu đạt 61 đến 68.
- Áp dụng: phía tiếng Anh của nhánh dịch. Ý tiếng Việt được dịch sang tiếng Anh như trước; MiniCheck đọc bản dịch với
  từng câu nguồn tiếng Anh và với chuỗi hai, ba câu liền nhau (`claim_gate.window_premises`), và ý qua khi xác suất được
  hỗ trợ trên 0,5. Các luật tất định về số, đơn vị, phép so sánh, phủ định, tên thuốc và một nửa số từ nội dung vẫn chạy
  trước, và chỉ câu nguồn qua các luật đó mới được chấm. Luật số từ được giữ vì khi bỏ nó, MiniCheck xác nhận cả câu
  ngắn, chung chung từ câu nguồn không liên quan (đối chứng câu trích tiếng Anh: nhận nhầm 8/903 thay vì 1/903).
- Khác bài gốc: không dùng gói `minicheck`; `runtime.MiniCheck` tái hiện cách chấm của mã gốc (tiền tố `predict:`, hai
  token nhãn ở bước giải mã đầu, khúc 500 từ, lấy điểm cao nhất) và từ chối thay vì cắt đầu vào quá 2048 token. Không
  đọc cả tài liệu làm một câu nguồn, để ý được xác nhận chỉ ra đúng các câu đứng sau nó. Ngưỡng 0,5 là quy tắc của bài
  gốc, không chỉnh trên dữ liệu của dự án. Bài thử đầu phiên gồm sáu cặp câu tự viết, không lấy từ corpus hay bộ câu hỏi.
- Đo: B0 phần nguồn tiếng Anh (`evaluate.english_gate_validity`): tỉ lệ cờ nhầm trên câu trích chuẩn đã dịch và tỉ lệ
  chấp nhận nhầm trên câu trích của câu hỏi không liên quan; trong bản nháp, `translation.label` và
  `translation.support_model` của từng ý.

## Kiểm tra liên tầng và chẩn đoán tìm kiếm

### Cascading Hallucination in Agentic RAG: The CHARM Framework

- Tác giả, ngày: Saroj Mishra; arXiv:2606.04435, 03/06/2026. Giấy phép arXiv không độc quyền, không có mã.
- Bài gốc: lỗi ở bước đầu lan và khuếch đại qua các bước sau. CHARM gồm kiểm chứng từng tầng bằng NLI, theo dõi độ
  lệch ngữ nghĩa giữa các tầng bằng nhúng, theo dõi độ tin cậy và bộ kích hoạt xử lý (tìm lại, ngưỡng, kiểm chứng song
  song, quay lui).
- Áp dụng: đầu ra trung gian do mô hình viết là hai truy vấn viết lại (tiếng Việt, tiếng Anh) của vòng tìm thêm, khi bản
  nháp của Agentic RAG từ chối trả lời, và các câu hỏi phụ của bước bổ sung vế còn thiếu (`session.missing_parts`). `session.stage_drift` loại truy vấn thêm con số không có trong câu hỏi, đổi đơn vị
  của một con số câu hỏi nêu, hoặc nêu nhóm bệnh nhân (trẻ vị thành niên, thai kỳ) câu hỏi không nhắc. Truy vấn bị loại
  được ghi `dropped` trong nhật ký; truy vấn còn lại vẫn chạy (tương ứng cách quay lui của CHARM).
  "Típ 2" và tên nhóm thuốc có chữ số như GLP-1 không bị tính là con số.
- Khác bài gốc: dùng các bất biến tất định của cổng kiểm chứng (con số, đơn vị) và mẫu nhóm bệnh nhân của
  `answer_guard`, không dùng ngưỡng nhúng 0,18 hay NLI 0,72 của bài vì không được chỉnh ngưỡng trên bộ dev. Không theo
  dõi độ tin cậy vì mô hình không trả về độ tin cậy đã hiệu chỉnh. Câu thay của bước sửa ý được kiểm tra nguyên văn với
  câu nguồn (`session.quoted_sentence`), tương ứng kiểm chứng từng tầng.
- Đo: `agent_guards.dropped_queries`.

### Diagnosing Search Behavior and Failure Modes in Long-Horizon Search Agents

- Tác giả, ngày: Qi Liu, Jiaxin Mao, Fengbin Zhu, Tat-Seng Chua; arXiv:2608.01913, 03/08/2026, CC BY 4.0, không có mã.
- Bài gốc: phân lỗi thành khoảng trống truy xuất (không tài liệu chuẩn nào xuất hiện trong cả quá trình) và khoảng trống
  sử dụng (đã tìm thấy nhưng trả lời sai); phân vòng tìm thành có ích, lặp lại, rỗng; đo phần đuôi lãng phí và vòng đầu
  tiên có tài liệu chuẩn.
- Áp dụng: `evaluate.trajectory_diagnostics` tính các chỉ số này cho mọi biến thể từ nhật ký tìm kiếm, với tài liệu chuẩn
  là hợp các nhóm bằng chứng bắt buộc.
- Khác bài gốc: thành công được xấp xỉ bằng câu trả lời đã kiểm chứng được hiển thị, không phải độ đúng do người chấm;
  nhãn bằng chứng là tập neo không đầy đủ; câu bị định tuyến nhầm được tách thành nhóm riêng.
- Đo: `diagnostics.retrieval_gap_rate`, `utilization_gap_rate`, `search_rounds`, `mean_wasted_tail`, `first_gold_round`.

## Kiến trúc RAG đối chứng (B6)

Các bài dưới đây không được đưa vào hệ thống; mỗi bài được viết lại thành một phương pháp đối chứng trong
`colab/baselines.py`, chạy trên cùng kho tài liệu, mô hình sinh, cổng kiểm chứng và bộ chấm (notebook
`DACNTT_Baselines.ipynb`, thiết kế ở mục 3 và B6 của `docs/THIET_KE_BENCHMARK.md`).

| Phương pháp | Bài báo | Phần giữ theo bài | Phần thay cho phù hợp dự án |
|---|---|---|---|
| Naive RAG | Lewis và cộng sự, NeurIPS 2020; Gao và cộng sự, arXiv:2312.10997 | Tìm một lần rồi sinh | Bộ tìm kiếm là E5 |
| CRAG | Yan và cộng sự, arXiv:2401.15884 | Chấm từng đoạn thành đúng, mơ hồ, sai; lọc câu của đoạn đúng; tìm lại khi sai hoặc mơ hồ | Qwen thay bộ chấm T5; tìm lại trong kho thay tìm trên web; E5 xếp hạng câu |
| LightRAG | Guo và cộng sự, arXiv:2410.05779 | Đồ thị thực thể, quan hệ do LLM trích; từ khóa hai mức; prompt có thực thể, quan hệ và đoạn nguồn | Thực thể và quan hệ khớp bằng E5 đa ngôn ngữ |
| HippoRAG 2 | Gutiérrez và cộng sự, ICML 2025, arXiv:2502.14802 | Nút đoạn văn, cạnh đồng nghĩa 0,8, khớp bộ ba, LLM lọc bộ ba, PageRank cá nhân hóa hệ số 0,5, trọng số đoạn 0,05 | E5 thay NV-Embed |
| SEMA-RAG | Huang và cộng sự, Findings of ACL 2026, arXiv:2605.17101 | Ba tác tử phân tích, tìm kiếm theo độ đủ bằng chứng (2 vòng, 3 truy vấn), thẩm định thành báo cáo | E5 thay MedCPT; 8 đoạn mỗi truy vấn thay 16 vì đoạn ở đây dài hơn; trả lời tự do thay chọn đáp án |
| MASS-RAG | Xiao và cộng sự, Findings of ACL 2026, arXiv:2604.18509 | Ba tác tử lọc (tóm tắt, trích nguyên văn, phân tích) và tác tử tổng hợp; tắt tác tử trả lời từng bản như bài khuyên cho câu trả lời dài | Không có |

Đã đọc nhưng không đưa vào B6: LiteRAG (arXiv:2609.10239) cần phát hiện cộng đồng và bộ ngưỡng tinh chỉnh riêng;
Med-SRAF cần UMLS; RouteRAG và R-Search cần huấn luyện tăng cường. HalluGuard (Findings of ACL 2026, arXiv:2510.00880),
mô hình 4B kiểm tra ý có được tài liệu hỗ trợ, là ứng viên thay MiniCheck ở phía tiếng Anh của cổng; chưa thử.

## Benchmark

### Trả lời có chọn lọc

- Bài: Amita Kamath, Robin Jia, Percy Liang, "Selective Question Answering under Domain Shift", ACL 2020; Ran El-Yaniv,
  Yair Wiener, "On the Foundations of Noise-free Selective Classification", JMLR 2010.
- Bài gốc: một hệ thống được phép không trả lời; chất lượng của nó là đường cong rủi ro theo độ phủ khi đổi ngưỡng tin cậy,
  không phải một con số ở một ngưỡng.
- Áp dụng: với chính sách `annotate`, cổng kiểm chứng không quyết định có câu trả lời hay không. `policy_summary` đọc cùng một bộ bản
  nháp đã chấm theo năm chính sách hiển thị, với tỉ lệ ý khớp nguồn làm thước tin cậy, và báo độ phủ (câu tập B được trả
  lời, ý chuẩn được bao phủ) cạnh rủi ro (ý chuẩn bị mâu thuẫn, câu tập C bị trả lời nhầm).
- Khác bài gốc: năm điểm cố định thay cho đường cong liên tục, vì 72 câu không đủ để vẽ đường cong có ý nghĩa; không có
  bộ hiệu chỉnh riêng, nên chính sách phải được chọn trên `dev` hoặc `heldout`.
- Đo: `benchmark.policies` của từng phương pháp trong `comparison.json`.

### FActScore: Fine-grained Atomic Evaluation of Factual Precision in Long Form Text Generation

- Tác giả, năm: Sewon Min và cộng sự, EMNLP 2023.
- Bài gốc: câu trả lời dài được tách thành các ý nguyên tử; điểm là tỉ lệ ý được một nguồn tri thức hỗ trợ, và bộ chấm tự
  động được kiểm bằng nhãn của người chấm.
- Áp dụng: mỗi ý của câu trả lời mang nhãn khớp nguồn, chưa xác nhận hoặc lệch nguồn; `flag_summary` báo tỉ lệ từng
  nhãn theo phương pháp, và `claim_review.csv` cùng `summarize_claim_review` đo nhãn tự động so với người chấm.
- Khác bài gốc: ý được tách theo câu và dòng của bản nháp, không dùng mô hình để tách; nguồn tri thức là các đoạn truy
  xuất của chính câu hỏi, không phải cả kho; bộ chấm là cổng NLI với các kiểm tra số và bảng, không phải LLM.
- Đo: `benchmark.flags.claim_shares`, và sau khi chấm tay `false_accept_rate`, `false_flag_rate`, kappa.
