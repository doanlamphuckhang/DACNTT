DACNTT — HƯỚNG DẪN CHẠY DEMO TRÊN GOOGLE COLAB

YÊU CẦU:
- Google Colab Pro: Có thể chạy A100 với High Ram để sử dụng model Qwen 3.8 27b
- DACNTT.zip được lưu trên MyDrive

CÁC BƯỚC THỰC HIỆN:
1. Chuẩn bị hai tệp trong thư mục colab/notebook/
   - DACNTT.zip
   - 00_DACNTT_Demo.ipynb

2. Tải nguyên tệp DACNTT.zip lên thư mục gốc MyDrive trong Google
   Drive. Mở Google Colab rồi chọn File > Upload notebook để mở
   00_DACNTT_Demo.ipynb từ máy.

3. Chọn Runtime > Change runtime type rồi chọn GPU.
   Giữ PROFILE = 'auto' và ENGINE = 'auto' trong cell Cấu hình.
   GPU cần hỗ trợ BF16. Notebook ưu tiên BF16 khi GPU có tối thiểu
   75 GiB VRAM tổng và 62 GiB trống. Cấu hình NF4 cần tối thiểu
   38 GiB VRAM tổng và 30 GiB trống. GPU 16 GiB không đủ cho demo.

4. Chọn cách mở giao diện trong cell Cấu hình.
   - SHARE_LINK = True để mở bằng liên kết gradio.live có mật khẩu.
     Tài khoản là demo. Nếu để trống DEMO_PASSWORD, notebook tạo mật
     khẩu ngẫu nhiên và hiển thị cùng liên kết ở cuối notebook.
   - SHARE_LINK = False để dùng giao diện ngay trong notebook.

5. Chọn Runtime > Run all. Cấp quyền Google Drive khi được hỏi.
   Giữ APPROVE_INSTALL = True và APPROVE_DOWNLOADS = True nếu bạn đồng
   ý để notebook cài thư viện và tải mô hình. Lần đầu cần chờ tải,
   kiểm tra và nạp mô hình. Khi thấy bảng “Demo đã sẵn sàng”, mở liên
   kết và đăng nhập. Nếu giao diện hiện ngay trong notebook, nhập câu
   hỏi trực tiếp ở đó.

6. Thử nhập câu hỏi “HbA1c phản ánh đường huyết trong bao lâu?”.
   Demo hiển thị câu trả lời, trích dẫn và kết quả kiểm chứng.
   Kết quả được ghi vào MyDrive/DACNTT_Colab/results/demo/.

KHI GẶP LỖI

- Không tìm thấy ZIP. Kiểm tra tên DACNTT.zip và vị trí ở gốc MyDrive.
- ZIP không khớp notebook. Dùng ZIP và notebook trong cùng thư mục
  colab/notebook/, khởi động lại phiên Colab rồi chọn Run all.
- Thiếu VRAM. Chuyển sang GPU có đủ VRAM cho cấu hình đã chọn.
- Không tạo được liên kết Gradio. Notebook thử lại rồi hiện giao diện
  ngay trong notebook. Có thể đặt SHARE_LINK = False ngay từ đầu.
