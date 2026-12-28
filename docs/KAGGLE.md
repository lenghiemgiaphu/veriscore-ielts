# Chạy trên Kaggle

Mỗi khối dưới đây là một ô (cell) trong notebook. Chạy lần lượt từ trên xuống.

## Chuẩn bị (một lần)
1. **Dữ liệu.** Cần một file CSV gồm các bài viết **đã có điểm**, mỗi dòng một bài. Cột bắt buộc:
   `prompt`, `essay`, `Overall`. Nên có `ID`, `image_description` (Task 1) và `TR`, `CC`, `LR`, `GRA`.
   Dưới 100 bài thì kết quả không được báo cáo. File mẫu 5 bài chỉ để thử code.
2. Trên Kaggle tạo một Dataset mới, tải file lên và để **Private**.
3. Trong notebook, thêm Dataset đó ở mục Input, chọn accelerator **GPU T4 x2** và bật Internet.

## Ô 1: lấy code và cài đặt
```python
%cd /kaggle/working
!test -d veriscore-ielts || git clone https://github.com/lenghiemgiaphu/veriscore-ielts.git
%cd /kaggle/working/veriscore-ielts
!git pull --ff-only
!make setup
```
Ô này chạy lại được. Đừng dùng `rm -rf veriscore-ielts`: lệnh đó xóa cả `artifacts/`.

## Ô 2: thử GPU, chưa cần dữ liệu
```python
!nvidia-smi
!make gpu-check
```
Chỉ đi tiếp khi ô này kết thúc không có lỗi. Nếu thấy `OutOfMemoryError`, xem `docs/GPU_RUN.md`, mục 1.

## Ô 3: đưa dữ liệu vào
```python
!find /kaggle/input -name "*.csv" -size +0
```
Chép đường dẫn vừa in ra vào dòng đầu của ô dưới:
```python
CSV = "/kaggle/input/.../train.csv"
!mkdir -p data && cp "{CSV}" data/train.csv
!make audit DATA=data/train.csv
```
Kiểm tra số dòng. Nếu thấy "Too few essays to train on" thì dừng lại: đó chưa phải dữ liệu đầy đủ.

## Ô 4: lấy lại kết quả của phiên trước (bỏ qua ở lần đầu)
Thêm output của phiên trước vào Input, rồi chạy:
```python
import glob
found = glob.glob("/kaggle/input/**/veriscore-ielts/artifacts", recursive=True)
print(found)
if found:
    !cp -rn "{found[0]}/." artifacts/
```

## Ô 5: huấn luyện
```python
!timeout -k 60 11h make all-gpu DATA=data/train.csv
```
Một phiên GPU dài tối đa khoảng 12 giờ. `timeout` dừng trước hạn để notebook kết thúc bình thường và
giữ được output. Nếu chưa xong, mở phiên mới, chạy lại từ ô 1 và không bỏ qua ô 4: các fold đã xong
được dùng lại. Nên chạy bằng **Save Version → Save & Run All**, vì cách đó không cần giữ trình duyệt mở.

## Ô 6: đóng gói kết quả
```python
!zip -qr /kaggle/working/veriscore-results.zip artifacts README.md docs -x "*.safetensors"
```
Tải `veriscore-results.zip` về và giữ riêng: `artifacts/` chứa điểm từng bài, không đưa lên GitHub.

Trọng số của mô hình không được giữ lại (`keep_checkpoints: false`), nên mô hình neural không chấm
được bài mới sau khi chạy. Muốn chấm bài mới, đặt `keep_checkpoints: true` trước ô 5; cần khoảng 17 GB
cho mỗi mô hình.
