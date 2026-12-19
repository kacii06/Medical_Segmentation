# Phân tích hiệu quả dữ liệu huấn luyện

Split: 264 / 528 / 800 ảnh train; validation=100, test=100.

## Kết quả đo được

Các giá trị dưới đây được tính từ checkpoint thực tế trên cùng test manifest. Không có giá trị nào được nội suy.

| Model variant | Train | Samples | Test Dice | Test IoU | Best epoch | Optimizer steps | Params | Train time (s) | Train status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| SegFormer | 33% | 264 | 0.8776 | 0.8029 | 90 | 1700 | 3714401 | 1311.4796 | complete |
| SegFormer | 66% | 528 | 0.8952 | 0.8284 | 84 | 3300 | 3714401 | 2382.8962 | complete |
| SegFormer | 100% | 800 | 0.8919 | 0.8241 | 71 | 4600 | 3714401 | — | complete |
| U-Net pretrained | 33% | 264 | 0.8775 | 0.8059 | 38 | 1003 | 24436369 | 794.5808 | complete |
| U-Net pretrained | 66% | 528 | 0.8927 | 0.8297 | 24 | 1485 | 24436369 | 1206.3295 | complete |
| U-Net pretrained | 100% | 800 | 0.8879 | 0.8254 | 35 | 2800 | 24436369 | — | complete |
| U-Net scratch | 33% | 264 | 0.7189 | 0.6032 | 93 | 1700 | 7763041 | 11649.9063 | complete |
| U-Net scratch | 66% | 528 | 0.7861 | 0.6838 | 56 | 2211 | 7763041 | — | interrupted_or_incomplete |
| U-Net scratch | 100% | 800 | 0.8384 | 0.7531 | 96 | 5000 | 7763041 | — | complete |

## So sánh data efficiency

Các checkpoint của lượt chưa hoàn tất được giữ lại để tham khảo, nhưng không đưa vào biểu đồ hay kết luận so sánh.

- DE02 (U-Net scratch 66%): đã đánh giá checkpoint tốt nhất sau 67 epoch; lượt train bị gián đoạn trước khi hoàn tất.

Dice cao nhất ở 33%: **SegFormer** (0.8776).
Retention Dice cao nhất ở 33%: **U-Net pretrained** (98.82%).

| Model variant | Dice drop 33% | Dice drop 66% | Retention 33% | Retention 66% |
|---|---:|---:|---:|---:|
| U-Net pretrained | 0.0105 | -0.0048 | 98.82% | 100.54% |
| SegFormer | 0.0143 | -0.0033 | 98.40% | 100.37% |

## Diễn giải và giới hạn

- U-Net scratch và U-Net pretrained là hai model variant; khác biệt giữa chúng gồm cả khởi tạo pretrained, không chỉ kiến trúc.
- SegFormer dùng MiT-B0 pretrained theo cấu hình baseline. So sánh giữa các variant không cô lập riêng ảnh hưởng của kiến trúc khỏi pretrained initialization.
- Mỗi cấu hình dùng một seed. Kết quả mô tả run này, không chứng minh khác biệt có ý nghĩa thống kê.
- Giữ cùng số epoch đồng nghĩa các tập train nhỏ có ít optimizer steps hơn mỗi epoch. Vì vậy kết quả phản ánh đồng thời lượng dữ liệu và tổng số lần cập nhật theo protocol này.
- Split 100% được tái dựng từ code hiện tại với seed 123 và tỷ lệ 0.1/0.1. Checkpoint cũ không kèm manifest, nên chưa thể xác nhận độc lập split lịch sử. Các baseline được đánh giá lại trên test split tái dựng; nếu split train ban đầu khác, khả năng baseline từng thấy ảnh test không thể loại trừ.
- Thời gian train của baseline cũ không có trong history/checkpoint và được để trống; không suy đoán thời gian đó.
- Các run mới tắt torch.compile do môi trường Windows này không có Triton hoạt động và tắt TensorBoard vì package chưa cài. Kiến trúc, loss, optimizer và hyperparameters còn lại được clone từ config baseline.

## Artifacts

Metrics: `results/metrics/summary.csv` and `summary.json`. Per-image scores are in `metrics/per_image.csv`; figures are exported as 300-DPI PNG and PDF.
