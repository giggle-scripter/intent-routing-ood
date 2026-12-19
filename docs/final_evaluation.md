# M5 – Kết quả cuối và phân tích lỗi

**D-Entropy là cấu hình chính cho M5 và M6.** Nhóm chọn cấu hình này trên validation, nơi OOD F1 đạt 0,6875 so với 0,5490 của D-Margin. B-MSP là baseline đối chiếu. D-Margin đạt OOD F1 và routing accuracy cao nhất trên test ở các ngưỡng đã khóa, đồng thời từ chối nhầm nhiều truy vấn hợp lệ hơn.

## Dữ liệu và quy trình

Hai classifier học từ 15.000 mẫu known của CLINC150 `plus`. Nhóm dùng toàn bộ validation (3.000 known và 100 OOS) để chọn detector và ngưỡng theo OOD F1. Temperature chỉ được fit trên 3.000 mẫu known validation. Cả chín cấu hình dùng nguyên checkpoint, class mapping, ngưỡng và temperature trên cùng test split (4.500 known, 1.000 OOS, fingerprint `57ba29a2c365a450`).

Bảng M5 lấy số liệu từ [JSON baseline](../artifacts/results/baseline_ood_full_matrix_metrics.json), [JSON DistilBERT](../artifacts/results/distilbert_ood_full_matrix_metrics.json) và frozen configs của M3. Chạy `python -m src.final_evaluation` từ thư mục gốc để tạo lại CSV và ba hình từ các artifact đã lưu. Lệnh này chỉ tổng hợp số liệu và vẽ hình.

## Kết quả trên official test

| ID | Cấu hình | Validation OOD F1 | Test OOD F1 | Recall OOD | Known bị từ chối | Routing accuracy |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| E0 | B-Closed | 0,0000 | 0,0000 | 0,00% | 0,00% | 72,76% |
| E1 | **B-MSP · baseline chọn trên validation** | **0,3981** | **0,4470** | 31,60% | 2,18% | 78,00% |
| E2 | B-Entropy | 0,3347 | 0,4882 | 37,30% | 3,44% | 78,24% |
| E3 | B-Margin | 0,3446 | 0,5598 | 49,40% | 6,02% | 79,93% |
| E4 | D-Closed | 0,0000 | 0,0000 | 0,00% | 0,00% | 78,27% |
| E5 | D-MSP | 0,5990 | 0,6517 | 52,10% | 1,73% | 87,24% |
| E6 | **D-Entropy · cấu hình chính** | **0,6875** | **0,6939** | 56,10% | 1,24% | 88,15% |
| E7 | D-Margin | 0,5490 | **0,7227** | 65,40% | 3,47% | **88,89%** |
| E8 | D-TS-MSP | 0,6305 | 0,6769 | 55,30% | 1,80% | 87,76% |

[CSV đầy đủ](../artifacts/results/final_comparison.csv) có danh tính thí nghiệm, ngưỡng và temperature với đầy đủ precision, confusion counts, metric phân loại known, OOD và routing. AUPR-Out dùng quy ước Average Precision của M3. Closed nhận toàn bộ truy vấn, nên các trường precision và ranking không xác định được để trống.

### Phân loại known intents

Trước rejection, DistilBERT đạt accuracy **95,67%** và Macro-F1 **0,9563** trên 4.500 mẫu known, so với **88,93%** và **0,8883** của TF-IDF + Logistic Regression. Accuracy tăng **6,73 điểm phần trăm**. Contextual representations có thể giúp phân biệt các câu dùng chung từ khóa nhưng khác ngữ cảnh. Kết quả theo từng intent vẫn có ngoại lệ. Cặp `calendar → calendar_update` xuất hiện 9 lần với baseline và 5 lần với DistilBERT trước rejection. Cả hai cũng nhầm `redeem_rewards → rewards_balance` (8 và 6 lần).

### Đóng góp của OOD detection trong từng classifier

| So sánh cùng checkpoint | Routing accuracy | Tăng (điểm %) | OOD chặn đúng | Known từ chối nhầm | Coverage |
| --- | --- | ---: | ---: | ---: | ---: |
| B-Closed → B-MSP | 72,76% → 78,00% | +5,24 | 316 | 98 | 100% → 92,47% |
| D-Closed → D-Entropy | 78,27% → 88,15% | +9,87 | 561 | 56 | 100% → 88,78% |

Mức tăng tính từ số gốc. Trong 98 known bị B-MSP từ chối, 28 mẫu có top-1 đúng. Trong 56 known bị D-Entropy từ chối, 18 mẫu có top-1 đúng. Vì vậy B-MSP tăng ròng 316 − 28 = 288 lượt route đúng, còn D-Entropy tăng 561 − 18 = 543 lượt. So sánh B-MSP với D-Entropy thay đổi cả classifier lẫn cách tính điểm.

![Routing accuracy của Closed và phương án có OOD](../artifacts/figures/final_routing_comparison.png)

### So sánh detector và đánh đổi khi giữ D-Entropy

B-MSP dẫn đầu nhóm baseline về F1 trên validation. Trên test, B-Margin có recall và F1 cao hơn B-MSP nhưng từ chối nhầm 271 known so với 98. B-MSP vẫn có precision, AUROC và AUPR-Out cao nhất nhóm baseline. Trong nhóm DistilBERT, D-Entropy dẫn đầu F1 validation và có các chỉ số ranking tốt nhất trên test (AUROC **0,9628**, AUPR-Out **0,8722**, FPR95 **14,82%**).

D-Margin phát hiện **654** OOS, thêm **93** so với D-Entropy. Đổi lại, nó từ chối nhầm **156** known so với **56**, giảm precision từ **90,92%** xuống **80,74%**. Routing accuracy cao hơn **0,75 điểm phần trăm**, tương đương 41 truy vấn. Đây là hai điểm vận hành ở ngưỡng đã khóa. Nhóm giữ D-Entropy theo lựa chọn trước test và ưu tiên giảm từ chối nhầm known. Tỷ lệ OOS tăng từ 3,23% trên validation lên 18,18% trên test, ảnh hưởng tới precision, F1 và AUPR-Out khi so giữa hai split.

![Recall OOD theo tỷ lệ từ chối nhầm known tại từng ngưỡng khóa](../artifacts/figures/final_ood_tradeoff.png)

### Temperature scaling trên DistilBERT

| Chỉ số | Validation MSP | Validation TS-MSP | Test MSP | Test TS-MSP |
| --- | ---: | ---: | ---: | ---: |
| Known accuracy | 96,20% | 96,20% | 95,67% | 95,67% |
| Known Macro-F1 | 0,9618 | 0,9618 | 0,9563 | 0,9563 |
| NLL trên known ↓ | 0,185377 | 0,182114 | 0,185170 | 0,183052 |
| ECE trên known ↓ | 1,5167% | 0,7915% | 1,5817% | 0,8181% |
| AUROC | 0,9699 | 0,9715 | 0,9570 | 0,9591 |
| AUPR-Out | 0,5958 | 0,6154 | 0,8417 | 0,8495 |
| OOD precision | 60,82% | 62,14% | 86,98% | 87,22% |
| OOD recall | 59,00% | 64,00% | 52,10% | 55,30% |
| OOD F1 | 0,5990 | 0,6305 | 0,6517 | 0,6769 |
| Known bị từ chối | 1,27% | 1,30% | 1,73% | 1,80% |
| Routing accuracy | 94,61% | 94,81% | 87,24% | 87,76% |

Cả hai dùng cùng checkpoint và samples. Chia logits cho temperature dương (`T = 1.0969278981532782`) giữ thứ tự lớp trong mỗi mẫu, nên các chỉ số phân loại trước rejection không đổi. NLL và ECE giảm ở cả hai split. OOD recall và F1 tăng, đồng thời tỷ lệ từ chối nhầm known cũng tăng nhẹ. Hai ngưỡng được chọn riêng trên validation, nên thay đổi ở quyết định OOD phản ánh cả calibration và ngưỡng.

## Lỗi định tuyến

Các nhóm lỗi loại trừ nhau và khớp với số mẫu có nhãn đầu ra sai trong dự đoán test đã lưu.

| Nhóm lỗi | B-MSP | D-Entropy |
| --- | ---: | ---: |
| OOS được chấp nhận | 684 | 439 |
| Known bị từ chối nhầm | 98 | 56 |
| Known được chấp nhận nhưng sai intent | 428 | 157 |
| **Tổng lỗi định tuyến** | **1.210** | **652** |

![Confusion matrix nhị phân OOD của B-MSP và D-Entropy trên test](../artifacts/figures/final_ood_confusion_matrix.png)

Ma trận nhị phân chỉ ghi nhận chấp nhận hay từ chối. Một mẫu known được chấp nhận có thể vẫn sai intent.

### Ví dụ từ test predictions

| ID mẫu | Câu gốc | Cấu hình | Nhãn thật → top-1 | Confidence | Điểm OOD / ngưỡng | Quyết định và lỗi |
| ---: | --- | --- | --- | ---: | ---: | --- |
| 4549 | read text | B-MSP | `oos` → `text` | 0,8504 | 0,1496 / 0,9640 | Accept, lọt OOS |
| 4549 | read text | D-Entropy | `oos` → `text` | 0,9969 | 0,0069 / 0,3737 | Accept, lọt OOS |
| 5272 | how long should an essay be | B-MSP | `oos` → `cook_time` | 0,8049 | 0,1951 / 0,9640 | Accept, lọt OOS |
| 5272 | how long should an essay be | D-Entropy | `oos` → `cook_time` | 0,1889 | 0,7218 / 0,3737 | Reject, chặn đúng OOS |
| 2554 | is electricity the same in france | D-Entropy | `plug_type` → `plug_type` | 0,3418 | 0,6649 / 0,3737 | Reject nhầm dù top-1 đúng |
| 988 | what time is it in phoenix | D-Entropy | `timezone` → `time` | 0,9969 | 0,0065 / 0,3737 | Accept, sai intent |
| 1034 | what have i spent things on | B-MSP | `transactions` → `spending_history` | 0,3994 | 0,6006 / 0,9640 | Accept, sai intent |

`read text` cho thấy truy vấn gần từ khóa của intent hỗ trợ có thể được gán xác suất rất cao dù nằm ngoài phạm vi. Câu hỏi về độ dài bài luận cho thấy top-1 giống nhau vẫn có thể dẫn đến hai quyết định OOD khác nhau. Các cặp `time`/`timezone` và `transactions`/`spending_history` minh họa ranh giới giữa các intent gần nghĩa. Đây là các ví dụ quan sát được, chưa đủ để xác định nguyên nhân chung.

## Giới hạn và bàn giao M6

- Kết quả đến từ một benchmark. Validation có 100 OOS và được dùng để chọn ngưỡng, detector và fit temperature trên phần known. D-Entropy vẫn cho lọt 439/1.000 OOS ở ngưỡng đã chốt.
- M2 từng xem known-only test theo protocol ban đầu. [M1](../data/README.md#validation-and-cache) ghi nhận ba câu trùng khớp nguyên văn giữa train và validation, hai câu giữa train và test. Kết quả M5 giữ nguyên split nguồn.
- Nguồn CUDA của DistilBERT test export dựa trên xác nhận của teammate M4 và checkpoint local khớp frozen hash. ZIP dự đoán không chứa metadata export riêng. Kiểm tra validation CPU trước đây ghi nhận một mẫu đổi quyết định ngay sát ngưỡng dù toàn bộ nhãn top-1 khớp.

M6 dùng checkpoint DistilBERT `checkpoint-4690` và mục `detectors.entropy` trong [frozen config](../artifacts/results/distilbert_ood_config.json). Tính normalized predictive entropy từ xác suất gốc với **calibration `none`**, từ chối khi **score `>= 0.37370958303789187`**. Với truy vấn được chấp nhận, trả intent top-1 theo ID nhãn gốc.
