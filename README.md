# Intent Routing with Out-of-Distribution Detection

Dự án định tuyến truy vấn vào **150 intent được hỗ trợ** hoặc trả về **OOD** nếu hệ thống quyết định từ chối. Nhóm so sánh hai bộ phân loại là TF-IDF + Logistic Regression và DistilBERT, kết hợp với các cách tính điểm OOD sau phân loại.

## Dữ liệu và quy trình đánh giá

Dự án dùng CLINC150 (`clinc/clinc_oos`, cấu hình `plus`) và giữ nguyên các split của dataset. `oos` là nhãn đánh giá truy vấn ngoài phạm vi. Hai classifier chỉ học trên các intent known. [Hướng dẫn dữ liệu và ánh xạ nhãn](data/README.md)

| Split | Known | OOS | Vai trò |
| --- | ---: | ---: | --- |
| Train | 15.000 | 250 | Huấn luyện trên known |
| Validation | 3.000 | 100 | Chọn detector và ngưỡng trên toàn split, fit temperature trên known |
| Test | 4.500 | 1.000 | Đánh giá với checkpoint, ngưỡng và temperature đã khóa |

## Cài đặt và kiểm tra

Dùng Python 3.13. Chạy các lệnh từ thư mục gốc của dự án.

**Windows PowerShell**

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Nếu launcher Windows không thấy Python do pyenv-win quản lý, chạy `& (pyenv which python) --version` để xác nhận Python 3.13 rồi dùng `& (pyenv which python) -m venv .venv`.

**macOS/Linux**

```bash
python3.13 -m venv .venv
source .venv/bin/activate
```

Sau khi kích hoạt `.venv`, cài dependencies và chạy kiểm tra offline của repo. `requirements.txt` cố định scikit-learn ở phiên bản `1.10.0` để nạp được checkpoint B-MSP từ M2.

```bash
python -m pip install -r requirements.txt
python -m pip install -r requirements-dev.txt
python -m pip check
python -m compileall src
python -m ruff check src tests
python -m pytest -q -rs
```

## Chạy nhanh classifier

### TF-IDF + Logistic Regression

Dùng các lệnh sau khi cần huấn luyện baseline hoặc export lại từ checkpoint có sẵn. `export` ghi dự đoán của split được yêu cầu. Với checkpoint M2 gốc, dùng `.venv` đã cài `requirements.txt` để khớp phiên bản scikit-learn trong `baseline_metadata.json`.

```bash
python -m src.train_baseline --mode train
python -m src.train_baseline --mode export --split validation
```

[Config baseline](configs/baseline.yaml) dùng unigram và bigram, tối đa 50.000 features và seed 42. Model lưu tại `artifacts/models/baseline.joblib`. Metrics và metadata nằm trong `artifacts/results/`. Mốc known-only test của M2 là **88,93% accuracy** và **0,8883 Macro-F1**, đánh giá riêng với `--mode eval-test`. Trên known validation, baseline nhầm 350/3.000 mẫu, gồm các cặp như `change_user_name → user_name` và `insurance → insurance_change`.

Khi đọc `predict_proba`, cột thứ `i` tương ứng với `class_ids[i]` từ `pipeline.named_steps["classifier"].classes_`. Ánh xạ ID gốc sang tên intent bằng `load_clinc150()["metadata"]["label_id_to_name"]`. Với NPZ, dùng `numpy.load(path, allow_pickle=False)`.

### DistilBERT

Cài dependencies deep learning theo [hướng dẫn CPU/CUDA](docs/distilbert.md#deep-learning-setup). Khi cần huấn luyện hoặc xuất lại validation, dùng [config DistilBERT](configs/distilbert.yaml) và các lệnh sau.

```bash
python -m src.train_transformer --config configs/distilbert.yaml
python -m src.train_transformer --mode export --model-dir artifacts/models/distilbert --split validation --results-dir artifacts/results
```

Checkpoint M4 được chọn theo known Macro-F1 trên validation. Bản tốt nhất là `checkpoint-4690` ở epoch 5, đạt **96,20% accuracy** và **0,9618 Macro-F1** trên 3.000 mẫu known validation. Hướng dẫn DistilBERT có thêm cách nạp model, format export và hợp đồng bàn giao. [Chi tiết handoff M4](docs/distilbert.md#model-handoff)

## Đánh giá OOD

M3 dùng chung evaluator cho hai classifier. MSP, normalized entropy và probability margin đều sử dụng quy ước **điểm càng cao càng nghiêng về OOD**. Detector từ chối khi `score >= threshold`. Mỗi ngưỡng tối đa hóa OOD F1 trên validation. Nếu hòa, ưu tiên tỷ lệ từ chối nhầm known thấp hơn, sau đó ưu tiên ngưỡng cao hơn. Temperature scaling là biến thể riêng của DistilBERT MSP. [Config OOD](configs/ood.yaml)

### Xác minh và fit trên validation

Chỉ dùng khi cần tái lập M3. Đặt checkpoint đúng thư mục model và giữ CSV, NPZ, metadata cùng lượt export. CSV và NPZ phải khớp thứ tự mẫu và thứ tự lớp. NPZ chứa `sample_ids`, `class_ids` và `probabilities`. Với DistilBERT, giữ thêm `logits` gốc. Evaluator đối chiếu SHA-256 checkpoint, fingerprint split, văn bản và nhãn gốc. [Hướng dẫn handoff và calibration M3-C](docs/distilbert_ood.md)

```bash
python -m src.evaluate_ood --model baseline --mode verify
python -m src.evaluate_ood --model baseline --mode fit
python -m src.evaluate_ood --model distilbert --mode verify
python -m src.evaluate_ood --model distilbert --mode fit --temperature-scaling
```

Chạy `fit` của từng model sau khi `verify` tương ứng thành công. Lệnh `fit` ghi frozen config, metrics validation, dự đoán và threshold sweep dưới `artifacts/results/`.

### Test với cấu hình đã khóa

Dùng đủ 5.500 mẫu CSV/NPZ test từ checkpoint đã khóa. Baseline cần metadata có bản ghi export test. DistilBERT cần CSV/NPZ từ handoff đáng tin cậy cùng checkpoint. Việc kiểm tra hash checkpoint và schema giúp xác minh đầu vào, còn nguồn phát sinh NPZ DistilBERT dựa trên handoff. [Hướng dẫn xuất test DistilBERT](docs/distilbert_ood.md#full-test-after-freezing)

Nếu thiếu export baseline, đối chiếu SHA-256 của checkpoint với frozen config, rồi chạy lệnh sau trong `.venv` với scikit-learn `1.10.0`. Lệnh ghi bản ghi test vào metadata baseline.

```bash
python -m src.train_baseline --mode export --split test --confirm-test-frozen
```

Ví dụ PowerShell dưới đây đọc các artifact sẵn có và ghi kết quả vào thư mục tạm riêng. Dùng metadata export baseline riêng nếu có. Nếu export cập nhật bản ghi test trong metadata gốc, dùng file đó.

```powershell
$r = 'artifacts/results'
$out = Join-Path $env:TEMP ('intent-ood-' + [guid]::NewGuid())
$baselineMetadata = "$r/baseline_test_export_metadata.json"
if (!(Test-Path -LiteralPath $baselineMetadata)) {
    $baselineMetadata = "$r/baseline_metadata.json"
}
python -m src.evaluate_ood --model baseline --mode evaluate --confirm-test-frozen --metadata $baselineMetadata --frozen-config "$r/baseline_ood_config.json" --output-dir $out
python -m src.evaluate_ood --model distilbert --mode evaluate --confirm-test-frozen --frozen-config "$r/distilbert_ood_config.json" --output-dir $out
```

Các lệnh này chấm ngưỡng và temperature đã lưu. Hai file kết quả mỗi model có tên `{model}_ood_test_metrics.json` và `{model}_ood_test_predictions.csv`. Khi đã có CLINC150 trong cache, có thể bật `HF_HUB_OFFLINE=1` cho phiên chạy.

## Kết quả cuối và bàn giao

| Cấu hình | OOD F1 test | Routing accuracy | Known bị từ chối nhầm |
| --- | ---: | ---: | ---: |
| B-MSP, baseline | 0,4470 | 78,00% | 2,18% |
| **D-Entropy, cấu hình chính** | **0,6939** | **88,15%** | **1,24%** |
| D-Margin, đối chiếu | 0,7227 | 88,89% | 3,47% |

D-Entropy được chọn trên validation. D-Margin bắt thêm 93 mẫu OOD trên test và từ chối nhầm thêm 100 mẫu known. M6 dùng D-Entropy với xác suất gốc, calibration `none` và ngưỡng `0.37370958303789187`. Việc tích hợp inference/demo thuộc M6. [Phân tích lỗi, calibration, giới hạn và biểu đồ](docs/final_evaluation.md)

Tạo lại bảng 9 cấu hình và các hình từ JSON M3 đã lưu bằng `python -m src.final_evaluation`. [Bảng kết quả M5](artifacts/results/final_comparison.csv)

## Demo inference (M6)

Chạy cả B-MSP và D-Entropy từ thư mục gốc bằng **cùng một `.venv` Python 3.13**. Kích hoạt môi trường theo mục cài đặt, rồi cài dependencies vào chính môi trường đó. Các lệnh sau dùng cho CPU. Nếu dùng CUDA, chọn bản PyTorch theo [hướng dẫn CPU/CUDA](docs/distilbert.md#deep-learning-setup).

```powershell
python -m pip install -r requirements.txt
python -m pip install -r requirements-deep.txt
python -m pip check
```

| Model | Artifact cần có |
| --- | --- |
| B-MSP | `artifacts/models/baseline.joblib`, `artifacts/results/baseline_ood_config.json` và `artifacts/models/distilbert/label_mapping.json` |
| D-Entropy (mặc định) | `artifacts/results/distilbert_ood_config.json` và thư mục `artifacts/models/distilbert/` chứa weights, config, tokenizer và label mapping |

Baseline dùng chung tên intent từ handoff M4. Cả hai model dùng checkpoint local và frozen config đã bàn giao. Khi chạy offline, có thể bật `HF_HUB_OFFLINE=1`. Demo dùng trực tiếp các artifact trên, không cần huấn luyện lại, tải CLINC150 hay chạy lại official evaluation. Các file `*_ood_full_matrix_metrics.json` là snapshot M3 dùng cho M5.

```powershell
python -m src.predict --model baseline --text "What is my account balance?"
python -m src.predict --model distilbert --text "Set an alarm for 7 AM."
python -m src.predict --model distilbert
```

Khi bỏ `--text`, nhập mỗi dòng một truy vấn và bấm Ctrl+C hoặc gửi EOF để thoát. Output JSON có `intent` (quyết định cuối), `top_intent` và `confidence` (dự đoán top-1), cùng `ood_score`, `threshold` và `is_ood`. Khi `ood_score >= threshold`, `intent` là `oos` và vẫn giữ thông tin top-1.

Chạy bộ kiểm thử inference offline với `python -m pytest -q tests/test_predict.py`.

## Cấu trúc dự án

| Thư mục | Nội dung |
| --- | --- |
| `configs/` | Cấu hình classifier và OOD |
| `data/`, `notebooks/` | Dữ liệu local, tài liệu dataset và EDA |
| `src/`, `tests/` | Data loader, huấn luyện, đánh giá và kiểm thử |
| `artifacts/results/`, `artifacts/figures/` | Metrics, dự đoán local và hình kết quả |
| `docs/` | Hướng dẫn handoff và phân tích thí nghiệm |

Git bỏ qua checkpoint trong `artifacts/models/`, dataset local và các file CSV/NPZ dự đoán từng mẫu. Bảng tổng hợp, frozen config và hình nhỏ dùng cho báo cáo có thể lưu trong repo.
