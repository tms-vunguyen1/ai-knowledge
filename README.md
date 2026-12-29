# AI Knowledge — R&D Knowledge Distillation (LLM → SLM)

Kho lưu trữ tài liệu, thực nghiệm và mã nguồn cho chương trình R&D 30 ngày: chưng cất tri thức (Knowledge Distillation) từ một Teacher LLM sang Student SLM, tối ưu và triển khai mô hình chạy offline trên CPU.

## Mục tiêu

- Nắm vững nền tảng LLM/SLM và các phương pháp Knowledge Distillation (Data-level, Logit-level, Feature-level).
- Xây dựng pipeline end-to-end: chuẩn bị dữ liệu → sinh dữ liệu tổng hợp → chưng cất → huấn luyện Student → đánh giá → quantization → triển khai.
- So sánh định lượng Teacher, Student và Baseline về chất lượng, tốc độ inference và tài nguyên.
- Hoàn thiện báo cáo nghiệm thu, source code, model và bộ tài liệu đào tạo nội bộ.

## Cấu trúc thư mục

```
ai-knowledge/
├── roadmap/                    # Kế hoạch R&D
│   └── 30-day-roadmap.md       # Lộ trình 30 ngày: hạng mục, nội dung, deliverables
├── research/                   # Tài liệu nghiên cứu lý thuyết
│   ├── fundamentals/           # Transformer, Tokenizer, Attention, Inference...
│   ├── teacher-student/        # Tiêu chí & so sánh Teacher/Student Model
│   ├── knowledge-distillation/ # Soft Labels, Temperature, KL Divergence, Distillation Loss
│   ├── optimization/           # LoRA, QLoRA, Quantization, tối ưu training/inference
│   └── evaluation/             # Metrics, Golden Test Set, Error Analysis, Ablation
├── experiments/                # Thực nghiệm
│   ├── data-generation/        # Synthetic Data Generation từ Teacher
│   ├── data-distillation/      # Data-level Distillation & huấn luyện Student
│   ├── logit-distillation/     # Logit-level Distillation (KL Divergence)
│   └── benchmarks/             # Benchmark chất lượng, tốc độ, RAM, kích thước model
├── datasets/                   # Dataset chuẩn hóa, synthetic dataset (.jsonl)
├── models/                     # Thông tin/cấu hình model, checkpoint, bản quantized
├── project/                    # Mã nguồn pipeline & inference
│   └── src/
├── docs/                       # Tài liệu tổng hợp
│   ├── architecture.md         # Kiến trúc hệ thống/pipeline
│   └── final-report.md         # Báo cáo nghiệm thu R&D
└── daily-reports/              # Báo cáo hằng ngày
    └── checklist-template.md   # Template báo cáo ngày
```

## Lộ trình tóm tắt

| Ngày  | Hạng mục                                   | Thư mục liên quan                                    |
| ----- | ------------------------------------------ | ---------------------------------------------------- |
| 1–2   | LLM & SLM Fundamentals                     | `research/fundamentals`                              |
| 3–4   | Teacher & Student Model Selection          | `research/teacher-student`, `models`                 |
| 5–6   | Dataset Preparation                        | `datasets`                                           |
| 7     | Baseline & Evaluation Setup                | `research/evaluation`, `experiments/benchmarks`      |
| 8–10  | Synthetic Data Generation                  | `experiments/data-generation`, `datasets`            |
| 11–13 | Knowledge Distillation Fundamentals        | `research/knowledge-distillation`                    |
| 14–16 | Data-level Distillation & Student Training | `experiments/data-distillation`                      |
| 17–18 | Logit-level Distillation                   | `experiments/logit-distillation`                     |
| 19–20 | Training Optimization                      | `research/optimization`                              |
| 21–22 | Model Evaluation & Error Analysis          | `research/evaluation`, `experiments/benchmarks`      |
| 23–24 | Ablation Study                             | `experiments/benchmarks`                             |
| 25–26 | Quantization & Inference Optimization      | `research/optimization`, `models`                    |
| 27–28 | Model Deployment                           | `project`                                            |
| 29–30 | Final Evaluation & R&D Documentation       | `docs`                                               |

Chi tiết nội dung và deliverables từng giai đoạn: [roadmap/30-day-roadmap.md](roadmap/30-day-roadmap.md).

## Quy trình làm việc

1. Xem hạng mục của ngày trong [roadmap](roadmap/30-day-roadmap.md).
2. Ghi tài liệu lý thuyết vào `research/<chủ-đề>/`.
3. Lưu code, cấu hình và kết quả thực nghiệm vào `experiments/<thực-nghiệm>/`; dữ liệu vào `datasets/`, model vào `models/`.
4. Cuối ngày, copy [daily-reports/checklist-template.md](daily-reports/checklist-template.md) thành báo cáo mới trong `daily-reports/` và điền đầy đủ, đánh dấu trạng thái **PASS / PARTIAL / BLOCKED**.
5. Cập nhật `docs/architecture.md` khi pipeline thay đổi; tổng hợp kết quả cuối cùng vào `docs/final-report.md`.

## Trạng thái

Dự án đang ở giai đoạn khởi tạo: roadmap và template báo cáo đã có; các thư mục `research/`, `experiments/`, `datasets/`, `models/`, `project/` và tài liệu trong `docs/` chưa có nội dung.
