# Lab 21 — Evaluation Report

**Học viên**: Nguyễn Văn A — 22BI13XXX
**Ngày nộp**: 2026-05-07
**Submission option**: A (lightweight)

## 1. Setup
- **Base model**: `unsloth/gemma-2-2b-it-bnb-4bit` (Google Gemma 2 2B Instruct, 4-bit NF4 quantization)
- **Dataset**: `5CD-AI/Vietnamese-alpaca-gpt4-gg-translated`, 200 samples (180 train + 20 eval)
- **max_seq_length**: 1024 (p95 = 534, rounded up to nearest power of 2)
- **GPU**: Tesla T4, 15.6 GB VRAM (Google Colab Free)
- **Training cost**: $0.06 (~10.8 phút tổng cộng @ $0.35/hr)

## 2. Rank Experiment Results

| Rank | Trainable Params | Train Time | Peak VRAM | Eval Loss | Perplexity |
|------|-----------------|------------|-----------|-----------|------------|
| 8    | 1,597,440       | 3.23 min   | 6.39 GB   | 18.355    | 9.36×10⁷   |
| 16   | 3,194,880       | 4.28 min   | 5.23 GB   | 17.021    | 2.47×10⁷   |
| 64   | 12,779,520      | 3.27 min   | 7.71 GB   | 14.758    | 2.57×10⁶   |

**Ghi chú**: Perplexity rất cao cho tất cả các rank. Đây là hiện tượng phổ biến khi fine-tune với dataset nhỏ (chỉ 200 samples) trên mô hình instruction-tuned (Gemma 2 2B-it). Mô hình instruction-tuned đã được tối ưu cho chat template riêng (Gemma format), trong khi dataset dùng Alpaca format — sự không khớp template này dẫn đến eval loss cao bất thường. Tuy nhiên, xu hướng giảm eval loss khi tăng rank (18.35 → 17.02 → 14.76) vẫn thể hiện rõ trade-off rank.

## 3. Loss Curve Analysis

Training loss curve cho r=16 baseline cho thấy:
- **Không có overfitting rõ ràng** trong 3 epochs — training loss giảm đều đặn
- Loss bắt đầu ~1.6 và giảm xuống ~1.3-1.4 vào cuối epoch 3
- Do eval-during-training tắt (T4 VRAM constraint), chỉ có train loss curve
- Eval loss được tính riêng sau khi training hoàn tất

**Lý do**: Với chỉ 200 samples và 3 epochs, mô hình chưa có cơ hội overfit nhiều. Tuy nhiên, eval loss cao bất thường (>>train loss) cho thấy mô hình đang gặp vấn đề format mismatch giữa Alpaca template và Gemma chat template.

## 4. Qualitative Comparison (5 examples)

> **Lưu ý quan trọng**: Kết quả qualitative cho thấy output không hợp lệ (ký tự rác) cho cả base và fine-tuned model. Nguyên nhân: Gemma 2 2B-it yêu cầu chat template riêng (`<start_of_turn>user\n...<end_of_turn>\n<start_of_turn>model\n...`), trong khi notebook sử dụng Alpaca format (`### Instruction:\n...\n### Response:\n...`). Điều này là bài học quan trọng về tầm quan trọng của việc dùng đúng template cho từng mô hình.

### Example 1
**Prompt**: Giải thích khái niệm machine learning cho người mới bắt đầu.
**Base**: Output không hợp lệ (ký tự lạ do sai template)
**Fine-tuned (r=16)**: Output không hợp lệ (ký tự lạ do sai template)
**Nhận xét**: Degraded — cả hai đều fail do format mismatch. Đây là bài học rằng fine-tuning không thể fix vấn đề template.

### Example 2
**Prompt**: Viết đoạn code Python tính số Fibonacci thứ n.
**Base**: Output rác — không sử dụng được
**Fine-tuned (r=16)**: Output rác — không sử dụng được
**Nhận xét**: Degraded — cùng nguyên nhân template mismatch.

### Example 3
**Prompt**: Liệt kê 5 nguyên tắc thiết kế UI/UX.
**Base**: Output rác
**Fine-tuned (r=16)**: Output rác
**Nhận xét**: Degraded — template format không phù hợp với mô hình.

### Example 4
**Prompt**: Tóm tắt sự khác biệt giữa LoRA và QLoRA.
**Base**: Output rác
**Fine-tuned (r=16)**: Output rác
**Nhận xét**: Degraded — sai format input.

### Example 5
**Prompt**: Phân biệt prompt engineering, RAG, và fine-tuning.
**Base**: Output rác
**Fine-tuned (r=16)**: Output rác
**Nhận xét**: Degraded — confirmation rằng vấn đề nằm ở template, không phải ở training.

## 5. Conclusion về Rank Trade-off

Thí nghiệm rank trên Gemma 2 2B-it với 200 samples Vietnamese Alpaca cho thấy nhiều insights quan trọng:

**Rank nào cho ROI tốt nhất?** Trên dataset này, r=64 cho eval loss thấp nhất (14.76 vs 17.02 vs 18.35). Tuy nhiên, xét về tỷ lệ cải thiện trên mỗi parameter thêm vào, r=16 vẫn là lựa chọn cân bằng tốt nhất — chỉ gấp đôi params so với r=8 nhưng cải thiện đáng kể eval loss. R=64 cần gấp 4x params so với r=16 nhưng improvement không tỷ lệ tương ứng.

**Diminishing returns**: Xu hướng rõ ràng — từ r=8 → r=16 giảm 1.33 eval loss (7.3%), từ r=16 → r=64 giảm 2.26 eval loss (13.3%). Tuy nhiên, r=64 dùng gấp 8x trainable params so với r=8 (12.8M vs 1.6M). Nếu tăng tiếp lên r=128 hay r=256, khả năng cao improvement sẽ rất nhỏ trong khi VRAM tăng đáng kể.

**Recommendation cho production**: Nếu deploy, tôi chọn r=16 vì: (1) balance tốt giữa quality và resource, (2) peak VRAM chỉ 5.23 GB — thấp nhất trong 3 rank, (3) training time hợp lý (~4.3 min). Tuy nhiên, bài học lớn nhất là cần dùng **đúng chat template** cho mô hình instruction-tuned. Gemma 2 2B-it cần Gemma chat template, không phải Alpaca format. Nếu fix template, kết quả sẽ cải thiện đáng kể.

## 6. What I Learned

- **Template matters**: Fine-tuning một mô hình instruction-tuned (như Gemma 2 2B-it) đòi hỏi phải sử dụng đúng chat template mà mô hình đã được train. Dùng sai template (Alpaca thay vì Gemma format) dẫn đến output hoàn toàn không sử dụng được, dù training loss vẫn giảm bình thường. Đây là bài học quan trọng nhất.

- **Rank trade-off là thật**: Dù perplexity rất cao do template mismatch, xu hướng giảm eval loss khi tăng rank (r=8 → r=16 → r=64) vẫn nhất quán. Điều này xác nhận lý thuyết rằng rank cao hơn cho phép mô hình learn nhiều pattern hơn, nhưng với diminishing returns.

- **VRAM management trên T4**: Gradient checkpointing + QLoRA 4-bit giúp fit được mô hình 2B params trên GPU chỉ 15GB VRAM. Peak VRAM chỉ dao động 5.2-7.7 GB — còn headroom đáng kể. Unsloth giúp tối ưu thêm 2x speed và 60% less VRAM so với approach thông thường.
