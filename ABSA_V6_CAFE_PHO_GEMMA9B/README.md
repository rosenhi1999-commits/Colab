# ABSA V6 — CafeBERT, PhoBERT, Gemma dưới 9B

Mở notebooks/ABSA_V6_CAFE_PHO_GEMMA_UNDER9B.ipynb, chọn T4. Dùng runtime khác với V5/GemmaCafe đang chạy, hoặc đợi các lượt đó xong. Notebook hiện toàn bộ code qua writefile, không nhúng base64.

Dữ liệu mặc định: /content/drive/MyDrive/ABSA_nhom3/data. Cần đủ train.csv, test_blind.csv, score_absa.py. Folder mới: /content/drive/MyDrive/ABSA_V6_CAFE_PHO_GEMMA9B. Notebook không sửa/xóa source hoặc checkpoint của hai bản cũ. Ba file được copy vào folder mới. Train/validation/OOF chỉ dùng train; test được suy luận sau khi đã khóa ensemble. Cuối cùng tự xuất 22 cột, kiểm tra bằng score_absa.py và tải submission.csv. Không cần submission_demo.csv.

Đã đọc hai bản thực tế trong Drive: GEMMA40_CAFEBERT_UNDER9B_T4.ipynb (CafeBERT selection cao nhất trong log đã đọc: 0,9050) và Copy of V5_READABLE_NEW_ACCOUNT.ipynb (PhoBERT selection khoảng 0,8699, có lỗi lưu do đầy ổ). Đây là điểm chọn epoch, không phải public F1. Source/reference và hash được ghi trong review/source_review.json. Gemma tham khảo attentive pooling của source trước, không sử dụng bất cứ khẳng định điểm công khai nào trong comment làm kết quả của V6.

Thay đổi cụ thể:

- Chuẩn hóa NFC/HTML định dạng, URL và vài viết tắt rõ nghĩa; phủ định k theo từ đứng sau, giữ k sau số tiền. Giữ số, đơn vị giá, dấu câu, emoji và marker ẩn danh. Không thay bình thường/tạm được thành nhãn chê bằng luật.
- PhoBERT có tách từ underthesea riêng, CafeBERT/Gemma không đưa chuỗi có dấu gạch dưới vào tokenizer. Prompt Gemma ngắn hơn để giảm phần token cố định. Crop đầu/đuôi khi vượt context, báo số mẫu bị cắt.
- Trộn bốn hidden layers đã chuẩn hóa, 7 attention queries riêng cho khía cạnh, global mean và CLS/last anchor. Head luôn FP32, mask đúng review/padding. Multi-sample dropout, consistency và ràng buộc xác suất khen/chê không vượt mention. Mixed khen+chê vẫn được phép.
- Label loss có trọng số vừa phải, nhóm review trùng sau chuẩn hóa không qua fold và không bị lặp trọng số quá mức. Length bucketing và padding bội 8, gradient accumulation, clipping, cosine/warmup, layer LR decay.
- 3 outer folds mặc định, mỗi outer train có inner selection riêng để chọn epoch; outer heldout không chọn epoch. Sau CV, refit từng model trên toàn bộ train bằng median epoch. Có thể đặt 5 fold trước lần chạy đầu, cần nhiều thời gian hơn. Mỗi model phải train nhiều lần, không hứa xong một đêm hay trong một session miễn phí.
- Tỷ trọng không âm tổng bằng 1 cho từng nhãn được học từ OOF, regularization về nhóm khen/chê, nhãn ít mẫu co mạnh hơn. Ngưỡng cũng co về nhóm. Báo cả single-model OOF và cross-fitted blender; lưu ensemble_weights.csv để xem đúng tỷ trọng học được. Không đặt sẵn 50/30/20 hoặc sửa theo điểm test.

| Model thực dùng, tính cả head/LoRA | Tham số |
|---|---:|
| CafeBERT aspect head | 559.771.033 |
| PhoBERT-large aspect head | 369.043.865 |
| Gemma giữ 40 tầng + LoRA r32 + aspect head | 8.951.446.425 |

Gemma gốc 42 tầng có 9.241.705.984 tham số ở backbone và vượt giới hạn. Chỉ khởi tạo tầng 0..39 trước nạp trọng số của nguồn unsloth/gemma-2-9b-it-bnb-4bit, SHA cố định. Không dùng model gốc 42 tầng để train/infer. Đây là biến thể rút gọn, có thể giảm chất lượng; phải fine-tune và đo lại. Quantization không làm giảm số tham số. Runtime đếm trọng số logic của Params4bit, kiểm tra đúng count và max 9.000.000.000 trước forward.

Môi trường ABSA là venv không dùng system-site-packages, tái sử dụng Torch/CUDA của runtime bằng liên kết file. Pip dry-run chặn cài/thay GPU distributions; chỉ cài dependency khác trong venv và pip check. Không nâng Hub để khớp Gradio/Diffusers của Colab. Google Drive mount/download do Python gốc thực hiện. Preflight thử optimizer CUDA và NF4, mỗi model thử micro-batch dài nhất với backward/optimizer thật rồi khôi phục weights/RNG. Chưa có GPU đầy đủ tại môi trường viết code để xác nhận VRAM/time; check thực sinh khi người dùng chạy T4.

Để tránh lỗi đầy Drive như V5: full optimizer checkpoints chỉ ở đĩa local /content; Drive giữ một best stage. Sau khi OOF và hash commit, CV weights của V6 được bỏ, giữ log/predictions/selected epochs. Final weights của ba model được giữ để nộp. Commit mới hoàn tất trước khi slot cũ được bỏ; ghi lỗi giữ bản commit trước. Nếu VM mất, load best từ Drive và reset optimizer; ghi rõ resume_kind, không tuyên bố exact resume trong trường hợp này. Cần đĩa local và Drive còn dung lượng; không thể khắc phục quota hết bằng code.

Có thể chia hai T4 cùng project Drive đã chuẩn bị: A chạy MODELS_TO_RUN=['cafebert','phobert'], B chạy ['gemma']. Không cùng ghi một model; source/config phải giống nhau. Chạy calibration/inference sau khi cả ba model full-train hoàn tất. Không nạp checkpoint cũ vào fold để làm điểm OOF cao giả do nhãn đã lọt vào train.

Nộp toàn bộ folder mới, gồm data, src, scripts, config, requirements, runs/main, submissions và 3 notebook giáo viên. Cần cả LoRA/backbone và head.safetensors. Notebook 01 retrain vào folder khác; 02 inference; 03 recompute không cache rồi đối chiếu 21 nhãn theo ID. Gemma pretrained tải lại theo SHA lần đầu; không cần folder fine-tune cũ. teacher_oof_report chấm bằng code thầy nhưng chỉ trên train-derived OOF. --kiem-tra submission chỉ kiểm tra định dạng/ID, không cho F1 test khi không có ground truth.

0,97 chưa được xác nhận. OOF dùng để phát triển, base CV folds có giao nhau; cross-fitting blender giảm direct label reuse ở meta level nhưng không tạo nested evaluation độc lập của cả pipeline. Full-train refit có thể làm thay đổi phân phối xác suất so với fold models. Chỉ điểm chấm thực tế mới xác nhận public/private F1. Source ZIP không kèm dữ liệu gốc, trọng số mới, cache hay nhãn từ API.
