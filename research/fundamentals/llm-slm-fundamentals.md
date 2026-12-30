# LLM & SLM Fundamentals

> **Ngày 1–2** · Hạng mục: LLM & SLM Fundamentals
> Trạng thái: 🟢 Đã viết · 🟡 Khung — cần tìm hiểu
>
> Ví dụ xuyên suốt: dịch **"Tôi thích mèo" → "I like cats"**.

---

## 1. Tổng quan Transformer 🟢

### 1.1. Bối cảnh ra đời

Trước Transformer, các kiến trúc như **RNN/LSTM** xử lý chuỗi **tuần tự**: token sau phải đợi token trước xử lý xong. Điều này dẫn tới hai hạn chế:

- **Chậm:** không tận dụng được khả năng tính toán song song của GPU khi huấn luyện.
- **Khó ghi nhớ quan hệ xa:** với câu dài, thông tin ở đầu câu dễ bị "quên" khi tới cuối câu.

Năm 2017, bài báo *Attention Is All You Need* (Vaswani et al.) giới thiệu **Transformer**. Kiến trúc này bỏ hoàn toàn cơ chế tuần tự, chỉ dựa vào **attention**, nhờ đó xử lý toàn bộ chuỗi song song.

### 1.2. Transformer là gì?

Transformer là một kiến trúc mạng nơ-ron trong lĩnh vực **Deep Learning**, sử dụng cơ chế **self-attention** để mô hình hoá mối quan hệ giữa các phần tử (token) trong dữ liệu đầu vào.

### 1.3. Cấu trúc tổng thể

Transformer gốc gồm hai khối:

- **Encoder:** đọc toàn bộ chuỗi đầu vào (source) và tạo ra **một vector ngữ cảnh cho mỗi token**. Các vector này là "bộ nhớ" để decoder tra cứu.
- **Decoder:** dựa vào đầu ra của encoder và các token đã sinh (target) để **sinh chuỗi đầu ra lần lượt từng token**.

**Ví dụ:** Encoder đọc câu "Tôi thích mèo". Decoder lần lượt sinh "I" → "like" → "cats".

```
══ ENCODER ══════════════════════════════════════════════
"Tôi thích mèo"
  ▼
[Tokenizer]               chữ → ID                ("mèo" → 3)
  ▼
[Input Embedding]         ID → vector mang nghĩa
  ⊕
[Positional Encoding]     thêm thông tin vị trí   ("mèo" đứng thứ 3)
  ▼
┌─ Lặp N lớp (bài gốc: N = 6) ─────────────────────────
│ [Multi-Head Self-Attention]   nhiều "góc nhìn" song song
│ [Add & Norm]
│ [Feed-Forward]                xử lý riêng từng token
│ [Add & Norm]
└───────────────────────────────────────────────────────
  ▼
Encoder output  (một vector ngữ cảnh cho mỗi token) ──┐
                                                      │
══ DECODER ═══════════════════════════════════════════│══
"<bắt đầu> I like"        (các token đã sinh)         │
  ▼                                                   │
[Tokenizer → Output Embedding]                        │
  ⊕                                                   │
[Positional Encoding]                                 │
  ▼                                                   │
┌─ Lặp N lớp ─────────────────────────────────────────│──
│ [Masked Multi-Head Self-Attention]  (che tương lai) │
│ [Add & Norm]                                        │
│ [Multi-Head Cross-Attention]  ◄─────────────────────┘
│ [Add & Norm]
│ [Feed-Forward]
│ [Add & Norm]
└───────────────────────────────────────────────────────
  ▼
[Linear]                  vector → điểm (logits) cho mọi token trong từ điển
  ▼
[Softmax]                 điểm → xác suất         ("cats" cao nhất)
  ▼
Chọn "cats" → nối vào chuỗi đã sinh → lặp lại đến khi gặp <kết thúc>
```

Các mục 2–5 giải thích từng khối trong sơ đồ theo đúng thứ tự dữ liệu đi qua.

## 2. Tiền xử lý đầu vào 🟢

### 2.1. Tokenizer

**Khái niệm:** Tokenizer tách văn bản thành các **token**, là đơn vị nhỏ nhất mà mô hình xử lý. Mỗi token được tra trong từ điển (vocabulary) để lấy ra một **ID** là số nguyên. Từ bước này trở đi, mô hình chỉ làm việc với số.

**Ví dụ:** `"Tôi thích mèo"` → `["Tôi", "thích", "mèo"]` → `[1, 2, 3]` *(ID minh hoạ)*.

> Thực tế tokenizer thường tách theo **subword**, nên một từ có thể bị chia thành nhiều token, ví dụ `"pickleball"` → `"pick"`, `"le"`, `"ball"`.

### 2.2. Embedding

**Khái niệm:** Embedding chuyển mỗi ID thành một **vector**, tức một dãy số (bài gốc dùng 512 số). Các vector này được học trong quá trình huấn luyện, sao cho những từ có nghĩa gần nhau thì có vector gần nhau.

**Ví dụ:** vector của "mèo" gần với vector của "chó" (đều là con vật) và xa vector của "ô tô".

### 2.3. Positional Encoding

**Khái niệm:** Attention xử lý mọi token cùng lúc nên tự nó không biết token nào đứng trước, token nào đứng sau. Positional Encoding **cộng (⊕)** thêm vào mỗi embedding một vector đặc trưng cho **vị trí** của token đó.

**Ví dụ:** "Tôi thích mèo" và "Mèo thích tôi" gồm cùng các từ. Nhờ thông tin vị trí, mô hình phân biệt được ai thích ai.

## 3. Attention 🟢

### 3.1. Self-Attention

**Khái niệm:** Self-attention cho phép mỗi token "nhìn" qua các token khác trong chuỗi để đánh giá mức độ liên quan, từ đó cập nhật vector của chính nó theo đúng ngữ cảnh.

**Ví dụ:** *"Anh Minh đi đánh pickleball vì thấy **nó** rất vui."*
Khi xử lý từ **"nó"**, mô hình cần xác định "nó" ám chỉ *anh Minh* hay *pickleball*. Self-attention giúp "nó" chú ý mạnh hơn tới *pickleball*, nên vector của "nó" mang đúng nghĩa trong câu.

Để làm được điều này, mỗi token được chiếu thành 3 vector:

| Vector | Vai trò | Hiểu nôm na |
|---|---|---|
| **Query (Q)** | Thông tin token đang tìm kiếm | "Tôi đang cần gì?" |
| **Key (K)** | Đặc điểm để token khác đối chiếu | "Tôi có gì để so khớp?" |
| **Value (V)** | Nội dung thông tin token cung cấp | "Nếu được chọn, tôi đóng góp gì?" |

Q của một token được so với K của mọi token trong chuỗi (kể cả chính nó) để ra **mức độ liên quan**, rồi dùng mức độ đó để tổng hợp các V.

### 3.2. Multi-Head Attention

**Khái niệm:** Thay vì chạy một attention, mô hình chạy **nhiều attention song song** (mỗi attention gọi là một *head*, bài gốc dùng 8 head). Mỗi head có bộ Q/K/V riêng nên học được một kiểu quan hệ khác nhau. Kết quả các head được ghép lại thành một vector.

**Ví dụ** *(minh hoạ)*: với "Tôi thích mèo", head 1 nối "thích" với "Tôi" (*ai thích?*), head 2 nối "thích" với "mèo" (*thích gì?*).

> Thực tế mô hình tự học mỗi head chú ý vào đâu, không ai gán trước.

### 3.3. Masked Self-Attention (trong Decoder)

**Khái niệm:** Decoder sinh văn bản từ trái sang phải, nên mỗi token **chỉ được nhìn các token phía trước**. Các token phía sau bị che (*mask*), để mô hình không "nhìn trộm đáp án" khi huấn luyện.

**Ví dụ:** khi xử lý "like", decoder thấy `<bắt đầu>` và "I", nhưng không thấy "cats".

### 3.4. Cross-Attention (trong Decoder)

**Khái niệm:** Đây là cầu nối giữa Encoder và Decoder:
- **Q** lấy từ decoder: "để sinh từ tiếp theo, tôi cần thông tin gì?"
- **K, V** lấy từ encoder output: "câu nguồn có những thông tin gì?"

**Ví dụ:** sau khi đã sinh "I like", decoder chú ý mạnh vào "mèo" trong câu nguồn, nhờ đó sinh ra "cats".

## 4. Các khối hỗ trợ trong mỗi lớp 🟢

### 4.1. Add & Norm

**Khái niệm:** Khối này đứng ngay sau mỗi sublayer (attention hoặc feed-forward) và gồm hai bước:
- **Add** (*residual connection*): cộng đầu vào ban đầu vào kết quả của sublayer, để thông tin gốc không bị mất khi đi qua nhiều lớp.
- **Norm** (*Layer Normalization*): đưa các giá trị về cùng một thang đo, giúp huấn luyện ổn định.

**Ví dụ:** sau attention, vector mới của "mèo" = vector cũ của "mèo" + phần ngữ cảnh vừa học được. Nghĩa gốc "mèo" vẫn còn nguyên, chỉ được bổ sung thêm ngữ cảnh.

### 4.2. Feed-Forward

**Khái niệm:** Một mạng nơ-ron nhỏ áp dụng **riêng cho từng token**, mọi token dùng chung một bộ trọng số. Attention *trộn thông tin giữa các token*, còn Feed-Forward *xử lý sâu thêm thông tin bên trong từng token*.

**Ví dụ:** sau attention, vector của "mèo" đã mang ngữ cảnh "là thứ được thích". Feed-Forward tiếp tục biến đổi vector này để làm rõ thêm đặc trưng của nó.

### 4.3. Xếp chồng N lớp

**Khái niệm:** Các sublayer trên gộp lại thành **một lớp**. Encoder và Decoder đều lặp lại lớp đó **N lần** (bài gốc: N = 6). Lớp càng về sau thì hiểu ngữ cảnh càng trừu tượng.

**Ví dụ** *(minh hoạ)*: các lớp đầu nắm quan hệ giữa các từ gần nhau, các lớp sau nắm ý nghĩa của cả câu.

## 5. Đầu ra và quá trình sinh 🟢

### 5.1. Linear

**Khái niệm:** Biến vector cuối cùng của decoder thành **một điểm số (logit) cho mỗi token trong từ điển**. Nếu từ điển có 50.000 token thì sẽ có 50.000 điểm.

### 5.2. Softmax

**Khái niệm:** Biến các điểm số thành **xác suất**: mỗi giá trị nằm trong khoảng 0–1 và tổng của tất cả bằng 1.

**Ví dụ** *(số minh hoạ)*: "cats" 0,85 · "dogs" 0,08 · "milk" 0,03 … → chọn "cats".

### 5.3. Sinh từng token (autoregressive)

**Khái niệm:** Token vừa chọn được **nối vào chuỗi đã sinh**, rồi đưa lại vào decoder để sinh token kế tiếp. Quá trình lặp lại đến khi gặp token `<kết thúc>`.

**Ví dụ:** `<bắt đầu>` → "I" → "I like" → "I like cats" → `<kết thúc>`.

## 6. Các biến thể kiến trúc 🟢

| Kiến trúc | Đặc điểm | Model tiêu biểu | Phù hợp cho |
|---|---|---|---|
| **Encoder-only** | Chỉ dùng Encoder. Mỗi token nhìn được cả hai phía của câu, cho ra vector biểu diễn, không sinh văn bản. | BERT, RoBERTa, DeBERTa, BGE | Đọc hiểu: phân loại văn bản, trích xuất thông tin, tìm kiếm ngữ nghĩa. |
| **Decoder-only** | Chỉ dùng Decoder (bỏ Encoder và Cross-Attention). Mỗi token chỉ nhìn các token phía trước, sinh lần lượt từng token tiếp theo. | GPT, Qwen, Gemini | Sinh văn bản: chatbot, viết/tóm tắt, lập trình, suy luận, xuất dữ liệu có cấu trúc (JSON). |
| **Encoder–Decoder** | Kiến trúc Transformer gốc: Encoder đọc toàn bộ đầu vào, Decoder sinh đầu ra dựa trên kết quả đó. | T5, BART, Whisper | Biến đổi chuỗi sang chuỗi (Seq2Seq): dịch máy, tóm tắt, chuyển giọng nói thành văn bản. |

> Phần lớn LLM/SLM hiện nay là **Decoder-only**, nên Teacher và Student của dự án nhiều khả năng cũng thuộc loại này.

## 7. Context Window 🟡

- Định nghĩa:
- Ảnh hưởng:

## 8. Parameters 🟡

- Định nghĩa:
- Ý nghĩa của "1B", "7B"…:
- LLM khác SLM ở điểm nào:

## 9. Inference 🟡

- Định nghĩa:
- Mô hình sinh văn bản như thế nào: *(liên hệ mục 5.3)*

## 10. Pre-training vs Fine-tuning vs Knowledge Distillation 🟡

| | Pre-training | Fine-tuning | Knowledge Distillation |
|---|---|---|---|
| Mục tiêu | | | |
| Dữ liệu | | | |
| Kết quả | | | |

## 11. Tài liệu tham khảo

- Vaswani et al., 2017 — *Attention Is All You Need*
