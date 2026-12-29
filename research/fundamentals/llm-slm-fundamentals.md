# LLM & SLM Fundamentals

> **Ngày 1–2** · Hạng mục: LLM & SLM Fundamentals
> Trạng thái: 🟢 Đã viết · 🟡 Khung — cần tìm hiểu

---

## 1. Kiến trúc Transformer

### 1.1. Bối cảnh ra đời 🟢

Trước Transformer, các kiến trúc như **RNN/LSTM** xử lý chuỗi **tuần tự** — token sau phải đợi token trước xử lý xong. Điều này dẫn tới hai hạn chế:

- **Chậm:** không tận dụng được khả năng tính toán song song của GPU khi huấn luyện.
- **Khó ghi nhớ quan hệ xa:** với câu dài, thông tin ở đầu câu dễ bị "quên" khi tới cuối câu.

Năm 2017, bài báo *Attention Is All You Need* (Vaswani et al.) giới thiệu **Transformer** — bỏ hoàn toàn cơ chế tuần tự, chỉ dựa vào **attention**, nhờ đó xử lý toàn bộ chuỗi song song.

### 1.2. Transformer là gì? 🟢

Transformer là một kiến trúc mạng nơ-ron trong lĩnh vực **Deep Learning**, sử dụng cơ chế **self-attention** để mô hình hoá mối quan hệ giữa các phần tử (token) trong dữ liệu đầu vào.

### 1.3. Encoder và Decoder 🟢

Transformer gốc gồm hai khối:

- **Encoder:** đọc toàn bộ chuỗi đầu vào (source) và tạo ra **một vector ngữ cảnh cho mỗi token** — các vector này là "bộ nhớ" để decoder tra cứu.
- **Decoder:** nhận đầu ra của encoder, kết hợp với chuỗi đã sinh được (target) để **sinh chuỗi đầu ra lần lượt từng token**.

```mermaid
flowchart LR
    A[Văn bản đầu vào] --> B[Tokenization]
    B --> C[Embedding + Positional Encoding]
    C --> D[Encoder]
    D -- vector ngữ cảnh --> E[Decoder]
    F[Các token đã sinh] --> E
    E --> H[Token tiếp theo]
```

### 1.4. Encoder-only, Decoder-only và Encoder–Decoder 🟢

| Kiến trúc | Đặc điểm | Model tiêu biểu | Phù hợp cho |
|---|---|---|---|
| **Encoder-only** | Chỉ dùng Encoder. Mỗi token nhìn được cả hai phía của câu, cho ra vector biểu diễn, không sinh văn bản. | BERT, RoBERTa, DeBERTa, BGE | Đọc hiểu: phân loại văn bản, trích xuất thông tin, tìm kiếm ngữ nghĩa. |
| **Decoder-only** | Chỉ dùng Decoder. Mỗi token chỉ nhìn các token phía trước, sinh lần lượt từng token tiếp theo. | GPT, Qwen, Gemini | Sinh văn bản: chatbot, viết/tóm tắt, lập trình, suy luận, xuất dữ liệu có cấu trúc (JSON). |
| **Encoder–Decoder** | Kiến trúc Transformer gốc: Encoder đọc toàn bộ đầu vào, Decoder sinh đầu ra dựa trên kết quả đó. | T5, BART, Whisper | Biến đổi chuỗi sang chuỗi (Seq2Seq): dịch máy, tóm tắt, chuyển giọng nói thành văn bản. |

> Phần lớn LLM/SLM hiện nay là **Decoder-only**, nên Teacher và Student của dự án nhiều khả năng cũng thuộc loại này.

## 2. Tokenizer 🟢

**Tokenization** là bước tách văn bản thành các **token** và ánh xạ mỗi token thành một ID.

Ví dụ đơn giản: `"pickleball là gì ?"` → `["pickleball", "là", "gì", "?"]`.

> Thực tế tokenizer thường tách theo **subword**, nên "pickleball" có thể bị chia thành nhiều token nhỏ hơn.

## 3. Embedding 🟢

**Embedding** chuyển mỗi token thành một **vector số** biểu diễn ý nghĩa của nó.

Vì self-attention tự bản thân không phân biệt thứ tự, mô hình bổ sung **Positional Encoding** để mỗi vector mang thêm thông tin **vị trí** của token trong chuỗi.

## 4. Attention 🟢

**Self-attention** cho phép mỗi token "nhìn" qua các token khác trong chuỗi để đánh giá mức độ liên quan, từ đó cập nhật vector biểu diễn của chính nó theo đúng ngữ cảnh.

**Ví dụ:** *"Anh Minh đi đánh pickleball vì thấy **nó** rất vui."*
Khi xử lý từ **"nó"**, mô hình cần xác định "nó" ám chỉ *anh Minh* hay *pickleball*. Self-attention giúp "nó" chú ý mạnh hơn tới token liên quan (*pickleball*), nên vector của "nó" mang đúng ý nghĩa trong câu.

Mỗi token được chiếu thành 3 vector:

| Vector | Vai trò | Hiểu nôm na |
|---|---|---|
| **Query (Q)** | Thông tin token đang tìm kiếm | "Tôi đang cần gì?" |
| **Key (K)** | Đặc điểm để token khác đối chiếu | "Tôi có gì để so khớp?" |
| **Value (V)** | Nội dung thông tin token cung cấp | "Nếu được chọn, tôi đóng góp gì?" |

Q của một token được so với K của các token khác để ra **mức độ liên quan**, rồi dùng mức độ đó để tổng hợp các V.

## 5. Context Window 🟡

- Định nghĩa: 
- Ảnh hưởng:

## 6. Parameters 🟡

- Định nghĩa:
- Ý nghĩa của "1B", "7B"…:
- LLM khác SLM ở điểm nào:

## 7. Inference 🟡

- Định nghĩa:
- Mô hình sinh văn bản như thế nào:

## 8. Pre-training vs Fine-tuning vs Knowledge Distillation 🟡

| | Pre-training | Fine-tuning | Knowledge Distillation |
|---|---|---|---|
| Mục tiêu | | | |
| Dữ liệu | | | |
| Kết quả | | | |

## 9. Tài liệu tham khảo

- Vaswani et al., 2017 — *Attention Is All You Need*
