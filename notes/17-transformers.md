# 17 Transformer 與自迴歸模型

> 對應講次：Lecture 17「Transformers and Attention」
> 對應作業：HW4 Extra（Transformer 語言模型）

## 學習目標

- 比較序列建模的兩種路線：**潛在狀態**（RNN）vs **直接預測**（卷積 / 注意力）
- 理解時間卷積網路（TCN）與因果卷積的感受野問題
- **以矩陣形式推導自注意力**，理解遮罩、多頭與縮放
- 掌握 Transformer block 的組成與位置編碼
- 分析 Transformer 的計算複雜度與優缺點

---

## 1. 序列建模的兩種路線

### 1.1 潛在狀態（latent state）方法：RNN

$$
h_t = f(h_{t-1}, x_t), \qquad y_t = g(h_t)
$$

- ✅ 原則上可以處理「無限長」的歷史（全部壓縮進 $h_t$）
- ❌ 歷史被壓進固定大小的向量；長距離資訊在實務上很難保留
- ❌ 無法沿時間平行化

### 1.2 直接預測（direct prediction）方法

$$
y_t = f_\theta(x_1, x_2, \dots, x_t)
$$

直接用一個函數看整段歷史。挑戰： $f_\theta$ 的輸入長度可變，需要高效的結構。

- ✅ 可以（在訓練時）**一次平行計算所有時間步**的輸出
- ✅ 從任何過去位置到現在的路徑都很短 → 長距離依賴容易學習
- ❌ 能看的歷史長度受限（上下文長度），且計算可能隨長度增加

---

## 2. 時間卷積網路（TCN）

用**因果卷積**（causal convolution）實作直接預測： $y_t$ 只依賴 $x_{t-k+1}, \dots, x_t$（在左側補 $k-1$ 個 0，不看未來）。

```
層 3:          ●
              /|\
層 2:      ●   ●   ●
          /|\ /|\ /|\
層 1:   ●  ●  ●  ●  ●  ●  ●
輸入:   x₁ x₂ x₃ x₄ x₅ x₆ x₇
```

**問題：感受野（receptive field）增長太慢**。kernel 大小 $k$、 $L$ 層的感受野只有 $L(k-1)+1$——要看 1000 個時間步需要數百層。

**解法**：
- **擴張卷積（dilated convolution）**：第 $l$ 層的 kernel 間隔 $2^l$ 個時間步取樣 → 感受野指數成長（WaveNet）
- 池化 / 下取樣：犧牲解析度
- 但總歸要預先決定「看多遠」，且不同距離的資訊要經過不同層數才能交會

**注意力**提供另一個方案：**每一層都能直接看到所有過去位置**。

---

## 3. 注意力機制

### 3.1 最初的形式

注意力最早用在 seq2seq（Bahdanau et al. 2015）：解碼器的每一步，對編碼器所有隱藏狀態做**加權平均**：

$$
w = \text{softmax}(\text{score}(h_t^{dec}, h_1^{enc}), \dots), \qquad \text{context}_t = \sum_i w_i\thinspace h_i^{enc}
$$

解決了 seq2seq 中「整句塞進一個向量」的瓶頸。

### 3.2 自注意力（Self-Attention）⭐

輸入 $X\in\mathbb{R}^{T\times d}$（ $T$ 個位置，每個位置一個 $d$ 維向量）。三個線性投影：

$$
K = XW_K, \quad Q = XW_Q, \quad V = XW_V, \qquad W_K, W_Q, W_V\in\mathbb{R}^{d\times d}
$$

**自注意力運算**：

$$
\text{SelfAttention}(X) = \text{softmax}\left(\frac{QK^\top}{\sqrt{d}}\right)V
$$

- $QK^\top\in\mathbb{R}^{T\times T}$：位置 $i$ 對位置 $j$ 的「相關分數」
- softmax **逐列**作用：每一列（每個 query 位置）得到一組總和為 1 的權重
- 再乘上 $V$：每個位置的輸出是所有位置 value 的加權平均

**性質**：
1. **置換等變（permutation equivariant）**：打亂輸入順序，輸出也只是被同樣打亂——自注意力本身**不知道位置**
2. 每個位置都能「一步」直接連到任何其他位置
3. 所有運算都是矩陣乘法 → 非常適合 GPU

### 3.3 為什麼除以 $\sqrt{d}$？

若 $q, k$ 的各分量獨立、均值 0、變異數 1，則

$$
\text{Var}(q^\top k) = \sum_{l=1}^d \text{Var}(q_l k_l) = d
$$

除以 $\sqrt{d}$ 把變異數拉回 1，避免 softmax 的輸入過大而飽和（梯度趨近 0）。

### 3.4 因果遮罩（Causal Mask）

自迴歸預測時，位置 $t$ 不能看到 $t' \gt  t$ 的資訊。在 softmax 前加上遮罩：

$$
M_{ij} = \begin{cases} 0 & j\le i\cr -\infty & j \gt  i\end{cases}, \qquad
\text{softmax}\left(\frac{QK^\top}{\sqrt{d}} + M\right)V
$$

$-\infty$ 經過 exp 變成 0，未來位置的權重為 0。

> ⚠️ 數學上雖然只用到下三角，實作上仍然**計算完整的 $T\times T$ 矩陣**再遮罩——因為規則的矩陣乘法比不規則的三角計算更快。（FlashAttention 之類的 kernel 會跳過整塊都被遮罩的區塊。）

### 3.5 多頭注意力（Multi-Head Attention）

把 $d$ 維切成 $h$ 個 head，每個 head 維度 $d/h$，各自做注意力，再串接並投影：

$$
Y = \big[\text{head}_1, \dots, \text{head}_h\big] W_{out}, \qquad
\text{head}_i = \text{softmax}\left(\frac{Q_iK_i^\top}{\sqrt{d/h}} + M\right)V_i
$$

- 不同 head 可以關注不同的關係（語法、共指、相對位置……）
- 總計算量與單頭（ $d$ 維）相近
- 實作：把 $Q$ reshape 成 `(B, T, h, d/h)` 再 transpose 成 `(B, h, T, d/h)`，用**批次矩陣乘法**一次算完所有 head

---

## 4. Transformer Block

### 4.1 結構（課堂採用的 Post-Norm 寫法）

$$
\tilde Z = \text{LayerNorm}\big(X + \text{SelfAttention}(X)\big)
$$
$$
Z = \text{LayerNorm}\big(\tilde Z + \text{ReLU}(\tilde Z W_1)W_2\big)
$$

組成元素：
1. **多頭自注意力**：位置之間交換資訊
2. **殘差連接**：梯度直通（第 8 章）
3. **LayerNorm**：穩定每個位置向量的尺度
4. **前饋網路（FFN / MLP）**：逐位置獨立的兩層 MLP，隱藏層通常是 $4d$；所有位置共享參數
5. Dropout（在注意力權重、殘差相加前）

```
     X
     │──────────────┐
     ▼              │
 Multi-Head Attn    │
     │              │
     ▼              │
    (+) ◀───────────┘
     │
 LayerNorm
     │──────────────┐
     ▼              │
    FFN             │
     │              │
     ▼              │
    (+) ◀───────────┘
     │
 LayerNorm
     │
     ▼
     Z
```

### 4.2 Pre-Norm vs Post-Norm

| | Post-Norm（原始論文） | Pre-Norm（GPT-2 之後主流） |
|---|---|---|
| 公式 | $\text{LN}(x + F(x))$ | $x + F(\text{LN}(x))$ |
| 殘差路徑 | 經過 LN | **乾淨的恆等路徑** |
| 訓練 | 深層時需要學習率 warmup，較不穩定 | 較穩定，容易訓練很深的模型 |

HW4 Extra 的實作採用 **Pre-Norm** 形式（`x = x + attn(LN(x))`），請以作業的說明為準。

### 4.3 整個模型

```
token ids (B, T)
   → Embedding (B, T, d) + 位置編碼
   → N × Transformer Block
   → (最後一層 LN)
   → Linear → logits (B, T, V)
```

---

## 5. 位置編碼

自注意力置換等變 → 必須額外注入位置資訊。

### 5.1 正弦位置編碼（原始 Transformer）

$$
PE_{(t, 2i)} = \sin\left(\frac{t}{10000^{2i/d}}\right), \qquad
PE_{(t, 2i+1)} = \cos\left(\frac{t}{10000^{2i/d}}\right)
$$

- 不同維度對應不同頻率（從週期 $2\pi$ 到 $2\pi\cdot10000$）
- 對固定位移 $k$， $PE_{t+k}$ 是 $PE_t$ 的線性函數（旋轉）→ 方便模型學習相對位置
- 不需要參數，理論上可外推到更長序列

### 5.2 可學習的位置嵌入

`pos_emb = Embedding(max_len, d)`，直接學一個 $T_{max}\times d$ 的表（GPT-2、BERT）。簡單有效，但無法處理超過 $T_{max}$ 的序列。HW4 Extra 使用這種。

### 5.3 現代做法

- **RoPE**（旋轉位置編碼）：對 $Q, K$ 依位置做旋轉，讓 $q_i^\top k_j$ 只依賴相對位置 $i-j$（LLaMA 等）
- **ALiBi**：在注意力分數加上與距離成正比的負偏置

---

## 6. 複雜度與優缺點

### 6.1 計算量

| 運算 | FLOPs（每層，忽略常數） | 記憶體 |
|---|---|---|
| QKV 投影 + 輸出投影 | $O(Td^2)$ | $O(Td)$ |
| 注意力分數 $QK^\top$ 與 $\cdot V$ | $O(T^2 d)$ | $O(T^2)$（注意力矩陣，每個 head） |
| FFN | $O(Td^2)$ | $O(Td)$ |

- 短序列（ $T \lt  d$）：FFN 與投影主導
- 長序列（ $T \gt  d$）：**注意力的 $O(T^2)$ 主導** → 長上下文的瓶頸

### 6.2 與 RNN 比較

| | RNN | Transformer |
|---|---|---|
| 訓練時沿時間平行 | ❌ | ✅ |
| 任兩位置間的路徑長度 | $O(T)$ | $O(1)$ |
| 每層計算量 | $O(Td^2)$ | $O(T^2d + Td^2)$ |
| 推論（生成）每步成本 | $O(d^2)$，常數 | 需看全部歷史： $O(Td)$（有 KV cache） |
| 上下文長度 | 理論上無限 | 有上限（位置編碼、記憶體） |

### 6.3 超越序列

Transformer 只要求輸入是「一組向量」：
- **ViT**：把影像切成 $16\times16$ 的 patch，每個 patch 當成一個 token
- 語音、蛋白質、點雲、圖……
- 多模態：不同模態的 token 放進同一個序列

---

## 重點整理

- 直接預測法：每個輸出直接看整段歷史，可平行訓練；TCN 的感受野成長慢
- 自注意力： $\text{softmax}(QK^\top/\sqrt d + M)V$；置換等變、任兩位置一步可達
- $\sqrt d$ 縮放使分數的變異數為 1；因果遮罩用 $-\infty$
- 多頭：切分維度、批次矩陣乘法、串接後投影
- Transformer block = 注意力 + FFN，各自搭配殘差與 LayerNorm（Pre-Norm 較穩定）
- 位置編碼必要：正弦、可學習、RoPE、ALiBi
- 注意力 $O(T^2d)$ 是長序列的瓶頸

## 自我檢測

1. 為什麼說自注意力是「置換等變」的？這對模型設計有什麼影響？
2. 因果遮罩為什麼用 $-\infty$ 而不是 0？
3. $T = 2048$、 $d = 1024$ 時，注意力分數計算與 FFN（隱藏層 $4d$）哪一個 FLOPs 較多？
4. Pre-Norm 為什麼比 Post-Norm 容易訓練深層模型？
5. 因果卷積 kernel 大小 3，要讓感受野涵蓋 1024 個時間步，一般卷積需要幾層？擴張卷積（dilation 1, 2, 4, …）大約需要幾層？

<details>
<summary>參考答案</summary>

1. 若把輸入的列（位置）以某個置換矩陣 $P$ 打亂， $\text{softmax}(PQ(PK)^\top)PV = P\thinspace\text{softmax}(QK^\top)V$，輸出只是被同樣打亂。所以模型本身不知道順序，必須加位置編碼。
2. 遮罩加在 softmax 之前；加 0 不會改變分數，未來位置仍有權重。加 $-\infty$ 經過 exp 後才會變成 0。
3. 注意力分數： $QK^\top$ 與乘 $V$ 各約 $2T^2d$ FLOPs，合計 $4T^2d \approx 1.7\times10^{10}$；FFN：兩個矩陣乘法各 $2\cdot T\cdot d\cdot 4d$，合計 $16Td^2\approx3.4\times10^{10}$。此時 FFN 較多（ $T \lt  4d$）；當 $T \gt  4d$ 時注意力才主導。
4. Pre-Norm 的殘差路徑是純恆等映射，梯度可以從輸出直通到輸入；Post-Norm 每層都要經過 LayerNorm 的 Jacobian，深層時梯度尺度不穩定，需要 warmup。
5. 一般卷積：感受野 $L(k-1)+1 = 2L+1\ge1024$ → 約 512 層。擴張卷積：第 $l$ 層 dilation $2^{l}$，感受野 $= 1 + 2(1 + 2 + \dots + 2^{L-1}) = 2^{L+1} - 1 \ge 1024$ → $L = 10$ 層左右。

</details>

## 延伸閱讀

- Vaswani et al., *Attention Is All You Need*（2017）
- Bahdanau, Cho & Bengio, *Neural Machine Translation by Jointly Learning to Align and Translate*（2015）
- van den Oord et al., *WaveNet*（2016，擴張因果卷積）
- Bai, Kolter & Koltun, *An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling*（2018，TCN；Kolter 是本課程講師之一）
- Xiong et al., *On Layer Normalization in the Transformer Architecture*（2020，Pre-Norm 分析）
