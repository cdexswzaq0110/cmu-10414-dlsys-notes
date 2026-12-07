# 18 Transformer 實作

> 對應講次：Lecture 18「Transformers Implementation」（notebook：transformer implementation）
> 對應作業：HW4 Extra（`MultiHeadAttention`、`AttentionLayer`、`TransformerLayer`、`Transformer`）

## 學習目標

- 用 NumPy 從零實作自注意力、因果遮罩、多頭注意力
- **熟練批次矩陣乘法與 reshape/transpose 的形狀操作**
- 實作完整的 Transformer block，並與 PyTorch 的結果比對
- 理解推論時的 KV cache 與注意力的記憶體瓶頸（FlashAttention 的動機）

---

## 1. 自注意力（單頭、無批次）

課堂 notebook 的實作：

```python
def softmax(Z):
    Z = np.exp(Z - Z.max(axis=-1, keepdims=True))
    return Z / Z.sum(axis=-1, keepdims=True)

def self_attention(X, mask, W_KQV, W_out):
    K, Q, V = np.split(X @ W_KQV, 3, axis=-1)
    attn = softmax(K @ Q.T / np.sqrt(X.shape[-1]) + mask)
    return attn @ V @ W_out, attn
```

- `W_KQV`：`(d, 3d)`——三個投影合併成一次矩陣乘法，再 split
- `mask`：`(T, T)`，上三角為 $-\infty$

> 注意課堂程式寫的是 `K @ Q.T`（而非 `Q @ K.T`）。這是因為 PyTorch 的 `in_proj_weight` 依 **q, k, v** 的順序排列，所以 `np.split` 得到的第一份（程式中命名為 `K`）其實是 query 投影、第二份才是 key 投影——`K @ Q.T` 在數學上仍是標準的 $QK^\top$（列對應 query）。自己實作時建議直接用 `Q, K, V = ...` 與 `Q @ K.T`，避免混淆。

### 1.1 因果遮罩

```python
T = 5
M = np.triu(-np.inf * np.ones((T, T)), 1)
# [[  0, -inf, -inf, -inf, -inf],
#  [  0,    0, -inf, -inf, -inf],
#  [  0,    0,    0, -inf, -inf],
#  ...
```

`np.triu(..., 1)`：取主對角線**以上**（不含對角線）的部分；對角線與以下為 0。

### 1.2 與 PyTorch 驗證

```python
attn = nn.MultiheadAttention(d, 1, bias=False, batch_first=True)
M = torch.triu(-float("inf") * torch.ones(T, T), 1)
Y_, A_ = attn(X, X, X, attn_mask=M)

Y, A = self_attention(X[0].numpy(), M.numpy(),
                      attn.in_proj_weight.detach().numpy().T,
                      attn.out_proj.weight.detach().numpy().T)
np.linalg.norm(A - A_[0].detach().numpy())   # ~1e-7
```

注意 PyTorch 的權重是 `(out, in)`，要轉置。

---

## 2. 加上批次維度

NumPy 的 `@` 對多於 2 維的陣列會做**批次矩陣乘法**：最後兩維做矩陣乘法，前面的維度廣播。

```python
B, T, d = 50, 100, 64
X = np.random.randn(B, T, d)
(X @ W_KQV).shape          # (50, 100, 192)：W 被廣播到每個樣本
K.swapaxes(-1, -2).shape   # (50, 64, 100)：只轉置最後兩維
```

所以只要把 `Q.T` 改成 `Q.swapaxes(-1, -2)`，單樣本的程式碼就能處理批次：

```python
def self_attention(X, mask, W_KQV, W_out):
    K, Q, V = np.split(X @ W_KQV, 3, axis=-1)
    attn = softmax(K @ Q.swapaxes(-1, -2) / np.sqrt(X.shape[-1]) + mask)
    return attn @ V @ W_out, attn
```

> 在 Needle 中：`matmul` 要支援批次（HW1 已實作，梯度要對廣播的批次維度求和）；`transpose` 預設交換最後兩維。

---

## 3. 多頭注意力 ⭐

### 3.1 形狀變換

```
K, Q, V：(B, T, d)
  → reshape  (B, T, h, d/h)       # 把 d 切成 h 份
  → swapaxes (B, h, T, d/h)       # 讓 head 成為批次維
注意力：(B, h, T, d/h) @ (B, h, d/h, T) → (B, h, T, T)
乘 V： (B, h, T, T) @ (B, h, T, d/h) → (B, h, T, d/h)
  → swapaxes (B, T, h, d/h)
  → reshape  (B, T, d)            # 串接所有 head
  → @ W_out
```

```python
def multihead_attention(X, mask, heads, W_KQV, W_out):
    B, T, d = X.shape
    K, Q, V = np.split(X @ W_KQV, 3, axis=-1)
    K, Q, V = [a.reshape(B, T, heads, d // heads).swapaxes(1, 2) for a in (K, Q, V)]
    attn = softmax(K @ Q.swapaxes(-1, -2) / np.sqrt(d // heads) + mask)
    return (attn @ V).swapaxes(1, 2).reshape(B, T, d) @ W_out, attn
```

- 縮放用 $\sqrt{d/h}$（每個 head 的維度）
- `mask` 形狀 `(T, T)`，廣播到 `(B, h, T, T)`

### 3.2 為什麼 swapaxes 之後要 reshape？

`(B, T, h, d/h)` 轉成 `(B, T, d)` 時，要求每個位置的 $h$ 個 head 在記憶體中相鄰。`swapaxes(1, 2)` 之後陣列**不再連續**，NumPy 的 reshape 會自動複製；**在 Needle 中則必須先 `compact()`**（第 13 章）——這是 HW4 Extra 常見的錯誤來源。

---

## 4. 完整的 Transformer Block

```python
def layer_norm(Z, eps):
    return (Z - Z.mean(axis=-1, keepdims=True)) / np.sqrt(Z.var(axis=-1, keepdims=True) + eps)

def relu(Z):
    return np.maximum(Z, 0)

def transformer(X, mask, heads, W_KQV, W_out, W_ff1, W_ff2, eps):
    Z = layer_norm(X + multihead_attention(X, mask, heads, W_KQV, W_out)[0], eps)
    return layer_norm(Z + relu(Z @ W_ff1) @ W_ff2, eps)
```

這就是第 17 章的 Post-Norm 公式。課堂中用 `nn.TransformerEncoderLayer(d, heads, dim_feedforward=128, dropout=0.0, batch_first=True)` 驗證，誤差在 $10^{-6}$ 等級。

（課堂版本省略了 bias 與 LayerNorm 的仿射參數 $\gamma, \beta$，驗證時要把 PyTorch 對應的部分設成恆等。）

---

## 5. 在 Needle 中實作（HW4 Extra 的結構）

```
MultiHeadAttention（核心運算，無參數）：
    輸入 q, k, v：(B, h, T, d_head)
    計算分數、加因果遮罩、softmax、dropout、乘 v
    需要：批次 matmul、softmax（可用 LogSumExp 或手動減最大值）

AttentionLayer（有參數）：
    LayerNorm → q/k/v 投影 → reshape 成多頭 → MultiHeadAttention → 合併 → 輸出投影

TransformerLayer：
    x = x + Dropout(AttentionLayer(x))
    x = x + Dropout(FFN(LayerNorm(x)))       # Pre-Norm

Transformer（整個模型）：
    可學習的位置嵌入 + N 層 TransformerLayer
    輸入/輸出形狀需與 HW4 的 RNN 語言模型相容（注意 time-major vs batch-first 的轉換）
```

**Needle 特有的實作注意事項**：

| 問題 | 說明 |
|---|---|
| 沒有自動廣播 | 遮罩、bias 要顯式 `reshape` + `broadcast_to` 到 `(B, h, T, T)` |
| 批次 matmul | 需要在 NDArray 層或 ops 層支援 > 2 維的 matmul |
| transpose 後 reshape | 要 compact |
| `-inf` 的遮罩 | 與 `exp` 相乘時注意 `0 * inf = nan`；可用很大的負數（如 $-10^9$）或確保 softmax 實作先減最大值 |
| 位置 id | `arange(T)` 要做成 Tensor，再過 Embedding |
| 形狀約定 | 若沿用 HW4 的 `(T, B)` 輸入，要先轉成 `(B, T)` |

---

## 6. 推論：KV Cache

自迴歸生成時，每一步只新增一個 token。若每步都重算整個序列：

$$
\text{第 } t \text{ 步成本} \approx O(t\cdot d^2 + t^2 d), \qquad \text{生成 } T \text{ 個 token 共 } O(T^2 d^2 + T^3 d)
$$

**觀察**：因果遮罩下，舊位置的 $K, V$ 不會因為新 token 而改變。所以：
- 把每一層所有過去位置的 $K, V$ **快取**起來
- 新的一步只計算新 token 的 $q, k, v$（ $O(d^2)$），與快取的 $K, V$ 做注意力（ $O(td)$）

$$
\text{第 } t \text{ 步成本} \approx O(d^2 + td)
$$

代價：KV cache 的記憶體 $= 2\times L\times T\times d\times$ bytes（每個序列）。長上下文、大批次時，KV cache 常常比模型參數還大 → 引出 MQA / GQA（多個 query head 共用 K/V head）、PagedAttention（vLLM）等技術。

---

## 7. 注意力的記憶體瓶頸與 FlashAttention

標準實作會**實體化** $T\times T$ 的注意力矩陣（每個 head）：
- $T = 8192$、32 個 head、fp16： $8192^2 \times 32\times2$ bytes ≈ **4 GB**（單一樣本、單層）
- 而且 softmax 是記憶體頻寬受限的運算：寫出 $S$、讀回做 softmax、寫出 $P$、讀回乘 $V$

**FlashAttention 的想法**（第 12 章的分塊 + 融合）：
1. 把 $Q, K, V$ 切成能放進 SRAM（shared memory）的區塊
2. **線上 softmax（online softmax）**：逐塊處理 $K, V$ 時，維護每列的「目前最大值 $m$」與「目前分母 $\ell$」，遇到新的最大值時重新縮放已累積的結果
3. 整個注意力在一個 kernel 內完成，**從不把 $T\times T$ 矩陣寫回 HBM**
4. 反向傳播時**重新計算**注意力矩陣（用計算換記憶體，見第 19 章 checkpointing）

結果：記憶體從 $O(T^2)$ 降到 $O(T)$，速度因減少 HBM 存取而提升數倍——FLOPs 其實沒有減少，甚至略增。

**線上 softmax 的更新式**（一列、處理新區塊 $s^{(new)}$）：

$$
m' = \max(m, \max s^{(new)}), \quad
\ell' = e^{m - m'}\ell + \sum e^{s^{(new)} - m'}, \quad
o' = \frac{e^{m-m'}\ell\thinspace o + \sum_j e^{s_j^{(new)} - m'} v_j}{\ell'}
$$

---

## 重點整理

- 單頭注意力：`split(X @ W_KQV)` → `softmax(QKᵀ/√d + M)` → `@ V @ W_out`
- 批次化靠批次矩陣乘法；轉置只交換最後兩維
- 多頭：`reshape (B,T,h,d/h)` → `swapaxes` → 批次注意力 → 換回並合併；Needle 中別忘了 compact
- Transformer block：注意力 + FFN，殘差 + LayerNorm；用 PyTorch 驗證數值
- KV cache：生成時每步從 $O(td^2)$ 降到 $O(d^2 + td)$，但記憶體成長
- FlashAttention：分塊 + 線上 softmax + 核心融合 + 重算，避免實體化 $T\times T$ 矩陣

## 自我檢測

1. 為什麼 `X @ W_KQV` 可以直接作用在形狀 `(B, T, d)` 的 `X` 上？
2. 多頭注意力中，注意力矩陣的形狀是什麼？縮放因子是多少？
3. 為什麼在 Needle 中 `swapaxes` 之後必須 compact 才能 reshape？
4. 一個 32 層、 $d = 4096$ 的模型，fp16，上下文 4096 個 token，單一序列的 KV cache 有多大？
5. FlashAttention 減少的是 FLOPs 還是記憶體存取？為什麼這樣就能變快？

<details>
<summary>參考答案</summary>

1. `@` 對最後兩維做矩陣乘法；`W_KQV` 只有 2 維，會被廣播到每個批次元素，結果形狀 `(B, T, 3d)`。
2. `(B, h, T, T)`；縮放因子 $\sqrt{d/h}$。
3. swapaxes 只改 strides，元素在記憶體中的順序不變；reshape 成 `(B, T, d)` 需要每個位置的 $h\cdot d/h$ 個值連續排列，單一組 strides 無法表示，必須先複製成緊湊佈局。
4. $2\times32\times4096\times4096\times2$ bytes $= 2^{1}\cdot2^{5}\cdot2^{12}\cdot2^{12}\cdot2^{1} = 2^{31}$ bytes = **2 GiB**。
5. 減少的是 HBM 記憶體存取（以及記憶體佔用）；FLOPs 不減反增（反向時重算）。注意力中的 softmax 等運算是記憶體頻寬受限的，減少 HBM 讀寫就直接加速（roofline 模型，第 12 章）。

</details>

## 延伸閱讀

- Dao et al., *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*（2022）；FlashAttention-2、-3
- Milakov & Gimelshein, *Online normalizer calculation for softmax*（2018）
- Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention*（vLLM，2023）
- Karpathy, *nanoGPT*（簡潔的 GPT 實作）
