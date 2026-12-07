# 16 序列模型實作：LSTM、批次化與截斷 BPTT

> 對應講次：Lecture 16「Sequence Modeling Implementation」（notebook：LSTM implementation）
> 對應作業：HW4（`RNNCell`、`RNN`、`LSTMCell`、`LSTM`、`Embedding`、Penn Treebank 語言模型）

## 學習目標

- 用 NumPy 實作 LSTM cell 與整段序列的前向傳播
- 理解**批次化序列**的記憶體佈局（time-major）
- 掌握**截斷 BPTT** 與「隱藏狀態要 detach」的原因
- 理解語言模型的資料管線：字典、batchify、get_batch
- 理解 Embedding 層與 one-hot 矩陣乘法的等價性
- 知道 RNN 實作中常見的效能優化與陷阱

---

## 1. LSTM cell（單一樣本）

課堂 notebook 的版本（行向量寫法）：

```python
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def lstm_cell(x, h, c, W_hh, W_ih, b):
    i, f, g, o = np.split(W_ih @ x + W_hh @ h + b, 4)
    i, f, g, o = sigmoid(i), sigmoid(f), np.tanh(g), sigmoid(o)
    c_out = f * c + i * g
    h_out = o * np.tanh(c_out)
    return h_out, c_out
```

- `W_ih`：`(4·d_h, d_in)`；`W_hh`：`(4·d_h, d_h)`；`b`：`(4·d_h,)`
- 4 個閘門合併成一次矩陣乘法，再 `split` 成 4 份 → 比 8 次小矩陣乘法快得多

課堂中會把這個函數與 `torch.nn.LSTMCell` 的輸出比對（把 PyTorch 的權重複製過來），確認一致。

---

## 2. 整段序列

```python
def lstm(X, h, c, W_hh, W_ih, b):
    H = np.zeros((X.shape[0], h.shape[0]))
    for t in range(X.shape[0]):
        h, c = lstm_cell(X[t], h, c, W_hh, W_ih, b)
        H[t, :] = h
    return H, c
```

- 輸入 `X`：`(T, d_in)`，輸出所有時間步的隱藏狀態 `H`：`(T, d_h)`
- 時間維的迴圈**無法避免**（ $h_t$ 依賴 $h_{t-1}$）

---

## 3. 批次化 ⭐

### 3.1 改寫成列向量寫法

批次 `X_t`：`(B, d_in)`，改用右乘：

```python
def lstm_cell(x, h, c, W_hh, W_ih, b):
    i, f, g, o = np.split(x @ W_ih + h @ W_hh + b[None, :], 4, axis=1)
    ...
```

（權重轉置成 `W_ih: (d_in, 4·d_h)`——這就是 Needle 與 PyTorch `nn.LSTM` 的權重形狀 `(input_size, 4*hidden_size)` 的由來。）

### 3.2 記憶體佈局：time-major

整個批次的輸入應該排成 **`(T, B, d)`** 還是 `(B, T, d)`？

| 佈局 | `X[t]` 的記憶體 | 評價 |
|---|---|---|
| `(B, T, d)`（batch-first） | 不連續（每個樣本之間跳 $T\cdot d$） | 每步都要 gather / compact |
| **`(T, B, d)`（time-major）** | **連續的 `B×d` 區塊** | 直接當成矩陣乘法的輸入 ✅ |

RNN 每一步都要取出「所有樣本在時間 $t$ 的輸入」，所以 time-major 對 RNN 更有效率。Needle HW4 的 `nn.RNN` / `nn.LSTM` 輸入形狀就是 `(seq_len, bs, input_size)`。

（Transformer 不需要逐步迴圈，所以通常用 batch-first。）

### 3.3 效能優化：先算好所有輸入投影

`x_t @ W_ih` 與 $h$ 無關，可以**對所有時間步一次算完**：

```python
XW = (X.reshape(T * B, d_in) @ W_ih).reshape(T, B, 4 * d_h)   # 一次大矩陣乘法
for t in range(T):
    gates = XW[t] + h @ W_hh + b
    ...
```

迴圈裡只剩 `h @ W_hh` 這個小矩陣乘法。cuDNN 的 LSTM 實作也用了這個技巧（加上把多個時間步的逐元素運算融合）。

---

## 4. 訓練 LSTM

### 4.1 單一短序列

```python
def train_lstm(X, Y, h0, c0, parameters):
    H, cn = lstm(X, h0, c0, parameters)
    l = loss(H, Y)
    l.backward()
    opt.step()
```

### 4.2 長序列：截斷 BPTT（Truncated BPTT）⭐

語言模型的訓練資料是一整本書、一整個語料庫——一條長度可能數百萬的序列。若一次展開：
- 計算圖的記憶體與序列長度成正比 → 存不下
- 一次只更新一次參數 → 太慢

**做法**：把長序列切成長度 `bptt`（例如 35）的區塊，**逐塊**前向 + 反向 + 更新；但**隱藏狀態跨區塊延續**：

```python
h, c = zeros, zeros
for i in range(0, len(data), bptt):
    X, Y = get_batch(data, i, bptt)
    H, (h, c) = lstm(X, h, c, params)
    loss(H, Y).backward()
    opt.step()
    h, c = h.detach(), c.detach()        # ⭐ 切斷與前一區塊計算圖的連結
```

**為什麼要 detach？**

- 不 detach：下一個區塊的 `backward()` 會一路反向傳播到上一個區塊（甚至更早），等於沒有截斷——記憶體持續增長，而且上一區塊的計算圖可能已經被釋放而報錯
- detach 後： $h$ 的**數值**被保留（模型仍能「記得」前文），但梯度只在當前 `bptt` 步內傳遞

| | 前向的資訊流 | 反向的梯度流 |
|---|---|---|
| 完整 BPTT | 整條序列 | 整條序列 |
| 截斷 BPTT | **整條序列**（隱藏狀態延續） | 只在區塊內（長度 `bptt`） |
| 獨立短序列 | 區塊內 | 區塊內 |

> 在 Needle 中，detach 就是建立一個 `op=None` 的新 Tensor 共享 `cached_data`（第 9 章）。

---

## 5. 語言模型的資料管線（HW4 / PTB）

### 5.1 字典與語料

```
Dictionary：
    word2idx：dict，詞 → 編號
    idx2word：list，編號 → 詞
    add_word(word)：若不存在則加入，回傳編號

Corpus.tokenize(path, max_lines)：
    逐行讀取，每行切成詞並在行尾加上 '<eos>'
    每個詞轉成編號，串接成一條長長的 id 序列
```

### 5.2 batchify：把一條長序列切成 B 條平行的序列

長度 $L$ 的序列，切成 $B$ 欄：

$$
\text{nbatch} = \lfloor L / B\rfloor, \qquad \text{data} \to \text{shape}\ (\text{nbatch}, B)
$$

（丟掉除不盡的尾巴。）例：字母序列 a b c … x（24 個）， $B = 4$：

```
┌ a g m s ┐
│ b h n t │
│ c i o u │
│ d j p v │
│ e k q w │
└ f l r x ┘
```

每一**欄**是一段連續的文字；不同欄之間**互相獨立**。每一欄的隱藏狀態跨批次延續，所以第 $j$ 欄這一批的最後一個詞，接著是下一批第 $j$ 欄的第一個詞。

> ⚠️ 用 `reshape((B, nbatch)).T` 而不是 `reshape((nbatch, B))`，才能讓每一欄是連續文字（row-major 的 reshape 會讓連續的詞跨欄分佈）。

### 5.3 get_batch：取出輸入與目標

```
get_batch(batches, i, bptt):
    seq_len = min(bptt, len(batches) - 1 - i)
    data   = batches[i : i + seq_len]             # (seq_len, B)
    target = batches[i + 1 : i + 1 + seq_len]     # 往後錯一位
    return data, target 攤平成 (seq_len·B,)
```

目標就是「下一個詞」——自迴歸。

---

## 6. Embedding 層

### 6.1 One-hot 乘法 = 查表

詞 $w$ 的 one-hot 向量 $e_w\in\lbrace0,1\rbrace^V$，嵌入矩陣 $E\in\mathbb{R}^{V\times d}$：

$$
e_w^\top E = E[w, :]
$$

所以 Embedding 有兩種實作：
1. **查表（gather）**：直接取 `E[ids]`——高效，但需要 gather 運算及其梯度（scatter-add）
2. **one-hot @ E**：在 Needle 中可以只用已有的 `one_hot` + `matmul` 實作，梯度自動得到；代價是 $O(V)$ 的額外計算與記憶體

### 6.2 Embedding 的梯度

$$
\frac{\partial\ell}{\partial E} = \text{onehot}^\top\cdot\frac{\partial\ell}{\partial\text{out}}
$$

即**只有本批次中出現過的詞的那幾列有非零梯度**，且同一個詞出現多次時梯度相加（scatter-add）。這是**稀疏梯度**，大型框架會特別處理（例如 PyTorch 的 `sparse=True`）。

### 6.3 形狀

Needle HW4：輸入 `(seq_len, bs)` 的整數 → 輸出 `(seq_len, bs, embedding_dim)`。

---

## 7. 完整的語言模型

```
LanguageModel：
    embedding: Embedding(vocab, d_emb)
    seq_model: RNN 或 LSTM(d_emb, d_h, num_layers)
    linear:    Linear(d_h, vocab)

forward(x, h):
    x: (T, B) → embed → (T, B, d_emb)
            → seq_model → (T, B, d_h)，以及新的 h
            → reshape (T·B, d_h) → linear → (T·B, vocab)
    return logits, h
```

**評估指標：困惑度（perplexity）**

$$
\text{PPL} = \exp\left(\frac{1}{N}\sum_{i=1}^N -\log p(w_i\mid w_{\lt i})\right)
$$

= 平均交叉熵的指數。直覺：模型平均在「幾個詞之間猶豫」。均勻猜測時 PPL = $V$。

---

## 8. 常見陷阱（HW4 RNN 部分）

| 陷阱 | 症狀 | 解法 |
|---|---|---|
| 沒有 detach 隱藏狀態 | 記憶體暴增、越跑越慢 | 每個 bptt 區塊後 detach（LSTM 的 $h$ 與 $c$ 都要） |
| 多層 RNN 的隱藏狀態形狀 | 與參考實作不一致 | `h0` 形狀 `(num_layers, bs, hidden)`，每層取一片 |
| 用 Python list 收集每步輸出，最後忘記 stack | 形狀錯誤 | 用 `ops.stack(outputs, axis=0)` |
| 閘門切割的順序 | 與參考答案數值不符 | 依 i, f, g, o 順序 |
| bias 形狀 | 廣播失敗 | `(4·hidden,)`，加之前 reshape + broadcast_to |
| batchify 的 reshape 方向 | loss 下降很慢 | 確保每欄是連續文字 |
| 初始化 | 測試數值不符 | RNN/LSTM 權重 $\mathcal{U}(-\sqrt{k}, \sqrt{k})$， $k = 1/\text{hidden\_size}$ |

---

## 重點整理

- LSTM cell：4 個閘門合併一次矩陣乘法再 split
- 批次化用 time-major `(T, B, d)`：`X[t]` 是連續區塊
- 輸入投影 `X @ W_ih` 可以對所有時間步一次算完
- **截斷 BPTT**：前向資訊跨區塊延續，反向梯度只在區塊內；每個區塊後 **detach** $h$ 與 $c$
- batchify 把長序列切成 $B$ 條平行連續序列；target = 錯一位的 data
- Embedding = one-hot @ E = 查表；梯度稀疏
- 困惑度 = exp（平均交叉熵）

## 自我檢測

1. 為什麼 RNN 偏好 time-major 佈局，而 Transformer 常用 batch-first？
2. 截斷 BPTT 中，若忘記 detach 隱藏狀態，會發生什麼？
3. 長度 1000 的 token 序列、 $B = 8$，batchify 後的形狀？若 `bptt = 35`，一個 epoch 有幾個 batch？
4. 若詞彙表大小 $V = 10000$，模型輸出均勻分佈，困惑度是多少？
5. 為什麼 Embedding 的梯度是稀疏的？

<details>
<summary>參考答案</summary>

1. RNN 每個時間步都要取 `X[t]`（全部樣本在時間 $t$），time-major 下它是連續區塊；Transformer 一次處理整個序列，不需要逐時間步取片，batch-first 更直觀且與注意力的批次矩陣乘法相容。
2. 反向傳播會延伸到之前所有區塊，計算圖持續增長（記憶體洩漏、變慢），本質上變回完整 BPTT。
3. $\lfloor1000/8\rfloor = 125$，形狀 `(125, 8)`；每個 batch 需要 target 錯一位，可用的起點 $i$ 為 $0, 35, 70, 105$，共 4 個 batch（最後一個長度 $\min(35, 124 - 105) = 19$）。
4. $\exp(\log V) = V = 10000$。
5. 每個 batch 只用到少數詞，one-hot 矩陣中其他詞的列全是 0，所以 $E$ 中只有出現過的詞對應的列有非零梯度。

</details>

## 延伸閱讀

- Zaremba, Sutskever & Vinyals, *Recurrent Neural Network Regularization*（2014，PTB 上的 LSTM 語言模型基準）
- Merity et al., *Regularizing and Optimizing LSTM Language Models*（AWD-LSTM，2017）
- PyTorch examples：`word_language_model`（HW4 資料管線的設計來源）
