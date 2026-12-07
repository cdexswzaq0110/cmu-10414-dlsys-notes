# 15 序列建模與循環神經網路（RNN）

> 對應講次：Lecture 15「Sequence Modeling and Recurrent Networks」
> 對應作業：HW4（RNN、LSTM、語言模型）

## 學習目標

- 理解序列預測問題與「時間上的相依」
- 掌握 RNN 的定義、展開（unroll）的計算圖與 BPTT
- **理解梯度爆炸 / 消失的數學原因**，以及梯度裁剪
- 掌握 LSTM 的閘門設計與「為什麼它能緩解梯度消失」
- 認識堆疊 RNN、雙向 RNN、seq2seq

---

## 1. 序列建模

到目前為止的模型都假設樣本**獨立同分布**： $(x^{(i)}, y^{(i)})$ 之間沒有關係。但很多問題中，輸入/輸出是**序列**，彼此相依：

| 問題 | 輸入 | 輸出 |
|---|---|---|
| 詞性標註（POS tagging） | 句子中每個詞 | 每個詞的詞性 |
| 語音辨識 | 音訊幀序列 | 文字序列 |
| 語言模型 | $x_1, \dots, x_{t}$ | $x_{t+1}$ |
| 機器翻譯 | 來源句 | 目標句（長度不同） |
| 時間序列預測 | 過去的觀測 | 未來的值 |

一般形式：給定 $x_1, x_2, \dots, x_T$，預測 $y_1, y_2, \dots, y_T$，其中 $y_t$ 可以依賴 $x_1, \dots, x_t$（甚至整個序列）。

**自迴歸（autoregressive）預測**： $y_t = x_{t+1}$，即用過去預測下一個元素——語言模型就是這種形式。

---

## 2. 循環神經網路

### 2.1 定義

RNN 維護一個**隱藏狀態** $h_t\in\mathbb{R}^d$，總結到目前為止看過的輸入：

$$
h_t = f\big(W_{hh}\thinspace h_{t-1} + W_{hx}\thinspace x_t + b_h\big), \qquad
y_t = g\big(W_{yh}\thinspace h_t + b_y\big)
$$

- $f$：非線性激活（常用 $\tanh$ 或 ReLU）
- $g$：輸出函數（例如分類用 softmax）
- **所有時間步共享同一組參數** $W_{hh}, W_{hx}, b_h, W_{yh}, b_y$
- $h_0$ 通常設為 0

（Needle / PyTorch 以「列向量」寫法： $h_t = \tanh(x_t W_{ih} + b_{ih} + h_{t-1}W_{hh} + b_{hh})$，形狀 $x_t: (B, d_{in})$、 $W_{ih}: (d_{in}, d_h)$。）

### 2.2 展開成計算圖

```
x₁        x₂        x₃              x_T
│         │         │               │
▼         ▼         ▼               ▼
h₀ ──▶  h₁ ──▶   h₂ ──▶   h₃ ──▶ … ──▶ h_T
          │         │         │               │
          ▼         ▼         ▼               ▼
          y₁        y₂        y₃              y_T
          │         │         │               │
          ℓ₁        ℓ₂        ℓ₃              ℓ_T     ℓ = Σ ℓ_t
```

把 RNN 沿時間展開，就得到一個**很深的普通計算圖**（深度 = 序列長度），參數在每一層共享。

### 2.3 時間反向傳播（BPTT）

展開後就是普通的反向模式自動微分——**Needle 的自動微分完全不需要修改**。在程式中：

```python
opt.reset_grad()
h = zeros(...)
loss = 0
for t in range(T):
    h = f(W_hh @ h + W_hx @ x[t] + b_h)
    loss = loss + loss_fn(W_yh @ h + b_y, y[t])
loss.backward()            # 自動沿整個展開圖反向傳播
opt.step()
```

**共享參數的梯度** = 各時間步的梯度**相加**（第 4 章的多路徑規則）：

$$
\frac{\partial \ell}{\partial W_{hh}} = \sum_{t=1}^T \frac{\partial \ell}{\partial h_t}\cdot\frac{\partial h_t}{\partial W_{hh}}\Big|_{\text{only step } t}
$$

---

## 3. 梯度爆炸與梯度消失 ⭐

### 3.1 數學原因

考慮 $\ell_T$ 對早期隱藏狀態 $h_k$ 的梯度：

$$
\frac{\partial h_T}{\partial h_k} = \prod_{t=k+1}^{T}\frac{\partial h_t}{\partial h_{t-1}} = \prod_{t=k+1}^{T}\text{diag}\big(f'(z_t)\big)\thinspace W_{hh}
$$

這是 $T-k$ 個矩陣的乘積。粗略地說（忽略 $f'$），它像 $W_{hh}^{T-k}$：

- $W_{hh}$ 的最大奇異值（或譜半徑） $\gt  1$ → 梯度**指數成長**（爆炸）
- $\lt  1$ → 梯度**指數衰減**（消失）

$\tanh$ 的導數 $\le 1$（飽和時接近 0），更加重消失。

### 3.2 課堂示範的觀察

以隨機初始化的 RNN 跑 100 個時間步：

| 初始化 | 隱藏狀態 / 梯度的範數 |
|---|---|
| $W_{hh}$ 的尺度稍大（如 $\mathcal{N}(0, 3/d)$，ReLU） | 激活值隨時間爆炸 |
| $W_{hh}$ 的尺度稍小（如 $\mathcal{N}(0, 1.5/d)$） | 激活值逐漸衰減到 0 |
| sigmoid/tanh 激活 | 不會爆炸（有界），但梯度容易消失 |

這呼應第 6 章的初始化討論：深層網路中「逐層乘上權重」的尺度問題，在 RNN 中因為**同一個矩陣被反覆乘**而更嚴重。

### 3.3 解法

| 問題 | 解法 |
|---|---|
| 梯度爆炸 | **梯度裁剪**：若 $\lVert g\rVert \gt  \tau$，則 $g \leftarrow \tau\thinspace g/\lVert g\rVert$ |
| 梯度爆炸/消失 | 有界激活（tanh）、謹慎初始化（例如正交初始化 $W_{hh}$）|
| 梯度消失 | **閘門架構**（LSTM / GRU）、殘差連接 |
| 長序列記憶體 | 截斷 BPTT（第 16 章） |

梯度裁剪：

```python
total_norm = sqrt(sum((p.grad ** 2).sum() for p in params))
if total_norm > max_norm:
    for p in params:
        p.grad = p.grad * (max_norm / total_norm)
```

---

## 4. LSTM ⭐

### 4.1 想法

把隱藏狀態分成兩部分：
- **cell state** $c_t$：長期記憶，透過**加法**更新
- **hidden state** $h_t$：當前輸出

用三個**閘門**（值域 $(0,1)$ 的 sigmoid）控制資訊流。

### 4.2 方程式（Needle / PyTorch 的順序 i, f, g, o）

$$
\begin{bmatrix} i_t \cr f_t \cr g_t \cr o_t \end{bmatrix}
{}= \begin{bmatrix} \sigma \cr \sigma \cr \tanh \cr \sigma \end{bmatrix}
\big( x_t W_{ih} + b_{ih} + h_{t-1}W_{hh} + b_{hh} \big)
$$

$$
c_t = f_t \odot c_{t-1} + i_t \odot g_t
$$

$$
h_t = o_t \odot \tanh(c_t)
$$

| 符號 | 名稱 | 作用 |
|---|---|---|
| $i_t$ | 輸入閘（input gate） | 寫入多少新資訊 |
| $f_t$ | 遺忘閘（forget gate） | 保留多少舊記憶 |
| $g_t$ | 候選值（cell gate） | 要寫入的新內容（ $\tanh$，可正可負） |
| $o_t$ | 輸出閘（output gate） | 暴露多少記憶給 $h_t$ |

**實作技巧**： $W_{ih}$ 形狀 `(input_size, 4·hidden_size)`、 $W_{hh}$ 形狀 `(hidden_size, 4·hidden_size)`，一次矩陣乘法算出 4 個閘門的 pre-activation，再切成 4 份（Needle 中用 `split` 或 reshape 再取，HW4 中這需要 TensorTuple 機制，見第 9 章）。

### 4.3 為什麼 LSTM 緩解梯度消失？

$$
\frac{\partial c_t}{\partial c_{t-1}} = \text{diag}(f_t) + (\text{透過 } i_t, g_t, f_t \text{ 對 } h_{t-1} \text{ 的間接項})
$$

主要路徑是 **$\text{diag}(f_t)$——沒有乘上權重矩陣**。當 $f_t\approx 1$ 時，梯度可以沿 cell state 幾乎無衰減地流過很多時間步（「**常數誤差旋轉木馬**」，constant error carousel）。

這和 ResNet 的殘差連接是同一個想法：**加法路徑讓梯度直通**。

> 實務技巧：把遺忘閘的 bias 初始化為正數（如 1），讓模型一開始傾向「記住」。

### 4.4 GRU（簡化版）

$$
\begin{aligned}
r_t &= \sigma(x_tW_{ir} + h_{t-1}W_{hr} + b_r) &\text{（重置閘）}\cr
z_t &= \sigma(x_tW_{iz} + h_{t-1}W_{hz} + b_z) &\text{（更新閘）}\cr
n_t &= \tanh\big(x_tW_{in} + b_{in} + r_t\odot(h_{t-1}W_{hn} + b_{hn})\big)\cr
h_t &= (1 - z_t)\odot n_t + z_t\odot h_{t-1}
\end{aligned}
$$

只有 2 個閘、沒有獨立的 cell state，參數較少，表現常與 LSTM 相近。

---

## 5. 其他 RNN 架構

### 5.1 堆疊（深層）RNN

第 $l$ 層的輸入是第 $l-1$ 層的隱藏狀態：

$$
h_t^{(l)} = f\big(W_{hh}^{(l)}h_{t-1}^{(l)} + W_{hx}^{(l)}h_t^{(l-1)} + b^{(l)}\big)
$$

Needle 的 `nn.RNN(input_size, hidden_size, num_layers)` / `nn.LSTM(...)` 回傳最後一層所有時間步的輸出，以及每一層最後時間步的隱藏狀態 `h_n`（形狀 `(num_layers, B, hidden)`）。

### 5.2 雙向 RNN

一個 RNN 從左到右、一個從右到左，把兩者的隱藏狀態串接： $h_t = [\overrightarrow{h}_t; \overleftarrow{h}_t]$。適用於能看到整個序列的任務（標註、編碼），**不能用於自迴歸生成**。

### 5.3 序列到序列（seq2seq）

- **編碼器** RNN 讀完整個輸入序列，最後的隱藏狀態 $h_T$ 作為整句的摘要
- **解碼器** RNN 以 $h_T$ 為初始狀態，逐步生成輸出序列

問題：所有資訊被壓進固定大小的 $h_T$（瓶頸）→ 引出**注意力機制**（第 17 章）。

### 5.4 RNN 的根本限制

1. **序列化計算**： $h_t$ 必須等 $h_{t-1}$ 算完，無法沿時間平行化 → 訓練慢、無法充分利用 GPU
2. 長距離依賴仍然困難（LSTM 只是緩解）
3. 固定大小的隱藏狀態容量有限

這些限制是 Transformer 取代 RNN 的主要原因。（但近年的 **狀態空間模型 / 線性 RNN**，如 S4、Mamba、RWKV，用特殊結構讓 RNN 能平行訓練，又重新受到關注。）

---

## 重點整理

- RNN： $h_t = f(W_{hh}h_{t-1} + W_{hx}x_t + b)$，參數跨時間共享
- 展開後就是深層計算圖，BPTT 就是普通的反向模式 AD；共享參數的梯度相加
- $\partial h_T/\partial h_k$ 是 $T-k$ 個 Jacobian 的乘積 → 梯度爆炸/消失
- 梯度爆炸用裁剪；梯度消失用閘門（LSTM/GRU）
- LSTM： $c_t = f_t\odot c_{t-1} + i_t\odot g_t$，加法路徑讓梯度直通
- RNN 無法沿時間平行化，是被 Transformer 取代的主因

## 自我檢測

1. 為什麼 RNN 的 BPTT 不需要修改自動微分框架？
2. 若 $W_{hh}$ 是正交矩陣、激活是恆等函數， $\lVert\partial h_T/\partial h_k\rVert_2$ 是多少？
3. 寫出 LSTM 中 $\partial c_t/\partial c_{t-1}$ 的主要項，並解釋它為什麼有助於長距離梯度。
4. 梯度裁剪會改變梯度的方向嗎？
5. 為什麼雙向 RNN 不能用在語言模型的生成？

<details>
<summary>參考答案</summary>

1. 展開後就是一個（很深的）普通 DAG，只是某些參數節點被多個運算使用；反向模式 AD 本來就會把多路徑的伴隨相加。
2. 恆等激活時 $\partial h_T/\partial h_k = W_{hh}^{T-k}$，正交矩陣的乘積仍是正交矩陣，2-範數恆為 1——既不爆炸也不消失（這是正交初始化的動機）。
3. $\text{diag}(f_t)$：不乘權重矩陣，只是逐元素乘上遺忘閘；若 $f_t\approx1$，梯度幾乎原樣傳回 $c_{t-1}$，可以跨越很多步。
4. 不會。按全體參數的總範數等比例縮放，只改變長度；（逐元素裁剪 `clip_by_value` 才會改變方向）。
5. 反向 RNN 在時間 $t$ 的狀態依賴 $x_{t+1}, \dots, x_T$，即未來的詞；生成時未來還不存在。

</details>

## 延伸閱讀

- Hochreiter & Schmidhuber, *Long Short-Term Memory*（1997）
- Pascanu, Mikolov & Bengio, *On the difficulty of training recurrent neural networks*（2013，梯度裁剪）
- Karpathy, *The Unreasonable Effectiveness of Recurrent Neural Networks*（部落格）
- Olah, *Understanding LSTM Networks*（部落格）
