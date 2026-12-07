# 03「手動」神經網路與反向傳播

> 對應講次：Lecture 3「Manual Neural Networks / Backprop」
> 對應作業：HW0（`nn_epoch`：兩層網路的 SGD）

## 學習目標

- 理解線性假說的侷限，以及「非線性特徵」的概念
- 理解神經網路 = 可學習的非線性特徵
- 了解通用近似定理的直覺
- **手推兩層網路與 L 層全連接網路的 batch 梯度**
- 看出反向傳播的「前向快取 + 反向乘 Jacobian」結構，為自動微分鋪路

---

## 1. 從線性到非線性假說

### 1.1 線性分類器的限制

$h_\theta(x) = \theta^\top x$ 把輸入空間切成 $k$ 個**線性區域**。如果資料不是線性可分（例如同心圓），線性分類器無能為力。

### 1.2 非線性特徵

對輸入先做非線性轉換 $\phi: \mathbb{R}^n \to \mathbb{R}^d$，再用線性分類器：

$$
h_\theta(x) = \theta^\top\phi(x), \qquad \theta\in\mathbb{R}^{d\times k}
$$

**如何得到 $\phi$？**
1. **人工設計特徵**（傳統 ML：SIFT、HOG、TF-IDF）
2. **從資料中學習** $\phi$ ← 神經網路的作法

### 1.3 一個簡單的可學習特徵

$$
\phi(x) = \sigma(W^\top x), \qquad W \in\mathbb{R}^{n\times d}
$$

$\sigma$ 是任意非線性函數（逐元素）。

> 💡 即使 $W$ **固定為隨機值**（例如高斯分布）、 $\sigma = \cos$，這就是 **random Fourier features**，在許多問題上已經很有效！但我們想更進一步：**連 $W$ 也一起訓練**。

---

## 2. 神經網路

### 2.1 兩層神經網路

$$
h_\theta(x) = W_2^\top\sigma(W_1^\top x), \qquad \theta = \lbrace W_1 \in \mathbb{R}^{n\times d},\  W_2 \in\mathbb{R}^{d\times k}\rbrace
$$

Batch 形式：

$$
h_\theta(X) = \sigma(XW_1)W_2 \in \mathbb{R}^{m\times k}
$$

「神經網路」這個名字來自生物神經元的類比，但現代的理解更接近：**由可微分運算組成、可以用梯度下降訓練參數的函數**。「深度學習」= 使用多層這種函數。

### 2.2 通用近似定理（Universal Approximation）

**定理**：對任意定義在閉區間 $\mathcal{D}\subset\mathbb{R}$ 上的平滑函數 $f$ 與任意 $\epsilon \gt  0$，存在一個單隱藏層網路 $\hat{f}$ 使得

$$
\max_{x\in\mathcal{D}}|f(x) - \hat{f}(x)| \le \epsilon
$$

**直覺（1D 證明概要）**：在函數上取足夠密集的點，用 ReLU 單元組合出**分段線性**函數穿過這些點。每個 ReLU 貢獻一個「轉折點」。

⚠️ **這個定理其實不太重要**：
- 很多函數類別（最近鄰、樣條、多項式）也是通用近似器
- 它不保證能用合理數量的神經元、也不保證梯度下降找得到
- 實務上深度網路的成功來自其他因素

### 2.3 L 層全連接網路（MLP）

$$
\begin{aligned}
Z_{i+1} &= \sigma_i(Z_i W_i), \quad i = 1, \dots, L \cr
Z_1 &= X \cr
h_\theta(X) &= Z_{L+1}
\end{aligned}
$$

- $Z_i \in \mathbb{R}^{m\times n_i}$：第 $i$ 層的激活值； $W_i \in \mathbb{R}^{n_i\times n_{i+1}}$
- 最後一層 $\sigma_L$ 通常是恆等函數（輸出 logits）
- 也可加上偏差項 $b_i$（暫略以簡化記號）

### 2.4 為什麼要「深」？

- 理論上的論點（深網路能更有效率地表示某些函數，如 parity）
- 生物學類比（視覺皮質的階層結構）——只是說說
- **最誠實的理由：實務上，在固定參數預算下，深網路通常表現更好**（經驗事實）

---

## 3. 兩層網路的反向傳播 ⭐

損失： $\ell_{\text{ce}}(\sigma(XW_1)W_2, y)$。

### 3.1 對 $W_2$ 的梯度

把 $\sigma(XW_1)$ 視為固定的輸入（就像 softmax 迴歸中的 $X$）：

$$
\frac{\partial\ell_{\text{ce}}}{\partial W_2} = \frac{\partial\ell_{\text{ce}}}{\partial(\sigma(XW_1)W_2)}\cdot\frac{\partial(\sigma(XW_1)W_2)}{\partial W_2} = (S - I_y)\cdot\sigma(XW_1)
$$

其中 $S = \text{normalize}(\exp(\sigma(XW_1)W_2)) \in\mathbb{R}^{m\times k}$。調整形狀：

$$
\boxed{\nabla_{W_2}\ell = \sigma(XW_1)^\top(S - I_y)} \in\mathbb{R}^{d\times k}
$$

### 3.2 對 $W_1$ 的梯度

$$
\frac{\partial\ell}{\partial W_1} = \underbrace{(S - I_y)}_{m\times k}\cdot\underbrace{W_2}_{d\times k}\cdot\underbrace{\sigma'(XW_1)}_{m\times d}\cdot\underbrace{X}_{m\times n}
$$

調整形狀（ $\sigma'$ 是逐元素的，所以用 $\circ$ Hadamard 積）：

$$
\boxed{\nabla_{W_1}\ell = X^\top\left(\left((S - I_y)W_2^\top\right)\circ\sigma'(XW_1)\right)} \in\mathbb{R}^{n\times d}
$$

形狀檢查： $(S-I_y)W_2^\top$ 是 $m\times d$，與 $\sigma'(XW_1)$ 同形，做 Hadamard 積；再左乘 $X^\top$（ $n\times m$）得 $n\times d$ ✅

（實際更新時要除以 batch size $m$。）

### 3.3 HW0 的 `nn_epoch`（ReLU 版）

$\sigma = \text{ReLU}$， $\sigma'(z) = \mathbb{1}\lbrace z \gt  0\rbrace$：

```
Z1 = ReLU(X W1)                               # (B, d)
G2 = normalize(exp(Z1 W2)) − I_y               # (B, k)
G1 = 1{Z1 > 0} ∘ (G2 W2ᵀ)                      # (B, d)
∇W1 = Xᵀ G1 / B,   ∇W2 = Z1ᵀ G2 / B
W1 ← W1 − lr · ∇W1,  W2 ← W2 − lr · ∇W2
```

在 MNIST 上，隱藏層 100 維的兩層網路可把測試錯誤率從線性的 ~8% 降到 **~2%**。

---

## 4. 一般 L 層網路的反向傳播

### 4.1 定義反向傳遞的「梯度」

$$
G_i = \frac{\partial\ell(Z_{L+1}, y)}{\partial Z_i} \in\mathbb{R}^{m\times n_i}
$$

由鏈鎖律，

$$
G_i = \frac{\partial\ell}{\partial Z_{i+1}}\cdot\frac{\partial Z_{i+1}}{\partial Z_i} = G_{i+1}\cdot\frac{\partial\sigma_i(Z_iW_i)}{\partial(Z_iW_i)}\cdot\frac{\partial(Z_iW_i)}{\partial Z_i}
$$

調整形狀：

$$
\boxed{G_i = \left(G_{i+1}\circ\sigma_i'(Z_iW_i)\right)W_i^\top}
$$

### 4.2 參數的梯度

$$
\boxed{\nabla_{W_i}\ell = Z_i^\top\left(G_{i+1}\circ\sigma_i'(Z_iW_i)\right)}
$$

### 4.3 完整演算法：反向傳播

```
前向傳播（forward pass）：
    Z₁ = X
    for i = 1..L:
        Z_{i+1} = σ_i(Z_i W_i)            ← 快取所有 Z_i（反向會用到）

反向傳播（backward pass）：
    G_{L+1} = ∇_{Z_{L+1}} ℓ = S − I_y
    for i = L..1:
        ∇W_i = Z_iᵀ (G_{i+1} ∘ σ_i'(Z_i W_i))
        G_i  = (G_{i+1} ∘ σ_i'(Z_i W_i)) W_iᵀ
```

### 4.4 觀察：Vector–Jacobian Product

每一步都是：**上游梯度（一個向量/矩陣）× 局部 Jacobian**。

$$
G_i = G_{i+1}\cdot\frac{\partial Z_{i+1}}{\partial Z_i}
$$

我們**從不顯式建立 Jacobian 矩陣**（它可能是 $(mn_{i+1})\times(mn_i)$ 那麼大），而是直接計算「向量 × Jacobian」的結果。這叫 **vector-Jacobian product（VJP）**，是反向模式自動微分的核心。

另外注意：
- 反向傳播需要**前向傳播的中間結果**（ $Z_i$）→ 這就是訓練比推論**更耗記憶體**的原因
- 每層的計算模式都一樣：「前向函數 + 對應的 VJP」→ 可以**模組化**

👉 下一章：把這個過程**自動化**——自動微分。

---

## 5. 程式實作：兩層網路（NumPy）

```python
import numpy as np

def relu(x):
    return np.maximum(x, 0)

def nn_epoch(X, y, W1, W2, lr=0.1, batch=100):
    """X: (m, n)；y: (m,)；W1: (n, d)；W2: (d, k)。原地更新 W1、W2。"""
    k = W2.shape[1]
    for i in range(0, X.shape[0], batch):
        Xb, yb = X[i:i + batch], y[i:i + batch]
        B = Xb.shape[0]
        Z1 = relu(Xb @ W1)                       # 前向（快取 Z1）
        logits = Z1 @ W2
        S = np.exp(logits - logits.max(1, keepdims=True))
        S /= S.sum(1, keepdims=True)
        Iy = np.eye(k)[yb]
        G2 = S - Iy                              # 反向
        G1 = (Z1 > 0) * (G2 @ W2.T)
        W1 -= lr * Xb.T @ G1 / B
        W2 -= lr * Z1.T @ G2 / B
```

> 注意：ReLU 的導數用 `Z1 > 0`（等價於 `Xb @ W1 > 0`）判斷。

---

## 重點整理

- 線性假說 → 非線性特徵 $\phi(x)$ → 讓 $\phi$ 可學習 = 神經網路
- 兩層網路 $\sigma(XW_1)W_2$；L 層 MLP $Z_{i+1} = \sigma_i(Z_iW_i)$
- 通用近似定理成立但不是深度學習成功的主因
- 反向傳播： $G_i = (G_{i+1}\circ\sigma'(Z_iW_i))W_i^\top$、 $\nabla W_i = Z_i^\top(G_{i+1}\circ\sigma'(Z_iW_i))$
- 需要快取前向結果 → 訓練耗記憶體
- 每一步是 vector-Jacobian product → 可模組化 → 自動微分

## 自我檢測

1. Random Fourier features 與兩層神經網路的差別是什麼？
2. 推導兩層網路對 $W_1$ 的梯度，並檢查每一項的形狀。
3. 為什麼反向傳播需要儲存前向傳播的中間激活值？
4. 若用 sigmoid 取代 ReLU， $\sigma'(Z_iW_i)$ 要怎麼寫？可以只用 $Z_{i+1}$ 計算嗎？
5. 為什麼不直接計算完整的 Jacobian 矩陣？

<details>
<summary>參考答案</summary>

1. Random Fourier features 的第一層 $W$ 是固定的隨機矩陣，只訓練輸出層；神經網路的 $W_1$ 也透過梯度下降學習。
2. 見 §3.2： $X^\top(((S-I_y)W_2^\top)\circ\sigma'(XW_1))$； $m\times k$ 乘 $k\times d$ 得 $m\times d$，與 $\sigma'$ 做 Hadamard 積，左乘 $n\times m$ 得 $n\times d$。
3. 每層的梯度公式需要該層的輸入 $Z_i$（計算 $\nabla W_i$）與 $Z_iW_i$（計算 $\sigma'$）。
4. $\sigma'(u) = \sigma(u)(1 - \sigma(u))$，而 $\sigma(Z_iW_i) = Z_{i+1}$，所以 $\sigma' = Z_{i+1}\circ(1 - Z_{i+1})$，可以只用快取的輸出計算。
5. Jacobian 的大小是輸出元素數 × 輸入元素數，對 $m\times n_i$ 的激活可能有數十億個元素，且大多是 0（逐元素運算的 Jacobian 是對角的）；VJP 直接得到需要的結果，計算量與前向同階。

</details>
