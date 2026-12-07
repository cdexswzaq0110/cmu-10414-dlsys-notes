# 02 ML 複習與 Softmax 迴歸

> 對應講次：Lecture 2「ML Refresher / Softmax Regression」
> 對應作業：HW0（`parse_mnist`、`softmax_loss`、`softmax_regression_epoch`、C++ 版本）

## 學習目標

- 用「三要素」框架描述監督式學習
- 理解多類別線性分類器（softmax 迴歸）的假說、損失與最佳化
- **推導** softmax 交叉熵損失對參數矩陣的梯度，並寫成 batch 矩陣形式
- 學會課程中常用的「假裝是純量 + 對齊形狀」梯度推導技巧
- 了解 SGD 的 mini-batch 版本

---

## 1. 機器學習作為資料驅動的程式設計

**傳統程式設計**：人寫規則（例如辨識數字「7」：上面一條橫線 + 往左下的斜線……）→ 很難寫、很脆弱。

**機器學習**：給大量 (輸入, 輸出) 範例，讓演算法**自動產生程式**（參數化的函數）。

```
訓練資料 {(x⁽ⁱ⁾, y⁽ⁱ⁾)}  ──→  [機器學習演算法]  ──→  模型 h（「程式」）
```

## 2. 三要素

每個機器學習演算法都由三個部分組成：

1. **假說類別（hypothesis class）**：將輸入映射到輸出的「程式結構」，由一組參數描述
2. **損失函數（loss function）**：描述某個假說在任務上「有多好」
3. **最佳化方法（optimization method）**：找出使訓練集損失最小的參數的程序

---

## 3. 多類別分類問題設定

- 訓練資料： $x^{(i)} \in \mathbb{R}^n$， $y^{(i)} \in \lbrace1, \dots, k\rbrace$， $i = 1, \dots, m$
  - $n$：輸入維度； $k$：類別數； $m$：訓練樣本數
- MNIST 例： $n = 28 \times 28 = 784$， $k = 10$， $m = 60{,}000$

### 3.1 假說：線性

$h: \mathbb{R}^n \to \mathbb{R}^k$，輸出 $k$ 個分數（logits）， $h_i(x)$ 表示屬於類別 $i$ 的「信心」：

$$
h_\theta(x) = \theta^\top x, \qquad \theta \in \mathbb{R}^{n\times k}
$$

### 3.2 Batch 矩陣記號

把所有樣本堆疊成矩陣（**每一列是一個樣本**，這是框架中的標準慣例）：

$$
X = \begin{bmatrix} — {x^{(1)}}^\top — \cr \vdots \cr — {x^{(m)}}^\top — \end{bmatrix} \in \mathbb{R}^{m \times n}, \qquad y \in \lbrace1,\dots,k\rbrace^m
$$

整個 batch 的預測：

$$
h_\theta(X) = X\theta \in \mathbb{R}^{m\times k}
$$

> 💡 這種「一次處理整個 batch 的矩陣運算」比逐樣本迴圈快非常多，是所有框架的基礎。

---

## 4. 損失函數

### 4.1 分類錯誤（0-1 loss）

$$
\ell_{\text{err}}(h(x), y) = \begin{cases} 0 & \arg\max_i h_i(x) = y \cr 1 & \text{otherwise}\end{cases}
$$

是我們真正在意的指標，但**不可微**（幾乎處處梯度為 0）→ 無法用梯度最佳化。

### 4.2 Softmax / 交叉熵損失

先用 softmax 把分數轉成機率：

$$
z_i = p(\text{label} = i) = \frac{\exp(h_i(x))}{\sum_{j=1}^{k}\exp(h_j(x))} \quad\Longleftrightarrow\quad z = \text{normalize}(\exp(h(x)))
$$

交叉熵損失 = 正確類別機率的負對數：

$$
\boxed{\ell_{\text{ce}}(h(x), y) = -\log p(\text{label} = y) = -h_y(x) + \log\sum_{j=1}^{k}\exp(h_j(x))}
$$

> 實作時用 **log-sum-exp 技巧**避免 overflow： $\log\sum_j e^{h_j} = c + \log\sum_j e^{h_j - c}$， $c = \max_j h_j$。

---

## 5. 最佳化問題

$$
\min_\theta \frac{1}{m}\sum_{i=1}^{m}\ell_{\text{ce}}(\theta^\top x^{(i)}, y^{(i)})
$$

### 5.1 梯度下降

對矩陣參數 $f: \mathbb{R}^{n\times k}\to\mathbb{R}$，梯度是同形的矩陣：

$$
\nabla_\theta f(\theta) = \begin{bmatrix}\frac{\partial f}{\partial\theta_{11}} & \cdots & \frac{\partial f}{\partial\theta_{1k}} \cr \vdots & \ddots & \vdots \cr \frac{\partial f}{\partial\theta_{n1}} & \cdots & \frac{\partial f}{\partial\theta_{nk}}\end{bmatrix} \in \mathbb{R}^{n\times k}
$$

梯度指向**局部增加最快**的方向。更新：

$$
\theta \leftarrow \theta - \alpha\nabla_\theta f(\theta)
$$

$\alpha \gt  0$ 為學習率（step size）。太小 → 收斂慢；太大 → 震盪或發散。

### 5.2 隨機梯度下降（SGD）

不用整個訓練集，每次取一個 mini-batch $X \in \mathbb{R}^{B\times n}$、 $y\in\lbrace1,\dots,k\rbrace^B$：

$$
\theta \leftarrow \theta - \frac{\alpha}{B}\sum_{i=1}^{B}\nabla_\theta\ell(h_\theta(x^{(i)}), y^{(i)})
$$

重複：取 batch → 算梯度 → 更新。每個 epoch 遍歷一次（打亂後的）資料。

---

## 6. 梯度推導 ⭐

### 6.1 對 logits 的梯度

令 $h = h(x) \in \mathbb{R}^k$，

$$
\frac{\partial\ell_{\text{ce}}(h, y)}{\partial h_i} = \frac{\partial}{\partial h_i}\left(-h_y + \log\sum_j\exp h_j\right) = -\mathbb{1}\lbrace i = y\rbrace + \frac{\exp h_i}{\sum_j\exp h_j}
$$

向量形式：

$$
\nabla_h\ell_{\text{ce}}(h, y) = z - e_y, \qquad z = \text{normalize}(\exp(h))
$$

$e_y$ 是第 $y$ 個位置為 1 的單位向量（one-hot）。

### 6.2 對 $\theta$ 的梯度：「假裝一切都是純量」技巧

我們要 $\nabla_\theta \ell_{\text{ce}}(\theta^\top x, y)$。嚴格做法要用矩陣微分；Kolter 在課堂上示範了一個實用的「**hacky but works**」方法：

1. **假裝所有東西都是純量**，用一般鏈鎖律：

$$
\frac{\partial}{\partial\theta}\ell_{\text{ce}}(\theta^\top x, y) = \frac{\partial\ell_{\text{ce}}(\theta^\top x, y)}{\partial(\theta^\top x)}\cdot\frac{\partial(\theta^\top x)}{\partial\theta} = (z - e_y)\cdot x
$$

2. **調整形狀**讓結果與 $\theta \in \mathbb{R}^{n\times k}$ 同形： $z - e_y \in \mathbb{R}^k$、 $x \in \mathbb{R}^n$，唯一合理的組合是外積

$$
\boxed{\nabla_\theta\ell_{\text{ce}}(\theta^\top x, y) = x\thinspace(z - e_y)^\top \in \mathbb{R}^{n\times k}}
$$

3. **用數值梯度驗證**（這步不能省！）

### 6.3 Batch 版本

對 batch $X \in \mathbb{R}^{m\times n}$：

$$
\boxed{\nabla_\theta\ell_{\text{ce}}(X\theta, y) = \frac{1}{m}X^\top(Z - I_y)}
$$

- $Z = \text{normalize}(\exp(X\theta)) \in \mathbb{R}^{m\times k}$（逐列正規化）
- $I_y \in \mathbb{R}^{m\times k}$：每一列是對應樣本的 one-hot
- 形狀檢查： $(n\times m)(m\times k) = n\times k$ ✅

### 6.4 完整演算法

```
重複直到收斂：
    對每個 mini-batch (X, y)：
        Z = normalize(exp(X θ))          # (B, k)
        θ ← θ − (α / B) · Xᵀ (Z − I_y)    # (n, k)
```

**就這樣！** 這個線性分類器在 MNIST 上約有 **8% 的測試錯誤率**。

---

## 7. 程式實作

### 7.1 NumPy 版（概念示意）

```python
import numpy as np

def softmax_loss(Z, y):
    """Z: (B, k) logits；y: (B,) 類別索引。回傳平均交叉熵。"""
    lse = np.log(np.exp(Z - Z.max(1, keepdims=True)).sum(1)) + Z.max(1)
    return np.mean(lse - Z[np.arange(len(y)), y])

def sgd_epoch(X, y, theta, lr=0.1, batch=100):
    for i in range(0, X.shape[0], batch):
        Xb, yb = X[i:i + batch], y[i:i + batch]
        logits = Xb @ theta
        Z = np.exp(logits - logits.max(1, keepdims=True))
        Z /= Z.sum(1, keepdims=True)
        Iy = np.zeros_like(Z)
        Iy[np.arange(len(yb)), yb] = 1
        theta -= lr / len(yb) * Xb.T @ (Z - Iy)       # 原地更新
```

### 7.2 MNIST 檔案格式（HW0 的 `parse_mnist`）

MNIST 使用 **IDX 格式**（big-endian）：
- 影像檔：magic number（4 bytes，`2051`）、影像數、列數、行數，各 4 bytes 的 **大端序整數**，之後是 `uint8` 像素
- 標籤檔：magic（`2049`）、標籤數，之後是 `uint8` 標籤
- 檔案是 `.gz` 壓縮，用 `gzip.open` 讀取
- 用 `struct.unpack(">IIII", f.read(16))` 讀 header，`np.frombuffer(..., dtype=np.uint8)` 讀資料
- HW0 要求把像素轉為 `float32` 並正規化到 $[0, 1]$

### 7.3 C++ 版本的注意事項（HW0 最後一題）

HW0 要求用 C++ 實作同樣的 SGD epoch，透過 pybind11 從 Python 呼叫：
- 陣列以**一維、列優先**（row-major）指標傳入：`X[i * n + j]` 表示第 $i$ 個樣本的第 $j$ 個特徵
- 需要自己寫矩陣乘法的三層迴圈、softmax、外積更新
- 對每個 batch 動態配置暫存陣列（記得 `delete[]` 或使用 `std::vector`）
- `theta` 要**原地更新**（Python 端傳入的是可寫的 buffer）
- 這題的目的是讓你熟悉 C++ 與 Python 的連接，為 HW3 的 C++/CUDA 後端做準備

```cpp
// 概念示意：計算一個 batch 的 logits = X_b · θ
for (size_t i = 0; i < B; i++)
    for (size_t j = 0; j < k; j++) {
        float s = 0;
        for (size_t l = 0; l < n; l++)
            s += X[(start + i) * n + l] * theta[l * k + j];
        logits[i * k + j] = s;
    }
```

---

## 重點整理

- ML 三要素：假說類別、損失函數、最佳化方法
- Softmax 迴歸： $h_\theta(x) = \theta^\top x$；損失 $-h_y + \log\sum\exp h_j$
- 對 logits 的梯度 $z - e_y$；對參數 $x(z - e_y)^\top$；batch 形式 $\frac{1}{m}X^\top(Z - I_y)$
- 推導技巧：當作純量做鏈鎖律 → 調整轉置使形狀正確 → **數值驗證**
- SGD：mini-batch 估計梯度，速度快且有正則化效果
- 線性分類器在 MNIST 上約 8% 錯誤率

## 自我檢測

1. 為什麼不直接最小化分類錯誤率？
2. 推導 $\frac{\partial}{\partial h_i}\log\sum_j\exp h_j$。
3. 若 $X\in\mathbb{R}^{m\times n}$、 $\theta \in\mathbb{R}^{n\times k}$，寫出 batch 梯度並檢查每一項的形狀。
4. log-sum-exp 技巧為什麼不改變結果？
5. MNIST IDX 檔頭為什麼要用 `>` 指定 big-endian？

<details>
<summary>參考答案</summary>

1. 0-1 損失是分段常數函數，梯度幾乎處處為 0，梯度下降無法運作。
2. $\frac{\exp h_i}{\sum_j\exp h_j} = \text{softmax}(h)_i$。
3. $\frac{1}{m}X^\top(Z - I_y)$： $X^\top \in\mathbb{R}^{n\times m}$、 $Z - I_y\in\mathbb{R}^{m\times k}$ → $n\times k$，與 $\theta$ 同形。
4. $\log\sum_j e^{h_j} = \log\left(e^c\sum_j e^{h_j - c}\right) = c + \log\sum_j e^{h_j - c}$，代數上完全相等，但避免了 $e^{h_j}$ 溢位。
5. IDX 格式規定整數以大端序（最高位元組在前）儲存，而 x86 機器是小端序，不指定會讀出錯誤的數字。

</details>
