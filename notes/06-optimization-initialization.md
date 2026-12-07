# 06 全連接網路、最佳化與初始化

> 對應講次：Lecture 6「Optimization」（2022 版：Fully Connected Networks, Optimization, Initialization）
> 對應作業：HW2（`init` 模組、`optim.SGD`、`optim.Adam`）

## 學習目標

- 寫出含偏差項的全連接網路的 batch 形式，理解廣播的角色
- 理解梯度下降的收斂行為與條件數（conditioning）
- 理解 Newton 法、Momentum、Nesterov、Adam 的更新式與直覺
- **推導 Kaiming 初始化**：為什麼 ReLU 網路用 $\sigma^2 = 2/n$
- 理解初始化對深度網路訓練的決定性影響

---

## 1. 全連接網路（含偏差）

$$
\begin{aligned}
z_{i+1} &= \sigma_i(W_i^\top z_i + b_i), \quad i = 1, \dots, L \cr
h_\theta(x) &= z_{L+1}, \quad z_1 = x
\end{aligned}
$$

參數 $\theta = \lbrace W_{1:L}, b_{1:L}\rbrace$， $W_i\in\mathbb{R}^{n_i\times n_{i+1}}$、 $b_i\in\mathbb{R}^{n_{i+1}}$。

### 1.1 Batch 矩陣形式

$$
Z_{i+1} = \sigma_i(Z_iW_i + \mathbf{1}b_i^\top)
$$

$\mathbf{1}b_i^\top$ 把偏差複製到每一列。實務上**不會真的建立 $\mathbf{1}b^\top$ 矩陣**，而是用**廣播（broadcasting）**：

```python
Z = sigma(Z @ W + b.reshape((1, n_out)).broadcast_to((batch, n_out)))
```

> 💡 廣播不複製資料（在 NDArray 中透過 stride = 0 實現，見第 13 章），但**梯度要沿廣播軸加總**（第 04 章）。在 Needle 中需要**顯式**呼叫 `broadcast_to`，因為自動廣播會讓梯度計算的形狀推導變複雜。

### 1.2 需要決定的問題

1. 怎麼選網路的寬度與深度？
2. 怎麼最佳化參數？
3. 怎麼初始化權重？
4. 怎麼讓最佳化「容易」？（→ 第 08 章：正規化、殘差）

---

## 2. 最佳化演算法

### 2.1 梯度下降

$$
\theta_{t+1} = \theta_t - \alpha\nabla_\theta f(\theta_t)
$$

**以二次函數為例**： $f(\theta) = \frac{1}{2}\theta^\top P\theta + q^\top\theta$， $P$ 正定。

- 學習率太小 → 收斂很慢
- 學習率太大 → 在陡峭方向震盪甚至發散
- **條件數** $\kappa = \lambda_{\max}(P)/\lambda_{\min}(P)$ 越大，等高線越「扁長」，梯度下降越慢——在陡峭方向必須用小步長，但平坦方向就前進得很慢

### 2.2 Newton 法

用二階資訊（Hessian）修正方向：

$$
\theta_{t+1} = \theta_t - \alpha\left(\nabla^2_\theta f(\theta_t)\right)^{-1}\nabla_\theta f(\theta_t)
$$

- 對二次函數， $\alpha = 1$ 時**一步就到最佳解**
- 等價於在當前點用二階泰勒展開近似，然後跳到近似的最小值

**為什麼深度學習不用？**
1. Hessian 是 $n\times n$（ $n$ = 參數數），百萬參數時有 $10^{12}$ 個元素，無法儲存與求逆
2. 非凸問題中 Hessian 可能不正定，Newton 方向可能錯誤
3. 隨機（mini-batch）版本的 Newton 法效果不好

（擬牛頓法如 L-BFGS、或 Shampoo、K-FAC 等近似二階方法是研究中的方向。）

### 2.3 動量（Momentum）

累積過去梯度的**指數移動平均**：

$$
\begin{aligned}
u_{t+1} &= \beta u_t + (1-\beta)\nabla_\theta f(\theta_t) \cr
\theta_{t+1} &= \theta_t - \alpha u_{t+1}
\end{aligned}
$$

- $\beta \in [0, 1)$，常用 0.9
- 直覺：像一顆有慣性的球——在一致的方向上加速，在震盪的方向上互相抵消
- 能在「陡峭但震盪」的方向上平滑更新

> 注意：有些實作（PyTorch）用 $u_{t+1} = \beta u_t + \nabla f$（沒有 $1-\beta$），只差一個縮放，等價於調整學習率。**HW2 使用 $(1-\beta)$ 的版本。**

**無偏動量（Unbiasing）**： $u_0 = 0$ 時，前幾步的 $u_t$ 偏小。修正：

$$
\theta_{t+1} = \theta_t - \frac{\alpha\thinspace u_{t+1}}{1 - \beta^{t+1}}
$$

### 2.4 Nesterov 動量

在「**往前看一步**」的位置計算梯度：

$$
\begin{aligned}
u_{t+1} &= \beta u_t + (1-\beta)\nabla_\theta f(\theta_t - \alpha u_t) \cr
\theta_{t+1} &= \theta_t - \alpha u_{t+1}
\end{aligned}
$$

在凸問題上有更好的理論收斂速率；實務上有時更好。

### 2.5 Adam（Adaptive Moment Estimation）

不同參數的梯度尺度可能差很多。Adam 對每個參數**自適應**地縮放學習率：

$$
\begin{aligned}
u_{t+1} &= \beta_1 u_t + (1-\beta_1)\nabla_\theta f(\theta_t) & \text{（一階動量）}\cr
v_{t+1} &= \beta_2 v_t + (1-\beta_2)\left(\nabla_\theta f(\theta_t)\right)^2 & \text{（二階動量，逐元素平方）}\cr
\hat{u}_{t+1} &= u_{t+1}/(1-\beta_1^{t+1}), \quad \hat{v}_{t+1} = v_{t+1}/(1-\beta_2^{t+1}) & \text{（偏差修正）}\cr
\theta_{t+1} &= \theta_t - \alpha\thinspace\hat{u}_{t+1}/(\sqrt{\hat{v}_{t+1}} + \epsilon)
\end{aligned}
$$

- 預設 $\beta_1 = 0.9$、 $\beta_2 = 0.999$、 $\epsilon = 10^{-8}$
- 對梯度尺度不敏感（大致等於每步移動 $\alpha$ 的量級）
- **Weight decay 的兩種寫法**：
  - L2 正則化：把 $\lambda\theta$ 加進梯度再做 Adam（HW2 的作法：`grad = p.grad.data + wd * p.data`）
  - **AdamW**：weight decay 不經過自適應縮放，直接 $\theta \leftarrow \theta - \alpha\lambda\theta$（大模型訓練的標準）

> 「Adam 是否比 SGD 好」至今仍有爭論：Adam 收斂快、對超參數較不敏感；SGD + momentum 在影像分類上常泛化更好；Transformer 訓練幾乎都用 Adam(W)。

### 2.6 隨機梯度下降的雜訊

SGD 用 mini-batch 估計梯度，引入雜訊：
- 每步便宜很多 → 同樣時間內可以走更多步
- 雜訊有助於**逃離鞍點與尖銳的局部極小值** → 可能泛化更好

### 2.7 ⚠️ 不要相信 2D 視覺化

課堂上的提醒：在 2D 玩具函數上畫最佳化軌跡很直觀，但**高維非凸的深度學習損失地形與 2D 圖完全不同**。最佳化器的實際表現要靠實驗判斷。

---

## 3. 初始化（Initialization）⭐

### 3.1 全零初始化？

若 $W_i = 0$：所有隱藏單元的輸出相同（或 ReLU 下全為 0），梯度也相同（或為 0）→ **對稱性無法打破，網路學不動**。

### 3.2 隨機初始化：變異數很重要

$W_i \sim \mathcal{N}(0, \sigma^2 I)$。實驗：50 層、每層 100 個單元的 ReLU 網路，在 MNIST 上看前向激活值的範數與反向梯度的範數隨層數的變化：

| $\sigma^2$ | 激活值範數 | 梯度範數 |
|---|---|---|
| $1/n$ | 逐層**指數衰減**，深層趨近 0 | 消失 |
| $2/n$ | 大致**維持不變** | 穩定 |
| $3/n$ | 逐層**指數爆炸** | 爆炸 |

**錯誤的初始化，網路根本無法訓練。**

### 3.3 推導：Kaiming（He）初始化

考慮 $z_{i+1} = \text{ReLU}(W_i^\top z_i)$， $z_i \in\mathbb{R}^n$， $W_i$ 的元素 i.i.d. $\mathcal{N}(0, \sigma^2)$，與 $z_i$ 獨立。

**Step 1：線性部分**。令 $a = W_i^\top z_i$，每個分量 $a_j = \sum_{k=1}^n W_{kj}z_k$：

$$
\mathbb{E}[a_j] = 0, \qquad \mathbb{E}[a_j^2] = \sum_{k=1}^{n}\mathbb{E}[W_{kj}^2]\thinspace\mathbb{E}[z_k^2] = n\sigma^2\thinspace\mathbb{E}[z_k^2]
$$

（交叉項因 $W$ 獨立且平均 0 而消失。）

**Step 2：ReLU**。 $a_j$ 對稱分布於 0，ReLU 把一半設為 0：

$$
\mathbb{E}[\text{ReLU}(a_j)^2] = \frac{1}{2}\mathbb{E}[a_j^2] = \frac{1}{2}n\sigma^2\thinspace\mathbb{E}[z_k^2]
$$

**Step 3：保持二階矩不變**。要 $\mathbb{E}[z_{i+1}^2] = \mathbb{E}[z_i^2]$：

$$
\frac{1}{2}n\sigma^2 = 1 \quad\Rightarrow\quad \boxed{\sigma^2 = \frac{2}{n}}
$$

同樣的論證套用在反向傳播的梯度上（用 $n_{\text{out}}$）。

### 3.4 常見初始化公式（HW2 的 `init` 模組）

| 名稱 | 分布 | 參數 | 適用 |
|---|---|---|---|
| Xavier uniform | $\mathcal{U}(-a, a)$ | $a = \text{gain}\sqrt{\frac{6}{\text{fan\_in} + \text{fan\_out}}}$ | tanh / sigmoid / 線性 |
| Xavier normal | $\mathcal{N}(0, \text{std}^2)$ | $\text{std} = \text{gain}\sqrt{\frac{2}{\text{fan\_in}+\text{fan\_out}}}$ | 同上 |
| Kaiming uniform | $\mathcal{U}(-\text{bound}, \text{bound})$ | $\text{bound} = \text{gain}\sqrt{\frac{3}{\text{fan\_in}}}$，ReLU 時 $\text{gain} = \sqrt{2}$ | ReLU |
| Kaiming normal | $\mathcal{N}(0, \text{std}^2)$ | $\text{std} = \frac{\text{gain}}{\sqrt{\text{fan\_in}}}$ | ReLU |

（均勻分布 $\mathcal{U}(-a, a)$ 的變異數是 $a^2/3$，所以 Kaiming uniform 的 $\text{bound}^2/3 = 2/\text{fan\_in}$ ✅。）

### 3.5 權重在訓練中「動得很少」

一個令人驚訝的觀察：對於夠寬的網路，訓練前後權重的**相對變化很小**（ $\Vert W_{\text{final}} - W_{\text{init}}\Vert/\Vert W_{\text{init}}\Vert$ 很小）。
- 這表示**初始化決定了最佳化從哪裡開始，也大幅影響最後停在哪裡**
- 理論上與 Neural Tangent Kernel（NTK）的「lazy training」相關
- 因此初始化不只是「讓訓練能開始」，而是對最終模型有實質影響

---

## 4. 學習率排程

- **Step decay**：每隔幾個 epoch 乘以 0.1
- **Cosine decay**： $\alpha_t = \alpha_{\min} + \frac{1}{2}(\alpha_{\max}-\alpha_{\min})(1 + \cos(\pi t/T))$
- **Warmup**：前幾百到幾千步從 0 線性增加到 $\alpha_{\max}$（Adam + Transformer 幾乎必備：一開始 $v_t$ 估計不準，步伐可能太大）
- **One-cycle / linear decay**

---

## 5. 實作優化器的骨架（虛擬碼）

```
Optimizer.step():
    對每個參數 p（跳過 p.grad 為 None 者）：
        g ← p.grad 的數值 + weight_decay × p 的數值        # L2 正則化
        更新該參數的狀態（動量 u、或 Adam 的 m, v, t）       # 狀態只存「數值」，不存計算圖
        p 的數值 ← p 的數值 − lr × （更新方向）              # 只改數值，不建立新節點
```

完整可執行的 SGD（momentum、weight decay）與 Adam 實作見 [`code/mini_needle.py`](../code/mini_needle.py)（介面與作業不同）。

HW2 的檢查重點：
- 全程使用 `.data`，避免建立計算圖（第 05 章 §4）
- **dtype 要維持 float32**（`self.lr * u` 可能升級成 float64）
- Adam 的 `t` 在每次 `step()` 開頭加 1，偏差修正要用更新後的 `t`

---

## 重點整理

- 全連接網路的偏差用廣播實現；Needle 中要顯式 `broadcast_to`
- 梯度下降受條件數影響；Newton 法一步到位但在 DL 中不可行
- Momentum：梯度的指數移動平均；Nesterov：在前瞻點算梯度
- Adam：一階 + 二階動量 + 偏差修正；AdamW 解耦 weight decay
- **Kaiming 初始化 $\sigma^2 = 2/n$**：讓 ReLU 網路的激活值與梯度在各層維持相同尺度
- 錯誤的初始化變異數 → 激活/梯度指數消失或爆炸
- 權重在訓練中相對變化小 → 初始化影響深遠

## 自我檢測

1. 為什麼全零初始化會讓網路學不動？
2. 若激活函數是恆等函數（線性網路），保持變異數不變的 $\sigma^2$ 是多少？
3. Kaiming uniform 的 bound 為什麼是 $\sqrt{6/\text{fan\_in}}$（gain=√2 時）？
4. Adam 的偏差修正解決了什麼問題？若不修正，前幾步會怎樣？
5. 二次函數 $f(\theta) = \frac{1}{2}\theta^\top P\theta$， $P = \text{diag}(100, 1)$，梯度下降的學習率上限大約是多少？

<details>
<summary>參考答案</summary>

1. 所有神經元的輸出與梯度完全相同，更新後仍相同，等價於只有一個神經元（ReLU 時甚至梯度全為 0）。
2. 沒有 ReLU 砍掉一半， $n\sigma^2 = 1 \Rightarrow \sigma^2 = 1/n$。
3. $\text{bound} = \sqrt{2}\cdot\sqrt{3/\text{fan\_in}} = \sqrt{6/\text{fan\_in}}$；均勻分布變異數 $\text{bound}^2/3 = 2/\text{fan\_in}$，與 Kaiming normal 相同。
4. $u_0 = v_0 = 0$ 使前幾步的動量估計偏向 0。不修正時， $v$ 偏小會讓 $\hat{u}/\sqrt{v}$ 的比例失真（兩者偏差程度不同， $\beta_2$ 更接近 1 使 $v$ 偏差更嚴重），可能導致初期步伐過大。
5. 更新 $\theta \leftarrow (I - \alpha P)\theta$，收斂需 $|1 - \alpha\lambda_i| \lt  1$，即 $\alpha \lt  2/\lambda_{\max} = 0.02$；此時平坦方向每步只縮小 $1 - 0.02 = 0.98$，收斂很慢。

</details>

## 延伸閱讀

- He et al. (2015). *Delving Deep into Rectifiers*（Kaiming 初始化）
- Glorot & Bengio (2010). *Understanding the difficulty of training deep feedforward neural networks*
- Kingma & Ba (2015). *Adam*；Loshchilov & Hutter (2019). *Decoupled Weight Decay Regularization*（AdamW）
- Goh (2017). *Why Momentum Really Works*（Distill，互動式圖解）
