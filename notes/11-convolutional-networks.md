# 11 卷積神經網路（CNN）

> 對應講次：Lecture 11「Convolutional Networks」
> 對應作業：HW4（`Conv` op、`nn.Conv`、`Flip`、`Dilate`、ResNet-9 on CIFAR-10）

## 學習目標

- 理解全連接網路處理影像的問題與卷積的動機
- 掌握多通道卷積的定義，以及「卷積 = 每個像素一個小矩陣乘法」的觀點
- 掌握 padding、stride、pooling、grouped convolution、dilation
- 計算輸出尺寸與參數量
- **推導卷積的反向傳播**：對輸入的伴隨 = 與翻轉卷積核的卷積

---

## 1. 為什麼需要卷積？

### 1.1 全連接網路處理影像的問題

一張 256×256 的 RGB 影像 = 196,608 個輸入。第一層若有 1000 個隱藏單元，權重就有約 **2 億個**。

更根本的問題：
- **參數太多**：容易過擬合、難以訓練
- **沒有利用影像的結構**：把影像平移一個像素，全連接網路看到的是完全不同的輸入
- 沒有利用「**局部性**」：相鄰像素高度相關，遠處像素關聯較弱

### 1.2 卷積的兩個核心性質

1. **局部連接（local connectivity）**：每個輸出只依賴輸入的一個小區域（感受野）
2. **權重共享（weight sharing）**：同一組權重（卷積核）在所有空間位置使用

→ 參數量**大幅減少**，且具有**平移等變性（translation equivariance）**：輸入平移，輸出也跟著平移。

---

## 2. 卷積運算

### 2.1 單通道（2D）

用一個 $k\times k$ 的**卷積核（filter / kernel）** $w$ 在影像 $z$ 上滑動，每個位置做元素乘積和：

$$
y_{ij} = \sum_{a=1}^{k}\sum_{b=1}^{k} z_{i+a-1,\thinspace j+b-1}\  w_{ab}
$$

```
輸入 z (5×5)          卷積核 w (3×3)       輸出 y (3×3)
┌─┬─┬─┬─┬─┐          ┌──┬──┬──┐
│ │ │ │ │ │          │w₁│w₂│w₃│
├─┼─┼─┼─┼─┤    *     ├──┼──┼──┤    =    每個輸出 = 3×3 區域
│ │ │ │ │ │          │w₄│w₅│w₆│         與 w 的內積
├─┼─┼─┼─┼─┤          ├──┼──┼──┤
│ │ │ │ │ │          │w₇│w₈│w₉│
...                  └──┴──┴──┘
```

> 嚴格來說這是**互相關（cross-correlation）**，數學上的卷積要把核翻轉。但深度學習中一律稱為「卷積」，反正核是學出來的，翻不翻沒差。

### 2.2 多通道卷積

實際的網路中，每層有多個**通道（channel）**：
- 輸入 $x \in\mathbb{R}^{h\times w\times c_{\text{in}}}$
- 卷積核 $W \in\mathbb{R}^{c_{\text{in}}\times c_{\text{out}}\times k\times k}$
- 輸出 $z \in\mathbb{R}^{h\times w\times c_{\text{out}}}$

$$
z[:, :, s] = \sum_{r=1}^{c_{\text{in}}} x[:, :, r] \ast W[r, s, :, :]
$$

每個輸出通道 = 所有輸入通道各自卷積後相加。

### 2.3 更好的觀點：「矩陣–向量」形式

把每個空間位置的通道向量 $x[i, j, :]\in\mathbb{R}^{c_{\text{in}}}$ 看成一個「像素向量」，把 $W[:, :, a, b]\in\mathbb{R}^{c_{\text{in}}\times c_{\text{out}}}$ 看成一個**小矩陣**：

$$
z[i, j, :] = \sum_{a, b} W[:, :, a, b]^\top\  x[i + a, j + b, :]
$$

**卷積 = 在每個空間位置，把鄰近 $k\times k$ 個像素向量各乘上一個 $c_{\text{in}}\times c_{\text{out}}$ 矩陣再相加。**

這個觀點直接導向第 14 章的高效實作（把卷積變成矩陣乘法）。

### 2.4 參數量與計算量

- 參數： $c_{\text{in}}\cdot c_{\text{out}}\cdot k^2$（+ $c_{\text{out}}$ 個偏差），**與影像大小無關**
- 乘加次數： $h_{\text{out}}\cdot w_{\text{out}}\cdot c_{\text{in}}\cdot c_{\text{out}}\cdot k^2$

例： $3\times3$ 卷積、64 → 128 通道： $64\times128\times9 = 73{,}728$ 個參數。

---

## 3. 卷積的變化

### 3.1 Padding

不補零時，輸出每邊縮小 $\lfloor k/2\rfloor$。**對奇數 $k$，補 $(k-1)/2$ 個零**可讓輸出與輸入同大小（"same" padding）。

### 3.2 Stride 與 Pooling（降採樣）

- **Stride $s$**：卷積核每次移動 $s$ 格，輸出大小約變為 $1/s$
- **Pooling**：在 $k\times k$ 區域取 max（max pooling）或平均（average pooling），通常 stride = $k$
- **Global average pooling**：把整張特徵圖平均成一個向量（分類網路的最後常用）

**輸出尺寸公式**：

$$
h_{\text{out}} = \left\lfloor\frac{h_{\text{in}} + 2p - k}{s}\right\rfloor + 1
$$

（有 dilation $d$ 時，有效核大小為 $d(k-1)+1$。）

### 3.3 Grouped Convolution 與 Depthwise Convolution

把輸入與輸出通道分成 $G$ 組，每組只與對應的組連接：
- 參數量與計算量減為 $1/G$
- **Depthwise convolution**： $G = c_{\text{in}} = c_{\text{out}}$，每個通道獨立卷積；搭配 $1\times1$ 卷積（pointwise）形成 **depthwise separable convolution**（MobileNet、ConvNeXt）

### 3.4 Dilation（空洞卷積）

在卷積核的元素間插入間隔，擴大感受野而不增加參數。常用於語意分割（DeepLab）與 WaveNet。

### 3.5 感受野（Receptive Field）

疊加 $L$ 層 $3\times3$ 卷積（stride 1），感受野為 $(2L + 1)\times(2L+1)$。加入 stride / pooling 可以讓感受野更快擴大。

---

## 4. 卷積的反向傳播 ⭐

要把卷積放進自動微分框架，需要定義 VJP：給定 $\bar{v} = \partial\ell/\partial v$（ $v = \text{conv}(x, W)$），求 $\bar{x}$ 與 $\bar{W}$。

### 4.1 1D 卷積的矩陣形式

輸入 $x \in\mathbb{R}^5$（已 padding 成 $[0, x_1, \dots, x_5, 0]$）、核 $w\in\mathbb{R}^3$、輸出 $z\in\mathbb{R}^5$：

$$
\begin{bmatrix}z_1\cr z_2\cr z_3\cr z_4\cr z_5\end{bmatrix} =
\underbrace{\begin{bmatrix}
w_2 & w_3 & 0 & 0 & 0 \cr
w_1 & w_2 & w_3 & 0 & 0 \cr
0 & w_1 & w_2 & w_3 & 0 \cr
0 & 0 & w_1 & w_2 & w_3 \cr
0 & 0 & 0 & w_1 & w_2
\end{bmatrix}}_{\hat{W}}
\begin{bmatrix}x_1\cr x_2\cr x_3\cr x_4\cr x_5\end{bmatrix}
$$

### 4.2 對輸入的伴隨

由矩陣乘法的 VJP（第 04 章）：

$$
\bar{x} = \hat{W}^\top\bar{v}, \qquad
\hat{W}^\top = \begin{bmatrix}
w_2 & w_1 & 0 & 0 & 0 \cr
w_3 & w_2 & w_1 & 0 & 0 \cr
0 & w_3 & w_2 & w_1 & 0 \cr
0 & 0 & w_3 & w_2 & w_1 \cr
0 & 0 & 0 & w_3 & w_2
\end{bmatrix}
$$

**$\hat{W}^\top$ 正好是用翻轉的核 $[w_3, w_2, w_1]$ 做卷積的矩陣！**

$$
\boxed{\bar{x} = \text{conv}(\bar{v}, \text{flip}(W))}
$$

多通道 2D 時：把核在空間上翻轉（ $k\times k$ 兩個軸都翻），並**交換輸入/輸出通道**（ $W$ 的形狀 $c_{\text{in}}\times c_{\text{out}}$ 轉置）。Padding 要調整成 $k - 1 - p$。

**Stride > 1 時**：先把 $\bar{v}$ 做 **dilate**（在元素間插入 $s-1$ 個 0）還原成 stride 1 的大小，再做上述卷積。這就是 HW4 中 `Dilate` / `UnDilate` 運算的用途。

### 4.3 對卷積核的伴隨

換個角度，把卷積寫成「輸入構成的矩陣 × 核向量」：

$$
\begin{bmatrix}z_1\cr z_2\cr z_3\cr z_4\cr z_5\end{bmatrix} =
\underbrace{\begin{bmatrix}
0 & x_1 & x_2 \cr
x_1 & x_2 & x_3 \cr
x_2 & x_3 & x_4 \cr
x_3 & x_4 & x_5 \cr
x_4 & x_5 & 0
\end{bmatrix}}_{\hat{X}}
\begin{bmatrix}w_1\cr w_2\cr w_3\end{bmatrix}
$$

$$
\boxed{\bar{w} = \hat{X}^\top\bar{v}}
$$

$\hat{X}$ 就是 **im2col** 矩陣（第 14 章）。在多通道 2D 情形下， $\bar{W}$ 也可以表示成「輸入與 $\bar{v}$ 的卷積」（把 batch 維當作通道維、適當 permute）。

> 實作提示（HW4）：與其推導複雜的 im2col 轉置，常見的做法是**用 Conv 本身 + permute/flip/dilate 組合出梯度**，讓梯度也是計算圖的一部分（擴展計算圖）。

---

## 5. 典型 CNN 架構：ResNet-9（HW4）

```
ConvBN(3→16, k=7, s=4) → ConvBN(16→32, k=3, s=2)
→ Residual( ConvBN(32→32, k=3) → ConvBN(32→32, k=3) )
→ ConvBN(32→64, k=3, s=2) → ConvBN(64→128, k=3, s=2)
→ Residual( ConvBN(128→128, k=3) → ConvBN(128→128, k=3) )
→ Flatten → Linear(128→128) → ReLU → Linear(128→10)

ConvBN = Conv → BatchNorm2d → ReLU
```

（具體配置以作業為準。）在 CIFAR-10 上，用 Needle 訓練幾個 epoch 即可達到不錯的準確率——**用自己寫的框架！**

### 5.1 BatchNorm2d

對 $(N, C, H, W)$ 的激活，對**每個通道**在 $N\times H\times W$ 個值上計算平均與變異數。實作上可以把 $(N, C, H, W)$ permute 成 $(N, H, W, C)$、reshape 成 $(NHW, C)$，重用 BatchNorm1d。

---

## 重點整理

- 卷積 = 局部連接 + 權重共享 → 參數少、平移等變
- 多通道： $z[:,:,s] = \sum_r x[:,:,r] \ast W[r,s,:,:]$；等價於每個位置做 $k^2$ 個小矩陣乘法再加總
- 參數量 $c_{\text{in}}c_{\text{out}}k^2$，與影像大小無關
- 輸出尺寸 $\lfloor(h + 2p - k)/s\rfloor + 1$
- 變化：padding、stride、pooling、grouped/depthwise、dilation
- **反向傳播**： $\bar{x} = \text{conv}(\bar{v}, \text{flip}(W))$（交換通道、調整 padding、stride 時先 dilate）； $\bar{W} = \hat{X}^\top\bar{v}$

## 自我檢測

1. 輸入 $32\times32\times3$，經過 $5\times5$ 卷積、16 個輸出通道、padding 2、stride 1，輸出形狀與參數量為何？
2. 同上但 stride 2、padding 0，輸出形狀為何？
3. 為什麼卷積對輸入的梯度是「與翻轉核的卷積」？
4. Depthwise separable convolution 相較標準卷積節省多少計算（ $k = 3$, $c_{\text{in}} = c_{\text{out}} = 256$）？
5. 疊 5 層 $3\times3$ 卷積（stride 1）的感受野多大？

<details>
<summary>參考答案</summary>

1. 輸出 $32\times32\times16$；參數 $3\times16\times25 + 16 = 1216$。
2. $\lfloor(32 - 5)/2\rfloor + 1 = 14$ → $14\times14\times16$。
3. 卷積可寫成帶狀矩陣 $\hat{W}$ 乘以輸入；VJP 是 $\hat{W}^\top\bar{v}$，而 $\hat{W}^\top$ 的每一列恰好是核的反序，等價於與翻轉核做卷積。
4. 標準： $c_{\text{in}}c_{\text{out}}k^2 = 256\cdot256\cdot9$；可分離： $c_{\text{in}}k^2 + c_{\text{in}}c_{\text{out}} = 256\cdot9 + 256\cdot256$。比值約 $\frac{1}{c_{\text{out}}} + \frac{1}{k^2} \approx 0.115$，約節省 8.7 倍。
5. $11\times11$。

</details>

## 延伸閱讀

- Dumoulin & Visin (2016). *A guide to convolution arithmetic for deep learning*（含大量圖解）
- He et al. (2016). *Deep Residual Learning for Image Recognition*
- CS231n: *Convolutional Neural Networks*
