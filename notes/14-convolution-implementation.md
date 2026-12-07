# 14 卷積實作：從七層迴圈到 im2col

> 對應講次：Lecture 14「Convolutions Network Implementation」（notebook：convolution implementation）
> 對應作業：HW4（`Conv`、`Flip`、`Dilate`、`UnDilate` 運算子，`nn.Conv`、ResNet9 on CIFAR-10）

## 學習目標

- 理解 Needle 採用的卷積資料佈局（NHWC + `K×K×C_in×C_out`）
- 從最直接的 7 層迴圈出發，逐步改寫成「多次矩陣乘法」與「一次大矩陣乘法（im2col）」
- **用 strides 技巧在不複製資料的情況下建立 im2col 矩陣**
- 理解 padding、stride 如何整合進去
- 理解卷積反向傳播所需的 `flip` 與 `dilate` 運算，以及它們如何把反向傳播「也變成卷積」

---

## 1. 資料佈局（Layout）

| 張量 | Needle / 本章 | PyTorch 預設 |
|---|---|---|
| 輸入 $Z$ | `N × H × W × C_in`（NHWC） | `N × C_in × H × W`（NCHW） |
| 權重 $W$ | `K × K × C_in × C_out` | `C_out × C_in × K × K` |
| 輸出 | `N × H' × W' × C_out` | `N × C_out × H' × W'` |

為什麼 Needle 選 NHWC？因為**通道維度在最後、在記憶體中連續**，於是「固定一個像素位置、對所有輸入通道做內積」恰好是一次連續記憶體上的矩陣乘法，方便後面的改寫。（cuDNN 在 Tensor Core 上也偏好 NHWC。）

> HW4 的 `nn.Conv` 模組對外接受 NCHW（與 PyTorch 一致），內部先 transpose 成 NHWC 再呼叫 `ops.conv`，最後轉回來。

輸出尺寸（padding $P$、stride $S$）：

$$
H' = \left\lfloor\frac{H + 2P - K}{S}\right\rfloor + 1
$$

本章先討論 $P = 0, S = 1$ 的情況， $H' = H - K + 1$。

---

## 2. 版本一：最直接的迴圈

$$
\text{out}[n, y, x, c_o] = \sum_{i=0}^{K-1}\sum_{j=0}^{K-1}\sum_{c_i=0}^{C_{in}-1} Z[n, y+i, x+j, c_i]\cdot W[i, j, c_i, c_o]
$$

（深度學習的「卷積」其實是**互相關（cross-correlation）**，沒有翻轉 kernel。）

```python
def conv_naive(Z, W):
    N, H, W_, C_in = Z.shape
    K, _, _, C_out = W.shape
    out = np.zeros((N, H - K + 1, W_ - K + 1, C_out))
    for n in range(N):
        for c_in in range(C_in):
            for c_out in range(C_out):
                for y in range(H - K + 1):
                    for x in range(W_ - K + 1):
                        for i in range(K):
                            for j in range(K):
                                out[n, y, x, c_out] += Z[n, y+i, x+j, c_in] * W[i, j, c_in, c_out]
    return out
```

7 層迴圈，正確但在 Python 中**極慢**（課堂示範：小例子就要好幾秒），而且完全沒有利用到第 10 章討論的向量化與快取分塊。

---

## 3. 版本二：對 kernel 位置迴圈，每次做一次矩陣乘法 ⭐

觀察：固定 kernel 位置 $(i, j)$，

$$
\text{out}[n, y, x, :] \mathrel{+}= Z[n, y+i, x+j, :] \cdot W[i, j, :, :]
$$

右邊對所有 $(n, y, x)$ 而言，就是把 `Z` 的一個**平移後的切片** `(N, H', W', C_in)` 乘上 `(C_in, C_out)` 的矩陣。

```python
def conv_matmul(Z, W):
    N, H, W_, C_in = Z.shape
    K, _, _, C_out = W.shape
    out = np.zeros((N, H - K + 1, W_ - K + 1, C_out))
    for i in range(K):
        for j in range(K):
            out += Z[:, i:i + H - K + 1, j:j + W_ - K + 1, :] @ W[i, j]
    return out
```

- 只剩 $K^2$ 次迴圈（例如 $3\times3$ 就是 9 次），每次是一個大型批次矩陣乘法 `(N·H'·W', C_in) × (C_in, C_out)`
- 不需要額外記憶體（除了輸出）
- 在 Needle 中，切片後的 `Z` 不是緊湊的，`@` 之前需要 compact；這相當於每次複製 $N H' W' C_{in}$ 個元素，總共 $K^2$ 次

課堂示範：相對 7 層迴圈有數個數量級的加速，與 PyTorch 結果一致。

---

## 4. 版本三：im2col —— 一次超大矩陣乘法 ⭐⭐

### 4.1 想法

把每個輸出位置 $(n, y, x)$ 需要的 $K\times K\times C_{in}$ 個輸入值「攤平成一列」，組成矩陣：

$$
\underbrace{\hat Z}_{(N H' W') \times (K K C_{in})} \ \cdot\  \underbrace{\hat W}_{(K K C_{in}) \times C_{out}} = \underbrace{\text{out}}_{(N H' W')\times C_{out}}
$$

$\hat W$ 就是 `W.reshape(K*K*C_in, C_out)`。關鍵是如何建出 $\hat Z$。

### 4.2 一維範例建立直覺

輸入 $z = [a, b, c, d, e]$（長度 5），kernel 長度 3：

$$
\hat z = \begin{bmatrix} a & b & c\cr b & c & d\cr c & d & e\end{bmatrix}
$$

每一列是一個滑動窗口。注意：**$\hat z$ 中相鄰的列在原陣列中只相差 1 個元素，同一列中相鄰的元素也只相差 1 個元素**。

所以 $\hat z$ 可以用 strides `(1, 1)`、shape `(3, 3)` 從原陣列**直接檢視**（不複製）得到！

```python
z = np.arange(5.)
np.lib.stride_tricks.as_strided(z, shape=(3, 3), strides=(8, 8))   # float64 一個元素 8 bytes
# array([[0., 1., 2.],
#        [1., 2., 3.],
#        [2., 3., 4.]])
```

### 4.3 二維、多通道、批次：6 維檢視

設 `Z` 緊湊、shape `(N, H, W, C_in)`、strides（元素數）`(Ns, Hs, Ws, Cs)`。我們要的 6 維檢視：

$$
\text{shape} = (N,\  H',\  W',\  K,\  K,\  C_{in}), \qquad
\text{strides} = (Ns,\  Hs,\  Ws,\  Hs,\  Ws,\  Cs)
$$

逐維解讀：

| 維度 | 意義 | 移動一格時記憶體跳多少 |
|---|---|---|
| 0 | 第幾張圖 $n$ | `Ns` |
| 1 | 輸出列 $y$ | 往下一列 = `Hs` |
| 2 | 輸出行 $x$ | 往右一行 = `Ws` |
| 3 | kernel 內的列偏移 $i$ | 也是往下一列 = `Hs` |
| 4 | kernel 內的行偏移 $j$ | 也是往右一行 = `Ws` |
| 5 | 輸入通道 $c_i$ | `Cs` |

驗證：元素 $(n, y, x, i, j, c)$ 的位址 = $n\thinspace Ns + (y+i)\thinspace Hs + (x+j)\thinspace Ws + c\thinspace Cs$，正好是 $Z[n, y+i, x+j, c]$ ✅

```python
def conv_im2col(Z, W):
    N, H, W_, C_in = Z.shape
    K, _, _, C_out = W.shape
    Ns, Hs, Ws, Cs = Z.strides                      # NumPy strides 單位是 bytes
    inner_dim = K * K * C_in
    A = np.lib.stride_tricks.as_strided(
            Z, shape=(N, H - K + 1, W_ - K + 1, K, K, C_in),
            strides=(Ns, Hs, Ws, Hs, Ws, Cs))
    A = A.reshape(-1, inner_dim)                    # ← 這一步才真的複製（compact）
    out = A @ W.reshape(-1, C_out)
    return out.reshape(N, H - K + 1, W_ - K + 1, C_out)
```

### 4.4 記憶體代價

`as_strided` 本身不花記憶體，但 `reshape` 成 2D 前必須 compact，產生的 $\hat Z$ 有

$$
N \cdot H' \cdot W' \cdot K^2 \cdot C_{in} \approx K^2 \times \text{原輸入大小}
$$

個元素。 $3\times3$ kernel 就是 **9 倍**記憶體。

| 方法 | 額外記憶體 | 矩陣乘法次數 | 適用 |
|---|---|---|---|
| 7 層迴圈 | 0 | 0（純純量） | 教學用 |
| 對 kernel 位置迴圈 | 每次一個切片 | $K^2$ 次 | 記憶體吃緊時 |
| im2col | $\sim K^2\times$ 輸入 | 1 次（大） | 最常見，配合高度優化的 GEMM |

> 實務上的折衷：**分塊 im2col**（只對一部分空間位置展開）、**隱式 GEMM**（在 GEMM kernel 裡即時計算位址，不實體化 $\hat Z$，cuDNN 的主力做法之一）、Winograd、FFT 卷積。

### 4.5 在 Needle 中

Needle 的 NDArray 有 `as_strided`（第 13 章），所以 im2col 的檢視可以照搬；需要注意：
- Needle 的 strides 單位是**元素**，不是 bytes
- `as_strided` 之後要 `compact()` 才能 reshape 成 2D
- 這些都發生在 `Conv.compute` 裡（直接操作 NDArray），而不是用 Tensor 運算組合——因為 as_strided 檢視沒有對應的 gradient 定義，反向要另外推導

---

## 5. Padding 與 Stride

### 5.1 Padding

先用 `pad` 在 H、W 兩維各補 $P$ 個 0，再做 $P = 0$ 的卷積：

```python
Z_pad = np.pad(Z, ((0, 0), (P, P), (P, P), (0, 0)))
```

（HW4 需要先在 NDArray 實作 `pad`：配置全 0 的新陣列，再用 setitem 把原資料寫到中央。）

### 5.2 Stride

stride $S$ 時，輸出列 $y$ 對應輸入列 $S\cdot y$。在 im2col 檢視中，只要把**第 1、2 維（輸出位置）的 stride 乘上 $S$**：

$$
\text{strides} = (Ns,\  S\cdot Hs,\  S\cdot Ws,\  Hs,\  Ws,\  Cs), \quad
H' = \left\lfloor\frac{H - K}{S}\right\rfloor + 1
$$

kernel 內的偏移（第 3、4 維）仍然是 1 步，因為 kernel 內部是連續取樣的。

---

## 6. 反向傳播：也是卷積

第 11 章推導過（一維為例）：若 $\text{out} = \text{conv}(z, w)$，則

- **對輸入的梯度**：把 $\bar{\text{out}}$ 補零後，與**翻轉（flip）** 的 kernel 做卷積（並交換 $C_{in}$、 $C_{out}$ 的角色）
- **對權重的梯度**：把**輸入**與 $\bar{\text{out}}$ 做卷積（把 batch 維當成要被縮減的「通道」維）

### 6.1 為什麼需要 Flip？

一維、單通道、 $K=3$： $o_y = \sum_i z_{y+i}\thinspace w_i$。則

$$
\frac{\partial \ell}{\partial z_t} = \sum_{y} \bar o_y\thinspace w_{t-y} = \sum_{i} \bar o_{t-i}\thinspace w_i
$$

這是 $\bar o$ 與 $w$ 的**真正卷積**（有翻轉）；寫成深度學習的互相關形式，就是 $\bar o$（兩邊各補 $K-1$ 個 0）與 $\text{flip}(w)$ 做互相關。

**HW4 的 `Flip(axes)` 運算**：沿指定軸反轉。可以用 strides 實作——把該軸的 stride 取負號、offset 移到該軸最後一個元素：

$$
\text{new\_stride}_k = -\text{stride}_k, \qquad \text{new\_offset} = \text{offset} + (\text{shape}_k - 1)\cdot\text{stride}_k
$$

再 `compact()`。Flip 的梯度就是對 out_grad 再 flip 一次（它是自己的反函數）。

### 6.2 為什麼需要 Dilate？

stride $S \gt  1$ 時，前向的輸出「跳過」了一些位置。反向時，要把 $\bar{\text{out}}$ **擴張（dilate）**——在相鄰元素之間插入 $S - 1$ 個 0——讓它回到「stride = 1」的格點上，才能套用上面的公式。

```
dilate([a, b, c], dilation=1)  →  [a, 0, b, 0, c]
```

**HW4 的 `Dilate(axes, dilation)`**：配置全 0 的較大陣列，用帶 step 的切片 setitem 把原值寫入。它的梯度是 **`UnDilate`**（用帶 step 的切片取回），反之亦然。

### 6.3 整體結構（概念）

```
Conv.gradient(out_grad, node):
    X, W = node.inputs
    若 stride > 1：out_grad ← dilate(out_grad, 空間軸, stride - 1)
    X_grad ← conv(out_grad, flip(W, 空間軸) 再交換 in/out 通道軸, padding = K - 1 - P)
    W_grad ← conv(X 調整軸順序, out_grad 調整軸順序, padding = P) 再調整回 W 的軸順序
```

> 這裡只給出結構與每一步的理由；具體要 transpose 哪些軸、padding 的邊界條件，是 HW4 要你自己推導並用梯度檢查驗證的部分。建議先在一維、單通道、無 padding 的情況手算，再推廣。

---

## 7. 程式範例

[`code/conv_im2col.py`](../code/conv_im2col.py)：
- 實作 7 層迴圈、對 kernel 位置迴圈、im2col（`as_strided`）三種卷積，並確認結果一致
- 比較三者的執行時間
- 支援 padding 與 stride 的 im2col 版本
- 一維單通道：以數值梯度驗證「對輸入的梯度 = 補零後與翻轉 kernel 做互相關」
- 二維多通道：用 im2col 的伴隨運算 **col2im**（把每個窗口的梯度 scatter-add 回輸入）求 $\partial\ell/\partial Z$、用 $\hat Z^\top G$ 求 $\partial\ell/\partial W$，並以數值梯度驗證。這是與作業不同的另一條推導路線（作業要求用 flip + dilate + conv 組合），可以拿來當作自己實作時的**數值參考答案**

---

## 重點整理

- Needle 用 NHWC 佈局，權重 `K×K×C_in×C_out`，通道在最後方便矩陣乘法
- 卷積 = 對 kernel 位置迴圈的 $K^2$ 次矩陣乘法，或一次 im2col 大矩陣乘法
- **im2col 檢視**：shape `(N, H', W', K, K, C_in)`、strides `(Ns, Hs, Ws, Hs, Ws, Cs)`；檢視免費，compact 才付出 $K^2$ 倍記憶體
- stride $S$：輸出位置維的 stride 乘 $S$；padding：先 pad 再卷積
- 反向傳播仍是卷積：需要 **flip**（梯度對應真卷積）與 **dilate**（處理 stride）

## 自我檢測

1. 為什麼 NHWC 比 NCHW 更適合「對 kernel 位置迴圈 + 矩陣乘法」的寫法？
2. 輸入 `(N, H, W, C) = (2, 8, 8, 3)` 的緊湊 float32 陣列， $K = 3$，寫出 im2col 檢視的 shape 與 strides（以元素為單位）。
3. 上題中 compact 後的 $\hat Z$ 有多少元素？是原輸入的幾倍？
4. 為什麼 im2col 的 kernel 偏移維（第 3、4 維）在 stride $S\gt 1$ 時 stride 不變？
5. 一維： $z = [z_0, \dots, z_4]$、 $w = [w_0, w_1, w_2]$，寫出 $\partial\ell/\partial z_2$，並說明它為什麼對應翻轉後的 kernel。

<details>
<summary>參考答案</summary>

1. 通道在最後且連續，`Z[:, i:…, j:…, :]` 可以直接視為 `(N·H'·W', C_in)` 的矩陣與 `W[i, j]`（`C_in × C_out`）相乘，內積維在記憶體中連續。
2. 原 strides `(192, 24, 3, 1)`；檢視 shape `(2, 6, 6, 3, 3, 3)`、strides `(192, 24, 3, 24, 3, 1)`。
3. $2\cdot6\cdot6\cdot27 = 1944$；原輸入 $2\cdot8\cdot8\cdot3 = 384$，約 5.06 倍（邊界使得比 $K^2=9$ 小；當 $H \gg K$ 時趨近 9 倍）。
4. stride 只決定「輸出位置之間」在輸入上的跳距；同一個窗口內 kernel 仍然是逐像素連續取樣。
5. $o_y = \sum_i z_{y+i}w_i$， $y\in\lbrace0,1,2\rbrace$。 $z_2$ 出現在 $o_0$（ $i=2$）、 $o_1$（ $i=1$）、 $o_2$（ $i=0$）： $\partial\ell/\partial z_2 = \bar o_0 w_2 + \bar o_1 w_1 + \bar o_2 w_0$。 $\bar o$ 的索引遞增時 $w$ 的索引遞減，所以以互相關形式表示時 kernel 是翻轉的 $[w_2, w_1, w_0]$。

</details>

## 延伸閱讀

- Chellapilla et al., *High Performance Convolutional Neural Networks for Document Processing*（2006，im2col 的早期使用）
- Lavin & Gray, *Fast Algorithms for Convolutional Neural Networks*（2015，Winograd）
- Dumoulin & Visin, *A guide to convolution arithmetic for deep learning*（2016，padding/stride/transposed conv 的圖解）
