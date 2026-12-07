# 04 自動微分（Automatic Differentiation）

> 對應講次：Lecture 4「Automatic Differentiation」
> 對應作業：HW1（`find_topo_sort`、`compute_gradient_of_variables`、各 Op 的 `gradient`）

## 學習目標

- 比較三種微分方法：數值微分、符號微分、自動微分
- 理解計算圖（computational graph）
- **手算**前向模式與反向模式自動微分
- 理解多路徑時的**部分伴隨**（partial adjoint）相加
- 理解「**擴展計算圖**」的反向模式 AD 與傳統 backprop 的差別
- 將反向模式 AD 推廣到張量與資料結構

---

## 1. 為什麼需要自動微分？

回顧 ML 三要素的第三項：最佳化需要計算 $\nabla_\theta\ell(h_\theta(x), y)$。
第 03 章手推 MLP 的梯度已經很繁瑣，換成 CNN、LSTM、Transformer 時手推幾乎不可能、而且容易出錯。

我們需要**給定任意由基本運算組成的函數，自動算出梯度**的方法。

---

## 2. 三種微分方法

### 2.1 數值微分（Numerical Differentiation）

由定義：

$$
\frac{\partial f(\theta)}{\partial\theta_i} = \lim_{\epsilon\to 0}\frac{f(\theta + \epsilon e_i) - f(\theta)}{\epsilon}
$$

更精確的**中央差分**：

$$
\frac{\partial f(\theta)}{\partial\theta_i} = \frac{f(\theta + \epsilon e_i) - f(\theta - \epsilon e_i)}{2\epsilon} + o(\epsilon^2)
$$

（泰勒展開後一階誤差項抵消，誤差為 $O(\epsilon^2)$。）

**問題**：
- 有浮點誤差（ $\epsilon$ 太小 → 相減造成精度損失；太大 → 截斷誤差）
- **每個參數要算兩次前向** → $n$ 個參數要 $2n$ 次前向，對百萬參數的網路不可行

**用途**：**檢查**自動微分實作是否正確（gradient check）。更有效率的檢查方式：隨機挑一個方向 $\delta$（單位球上），驗證

$$
\delta^\top\nabla_\theta f(\theta) \approx \frac{f(\theta + \epsilon\delta) - f(\theta - \epsilon\delta)}{2\epsilon}
$$

只需兩次前向。

### 2.2 符號微分（Symbolic Differentiation）

用和、積、鏈鎖律等規則推導出梯度的數學式，例如

$$
\frac{\partial(f(\theta)g(\theta))}{\partial\theta} = \frac{\partial f(\theta)}{\partial\theta}g(\theta) + f(\theta)\frac{\partial g(\theta)}{\partial\theta}
$$

**問題：浪費計算（expression swell）**。例： $f(\theta) = \prod_{i=1}^n\theta_i$，

$$
\frac{\partial f(\theta)}{\partial\theta_k} = \prod_{j\ne k}^n\theta_j
$$

逐一計算所有 $n$ 個梯度需要 $n(n-2)$ 次乘法，但很多乘積是重複的。

### 2.3 自動微分（Automatic Differentiation, AD）

在**計算圖**上套用鏈鎖律，並**重用中間結果**。分為前向模式與反向模式。

---

## 3. 計算圖

範例函數：

$$
y = f(x_1, x_2) = \ln(x_1) + x_1x_2 - \sin x_2
$$

拆成基本運算（每個節點是一個中間值）：

```
v1 = x1 ──┬──→ v3 = ln(v1) ──────────┐
          │                           ├→ v6 = v3 + v4 ─┐
          └──→ v4 = v1 × v2 ──────────┘                 ├→ v7 = v6 − v5 = y
v2 = x2 ──┬──↗                                          │
          └──→ v5 = sin(v2) ────────────────────────────┘
```

以 $x_1 = 2, x_2 = 5$ 計算**前向追蹤（forward evaluation trace）**：

| 節點 | 運算 | 值 |
|---|---|---|
| $v_1$ | $x_1$ | 2 |
| $v_2$ | $x_2$ | 5 |
| $v_3$ | $\ln v_1$ | $\ln 2 = 0.693$ |
| $v_4$ | $v_1\times v_2$ | 10 |
| $v_5$ | $\sin v_2$ | $\sin 5 = -0.959$ |
| $v_6$ | $v_3 + v_4$ | 10.693 |
| $v_7$ | $v_6 - v_5$ | 11.652 |
| $y$ | $v_7$ | 11.652 |

---

## 4. 前向模式自動微分（Forward Mode AD）

定義 $\dot{v}_i = \frac{\partial v_i}{\partial x_1}$（對**某一個輸入**的偏導數），沿著拓撲順序計算。

令 $\dot{v}_1 = 1$、 $\dot{v}_2 = 0$（對 $x_1$ 求導）：

| 節點 | 前向 AD 追蹤 | 值 |
|---|---|---|
| $\dot{v}_1$ | 1 | 1 |
| $\dot{v}_2$ | 0 | 0 |
| $\dot{v}_3$ | $\dot{v}_1/v_1$ | 0.5 |
| $\dot{v}_4$ | $\dot{v}_1v_2 + \dot{v}_2v_1$ | 5 |
| $\dot{v}_5$ | $\dot{v}_2\cos v_2$ | 0 |
| $\dot{v}_6$ | $\dot{v}_3 + \dot{v}_4$ | 5.5 |
| $\dot{v}_7$ | $\dot{v}_6 - \dot{v}_5$ | **5.5** |

驗證： $\frac{\partial y}{\partial x_1} = \frac{1}{x_1} + x_2 = 0.5 + 5 = 5.5$ ✅

**限制**：對 $f: \mathbb{R}^n\to\mathbb{R}^k$，一次前向 AD 只能得到**對一個輸入**的偏導數 → 需要 **$n$ 次**前向 AD 才能得到完整梯度。

在深度學習中， $n$ = 參數數量（數百萬以上）、 $k = 1$（純量損失）→ 前向模式極度沒效率。

---

## 5. 反向模式自動微分（Reverse Mode AD）⭐

### 5.1 伴隨（Adjoint）

定義每個節點的**伴隨值（adjoint）**：

$$
\bar{v}_i = \frac{\partial y}{\partial v_i}
$$

（輸出對**每個中間值**的偏導數），沿著**反拓撲順序**計算。

### 5.2 手算範例

$\bar{v}_7 = \frac{\partial y}{\partial v_7} = 1$，然後往回：

| 節點 | 反向 AD 追蹤 | 值 |
|---|---|---|
| $\bar{v}_7$ | $\partial y/\partial v_7$ | 1 |
| $\bar{v}_6$ | $\bar{v}_7\frac{\partial v_7}{\partial v_6} = \bar{v}_7$ | 1 |
| $\bar{v}_5$ | $\bar{v}_7\frac{\partial v_7}{\partial v_5} = -\bar{v}_7$ | −1 |
| $\bar{v}_4$ | $\bar{v}_6\frac{\partial v_6}{\partial v_4} = \bar{v}_6$ | 1 |
| $\bar{v}_3$ | $\bar{v}_6\frac{\partial v_6}{\partial v_3} = \bar{v}_6$ | 1 |
| $\bar{v}_2$ | $\bar{v}_5\frac{\partial v_5}{\partial v_2} + \bar{v}_4\frac{\partial v_4}{\partial v_2} = \bar{v}_5\cos v_2 + \bar{v}_4v_1$ | $-0.284 + 2 =$ **1.716** |
| $\bar{v}_1$ | $\bar{v}_4\frac{\partial v_4}{\partial v_1} + \bar{v}_3\frac{\partial v_3}{\partial v_1} = \bar{v}_4v_2 + \bar{v}_3/v_1$ | $5 + 0.5 =$ **5.5** |

**一次反向傳遞就得到 $y$ 對所有輸入的偏導數**： $\partial y/\partial x_1 = 5.5$、 $\partial y/\partial x_2 = x_1 - \cos x_2 = 1.716$ ✅

### 5.3 多路徑：部分伴隨相加

當 $v_i$ 被多個節點使用時（例如上例的 $v_1$、 $v_2$），例：

```
v1 → v2 = exp(v1) ──┬──→ v3 = v2 + 1 ──┐
                    └──────────────────→ v4 = v2 × v3
```

$y = v_4$ 可以寫成 $y = f(v_2, v_3)$，所以

$$
\bar{v}_2 = \frac{\partial y}{\partial v_2} = \frac{\partial f}{\partial v_2}+\frac{\partial f}{\partial v_3}\frac{\partial v_3}{\partial v_2} = \bar{v}_4\frac{\partial v_4}{\partial v_2} + \bar{v}_3\frac{\partial v_3}{\partial v_2}
$$

一般化，定義**部分伴隨（partial adjoint）**：

$$
\overline{v_{i\to j}} = \bar{v}_j\frac{\partial v_j}{\partial v_i}
$$

則

$$
\boxed{\bar{v}_i = \sum_{j\in\text{next}(i)}\overline{v_{i\to j}}}
$$

**每個使用 $v_i$ 的下游節點各貢獻一份部分伴隨，全部加總。**

### 5.4 反向模式 AD 演算法

```python
def gradient(out):
    node_to_grad = {out: [1]}                  # 每個節點收集到的部分伴隨列表
    for i in reverse_topo_order(out):
        v_bar_i = sum(node_to_grad[i])         # 1. 加總部分伴隨 → 伴隨
        for k in inputs(i):
            v_k_to_i = v_bar_i * ∂v_i/∂v_k     # 2. 計算給每個輸入的部分伴隨
            node_to_grad[k].append(v_k_to_i)   # 3. 傳給輸入節點
    return adjoint of input v_input
```

### 5.5 前向 vs 反向模式

| | 前向模式 | 反向模式 |
|---|---|---|
| 一次傳遞得到 | 所有輸出對**一個輸入**的導數（Jacobian 的一**行**）| **一個輸出**對所有輸入的導數（Jacobian 的一**列**） |
| $f:\mathbb{R}^n\to\mathbb{R}^k$ 的完整 Jacobian | $n$ 次 | $k$ 次 |
| 適合 | 輸入少、輸出多 | **輸入多、輸出少（深度學習的損失是純量！）** |
| 計算 | Jacobian-vector product（JVP） | vector-Jacobian product（VJP） |
| 記憶體 | 不需存中間值 | 需存前向中間值 |

---

## 6. 「擴展計算圖」的反向模式 AD

### 6.1 兩種實作反向傳遞的方式

**(a) 傳統 Backprop**（第一代框架如 Caffe、cuda-convnet）：
- 在**同一張計算圖**上反向執行，直接計算數值
- 每個運算有 `forward()` 與 `backward()` 兩個方法

**(b) 擴展計算圖的反向模式 AD**（現代框架如 PyTorch、TensorFlow、Needle）：
- 反向傳遞時**建立新的計算圖節點**來表示伴隨值
- 例如 $\bar{v}_2 = \bar{v}_4 \times v_3 + \bar{v}_3$ 會變成圖中的 `mul` 與 `add` 節點

```
原計算圖：                     擴展後（新增伴隨節點）：
v1 → exp → v2 → +1 → v3        v̄4 = 1
            ↘       ↘          v̄3 = v̄4 × v2       (新的 mul 節點)
             ───────→ × → v4   v̄2 = v̄4 × v3 + v̄3  (新的 mul + add 節點)
                               v̄1 = v̄2 × exp(v1)  (新的 mul + exp 節點)
```

### 6.2 為什麼擴展計算圖更好？

1. **梯度本身也是計算圖** → 可以**再對梯度求導**（二階導數、Hessian-vector product、meta-learning、梯度懲罰如 WGAN-GP）
2. 可以對梯度計算圖做**最佳化**（運算融合、記憶體規劃、在編譯器中整體處理）
3. 前向與反向用**同一套運算**表示，系統更統一

在 Needle 中：每個 `Op` 的 `gradient(out_grad, node)` 方法**回傳的是 Tensor**（由其他 Op 組成），而不是 NumPy 陣列——這就是「擴展計算圖」。

---

## 7. 推廣到張量

### 7.1 張量的伴隨

對張量值 $Z \in\mathbb{R}^{m\times n}$，定義伴隨為**同形狀**的張量：

$$
\bar{Z} = \begin{bmatrix}\frac{\partial y}{\partial Z_{1,1}} & \cdots & \frac{\partial y}{\partial Z_{1,n}} \cr \vdots & \ddots & \vdots \cr \frac{\partial y}{\partial Z_{m,1}} & \cdots & \frac{\partial y}{\partial Z_{m,n}}\end{bmatrix}
$$

### 7.2 範例：矩陣乘法

前向： $Z_{ij} = \sum_k X_{ik}W_{kj}$，即 $Z = XW$。

反向（逐元素推導）：

$$
\bar{X}_{ik} = \sum_j\frac{\partial Z_{ij}}{\partial X_{ik}}\bar{Z}_{ij} = \sum_j W_{kj}\bar{Z}_{ij} \quad\Rightarrow\quad \boxed{\bar{X} = \bar{Z}W^\top}
$$

同理 $\boxed{\bar{W} = X^\top\bar{Z}}$。

### 7.3 常見 Op 的 VJP（HW1 必備）

| Op | 前向 | 反向（給定 $\bar{Z}$） |
|---|---|---|
| EWiseAdd | $Z = A + B$ | $\bar{A} = \bar{Z}$、 $\bar{B} = \bar{Z}$ |
| EWiseMul | $Z = A\odot B$ | $\bar{A} = \bar{Z}\odot B$、 $\bar{B} = \bar{Z}\odot A$ |
| EWiseDiv | $Z = A / B$ | $\bar{A} = \bar{Z}/B$、 $\bar{B} = -\bar{Z}\odot A/B^2$ |
| PowerScalar | $Z = A^p$ | $\bar{A} = \bar{Z}\odot pA^{p-1}$ |
| Negate | $Z = -A$ | $\bar{A} = -\bar{Z}$ |
| Log | $Z = \log A$ | $\bar{A} = \bar{Z}/A$ |
| Exp | $Z = e^A$ | $\bar{A} = \bar{Z}\odot e^A$ |
| ReLU | $Z = \max(A, 0)$ | $\bar{A} = \bar{Z}\odot\mathbb{1}\lbrace A \gt  0\rbrace$ |
| MatMul | $Z = AB$ | $\bar{A} = \bar{Z}B^\top$、 $\bar{B} = A^\top\bar{Z}$（batch 時要把多出的維度加總） |
| Transpose | $Z = A^\top$（交換兩軸） | $\bar{A} = \bar{Z}^\top$（換回來） |
| Reshape | $Z = \text{reshape}(A, s)$ | $\bar{A} = \text{reshape}(\bar{Z}, A.\text{shape})$ |
| Summation | $Z = \sum_{\text{axes}}A$ | $\bar{A} = \text{broadcast}(\text{reshape}(\bar{Z}, \text{保留被加總軸為 1}), A.\text{shape})$ |
| BroadcastTo | $Z = \text{broadcast}(A, s)$ | $\bar{A} = \sum_{\text{被廣播的軸}}\bar{Z}$，再 reshape 回 $A$ 的形狀 |

**Summation 與 BroadcastTo 是一對對偶運算**：一個的梯度就是另一個。這兩個是 HW1 最容易寫錯的地方。

**直覺**：
- 廣播 = 把一個值「複製」到多個位置 → 每個副本的梯度要**加總**回來（多路徑相加）
- 加總 = 多個值「匯集」成一個 → 梯度要**複製**（廣播）回每個位置

### 7.4 推廣到資料結構

伴隨的概念也可以推廣到 dict、tuple 等資料結構：
- 前向：`d = {"cat": a0, "dog": a1}`，`b = d["cat"]`
- 反向：`d̄ = {"cat": b̄}`（lookup 的伴隨是一個只在該 key 有值的 dict）
- 需要為每種資料結構定義「伴隨的資料型別」——例如 Needle 中的 `TensorTuple`

---

## 8. 程式實作：拓撲排序

反向模式 AD 需要計算圖的**反拓撲順序**。用**後序 DFS**：

```python
def find_topo_sort(node_list):
    visited, topo = set(), []
    for node in node_list:
        topo_sort_dfs(node, visited, topo)
    return topo

def topo_sort_dfs(node, visited, topo):
    if node in visited:
        return
    visited.add(node)
    for inp in node.inputs:
        topo_sort_dfs(inp, visited, topo)
    topo.append(node)        # 所有輸入都處理完後才加入（後序）
```

（深層網路時遞迴可能超過 Python 的遞迴上限，可改成迭代版本。）

完整的迷你自動微分框架（含梯度檢查）見 [`code/mini_needle.py`](../code/mini_needle.py)。

---

## 重點整理

- 數值微分：簡單但慢且不精確 → **用來檢查**
- 符號微分：expression swell、重複計算
- **前向模式 AD**：沿拓撲序傳遞 $\dot{v}_i$，一次得一個輸入的導數；適合輸入少
- **反向模式 AD**：沿反拓撲序傳遞伴隨 $\bar{v}_i = \partial y/\partial v_i$；一次得所有輸入的導數；**深度學習的標準**
- 多路徑： $\bar{v}_ i = \sum_j\overline{v_{i\to j}}$（部分伴隨相加）
- 現代框架用**擴展計算圖**：梯度也是計算圖 → 可求高階導數、可最佳化
- 張量伴隨與原張量同形；MatMul： $\bar{X} = \bar{Z}W^\top$、 $\bar{W} = X^\top\bar{Z}$
- Summation ↔ BroadcastTo 互為梯度

## 自我檢測

1. 對 $f:\mathbb{R}^{1000}\to\mathbb{R}$，前向模式與反向模式各需幾次傳遞才能得到完整梯度？
2. 手算 $y = x_1x_2 + \exp(x_1)$ 在 $x_1 = 0, x_2 = 3$ 的反向 AD。
3. 為什麼現代框架偏好「擴展計算圖」而不是傳統 backprop？
4. 推導 BroadcastTo 的梯度： $A \in\mathbb{R}^{1\times n}$ 廣播成 $Z\in\mathbb{R}^{m\times n}$。
5. 若 $A\in\mathbb{R}^{3\times 4}$， $Z = \sum_{\text{axis}=1}A \in\mathbb{R}^3$，寫出 $\bar{A}$。

<details>
<summary>參考答案</summary>

1. 前向模式 1000 次；反向模式 1 次。
2. $v_1 = 0, v_2 = 3, v_3 = v_1v_2 = 0, v_4 = e^{v_1} = 1, y = v_5 = v_3 + v_4 = 1$。 $\bar{v}_5 = 1$、 $\bar{v}_4 = 1$、 $\bar{v}_3 = 1$、 $\bar{v}_2 = \bar{v}_3v_1 = 0$、 $\bar{v}_1 = \bar{v}_3v_2 + \bar{v}_4e^{v_1} = 3 + 1 = 4$。
3. 梯度本身成為計算圖，可以再求導（高階導數），並可整體最佳化（融合、記憶體規劃），前向與反向共用同一套運算。
4. $Z_{ij} = A_{0j}$， $\bar{A}_ {0j} = \sum_i\bar{Z}_ {ij}$，即對 axis 0 加總並 reshape 成 $(1, n)$。
5. $\bar{A} = \text{broadcast\_to}(\text{reshape}(\bar{Z}, (3, 1)), (3, 4))$——每一列都是 $\bar{Z}$ 的對應元素。

</details>

## 延伸閱讀

- Baydin et al. (2018). *Automatic Differentiation in Machine Learning: a Survey*
- Griewank & Walther. *Evaluating Derivatives*（AD 經典教科書）
- Karpathy. *micrograd*（GitHub，約 100 行的純量自動微分引擎）
- JAX 文件：*Autodiff Cookbook*（JVP、VJP、高階導數）
