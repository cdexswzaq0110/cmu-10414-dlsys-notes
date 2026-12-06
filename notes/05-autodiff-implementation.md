# 05 自動微分實作：Needle 的計算圖

> 對應講次：Lecture 5「Automatic Differentiation Implementation」（notebook：github.com/dlsyscourse/lecture5）
> 對應作業：HW1

## 學習目標

- 理解 Needle 中 `Value`、`Tensor`、`Op` 的資料結構
- 理解 eager 與 lazy 執行模式
- 理解 `detach` 與 `.data` 為何重要（記憶體洩漏）
- 掌握 HW1 實作每個 Op 的 `compute` 與 `gradient` 的模式
- 理解 `compute_gradient_of_variables` 的實作細節

---

## 1. 核心資料結構

### 1.1 `Value`：計算圖的節點

```python
class Value:
    op: Optional[Op]              # 產生這個值的運算；葉節點為 None
    inputs: List["Value"]         # 這個運算的輸入節點
    cached_data: NDArray          # 實際的數值（前向的結果）
    requires_grad: bool           # 是否需要計算梯度

    def realize_cached_data(self):
        if self.cached_data is not None:
            return self.cached_data
        # lazy 模式：需要時才遞迴計算
        self.cached_data = self.op.compute(*[x.realize_cached_data() for x in self.inputs])
        return self.cached_data

    def is_leaf(self):
        return self.op is None
```

**重點**：一個 `Value` 同時記錄了「**它是怎麼被算出來的**」（op + inputs）與「**它的值**」（cached_data）。這就是計算圖。

### 1.2 `Tensor`：`Value` 的子類別

```python
class Tensor(Value):
    grad: "Tensor"                # backward 之後填入

    @staticmethod
    def make_from_op(op, inputs):
        tensor = Tensor.__new__(Tensor)
        tensor._init(op, inputs)
        if not LAZY_MODE:
            tensor.realize_cached_data()     # eager：立刻計算
        return tensor

    def backward(self, out_grad=None):
        out_grad = out_grad if out_grad else ones(*self.shape)
        compute_gradient_of_variables(self, out_grad)

    # 運算子多載：a + b → EWiseAdd()(a, b)
    def __add__(self, other):
        if isinstance(other, Tensor):
            return needle.ops.EWiseAdd()(self, other)
        return needle.ops.AddScalar(other)(self)
```

還有 `TensorTuple`：表示多個 Tensor 組成的 tuple（例如 `split` 的輸出），讓「回傳多個值的運算」也能放進計算圖。

### 1.3 `Op`：運算

```python
class Op:
    def __call__(self, *args):
        return Tensor.make_from_op(self, args)

    def compute(self, *args: NDArray) -> NDArray:
        """前向：輸入是「原始陣列」（NDArray / numpy），輸出也是原始陣列"""
        raise NotImplementedError

    def gradient(self, out_grad: Tensor, node: Tensor) -> Tensor | Tuple[Tensor]:
        """反向：輸入、輸出都是 Tensor（建立擴展計算圖）"""
        raise NotImplementedError
```

> ⚠️ **最重要的區分**：
> - `compute()` 操作**原始陣列**（不追蹤梯度），用 `array_api`（NumPy 或之後的 NDArray）
> - `gradient()` 操作 **Tensor**，用 needle 的運算（會建立新的計算圖節點）
> 在 `gradient` 中用 NumPy 直接算數值，就**無法再對梯度求導**，而且可能出現型別錯誤。

---

## 2. 實際觀察計算圖（課堂 notebook 示範）

```python
import needle as ndl
x1 = ndl.Tensor([3], dtype="float32")
x2 = ndl.Tensor([5], dtype="float32")
x3 = x1 * x2          # EWiseMul
x4 = x3 + 1           # AddScalar

x4.op                 # <needle.ops.AddScalar>
x4.inputs[0] is x3    # True
x3.inputs             # [x1, x2]
x4.cached_data        # array([16.])
```

### 2.1 Eager vs Lazy 模式

| | Eager（預設） | Lazy |
|---|---|---|
| 何時計算 | 建立節點時立刻計算 | 呼叫 `realize_cached_data()` / `.numpy()` 時才計算 |
| 優點 | 好除錯、直覺（PyTorch 風格） | 可以先看到整張圖再最佳化（融合運算、記憶體規劃），類似 TensorFlow 1.x / JAX `jit` |
| 缺點 | 失去整體最佳化機會 | 除錯困難 |

Needle 預設 eager，但架構支援 lazy——這正是很多框架（PyTorch 2 的 `torch.compile`、JAX 的 `jit`）融合兩者的方向。

---

## 3. 反向傳播的實作

### 3.1 `compute_gradient_of_variables`

```python
def compute_gradient_of_variables(output_tensor, out_grad):
    node_to_output_grads_list = {output_tensor: [out_grad]}
    reverse_topo_order = list(reversed(find_topo_sort([output_tensor])))

    for node in reverse_topo_order:
        # 1. 加總所有部分伴隨 → 這個節點的伴隨
        node.grad = sum_node_list(node_to_output_grads_list[node])
        if node.is_leaf():
            continue
        # 2. 用 op.gradient 算出給每個輸入的部分伴隨（回傳 Tensor）
        grads = node.op.gradient_as_tuple(node.grad, node)
        # 3. 存到輸入節點的列表裡
        for inp, g in zip(node.inputs, grads):
            node_to_output_grads_list.setdefault(inp, []).append(g)
```

完全對應第 04 章 §5.4 的演算法。

### 3.2 實作 `gradient` 的模式

```python
class EWiseMul(TensorOp):
    def compute(self, a, b):
        return a * b                          # 原始陣列運算

    def gradient(self, out_grad, node):
        lhs, rhs = node.inputs                # 取出前向時的輸入（Tensor）
        return out_grad * rhs, out_grad * lhs # 用 Tensor 運算表示 VJP
```

```python
class Exp(TensorOp):
    def compute(self, a):
        return array_api.exp(a)

    def gradient(self, out_grad, node):
        return out_grad * node                # e^x 的導數就是輸出本身，可直接重用 node
```

### 3.3 最容易錯的兩個：Summation 與 BroadcastTo

**Summation**（例如 `(3, 4)` 沿 axis=1 加總成 `(3,)`）：

```
梯度：out_grad (3,) → reshape 成 (3, 1)（被加總的軸設為 1）→ broadcast_to (3, 4)
```

**BroadcastTo**（例如 `(4,)` 或 `(1, 4)` 廣播成 `(3, 4)`）：

```
梯度：找出「被廣播的軸」：
  1. 輸入形狀前面補 1 對齊：(4,) → (1, 4)
  2. 對齊後值為 1 但輸出不為 1 的軸 → 這些軸被廣播了 → axes = (0,)
  3. out_grad 沿這些軸加總 → (4,)，再 reshape 回輸入形狀
```

**MatMul 的批次情況**：`A (2, 3, 4) @ B (4, 5)` 時 `B` 被廣播到每個 batch，所以 `B` 的梯度要把 batch 維度**加總**掉。

### 3.4 HW1 中常見的 Op 清單

`EWiseAdd`、`AddScalar`、`EWiseMul`、`MulScalar`、`PowerScalar`、`EWisePow`、`EWiseDiv`、`DivScalar`、`Negate`、`Transpose`（預設交換最後兩軸）、`Reshape`、`BroadcastTo`、`Summation`、`MatMul`、`Log`、`Exp`、`ReLU`。各自的 VJP 見第 04 章 §7.3 的表格。

---

## 4. 記憶體陷阱：`detach` 與 `.data`

### 4.1 問題

```python
# ❌ 錯誤的 SGD 更新
for i in range(1000):
    loss = compute_loss(w)
    loss.backward()
    w = w - lr * w.grad          # 這行建立了新的計算圖節點！
```

`w - lr * w.grad` 是一個 Tensor 運算，新的 `w` 的 `inputs` 包含舊的 `w` 與 `w.grad`（而 `w.grad` 又連到整張反向圖）。**每次迭代計算圖都在增長，記憶體永遠不會釋放**，而且下一次 backward 會一路追溯到第 1 次迭代。

### 4.2 解法

```python
# ✅ 正確：只更新數值，不建立計算圖
w.data = w.data - lr * w.grad.data
```

- `x.data` 回傳 `x.detach()`：一個**共享數值、但沒有 op 與 inputs**（不追蹤梯度）的新 Tensor
- 對 `.data` 賦值只改變 `cached_data`
- PyTorch 中對應 `with torch.no_grad():` 或 `p.data`

**同樣的問題也出現在**：
- 累積 loss 做紀錄：`total_loss += loss` ❌ → `total_loss += loss.numpy()` ✅
- 優化器的動量狀態：`u = beta * u + grad` 要用 `.data` 計算

### 4.3 數值型別陷阱

`Tensor * 0.1`（Python float 是 float64）可能把 float32 的 Tensor 升級成 float64。Needle 的測試會檢查 dtype——實作 `compute` 時注意保持 dtype 一致（例如 `a / self.scalar` 之後可能需要 `.astype(a.dtype)`）。

---

## 5. 用 Needle 寫 softmax loss 與兩層網路（HW1 後半）

HW1 最後要你用自己的 Needle 重做 HW0 的兩層網路：

```python
def softmax_loss(Z, y_one_hot):
    """Z: (B, k) logits Tensor；y_one_hot: (B, k) Tensor"""
    B = Z.shape[0]
    lse = ndl.log(ndl.exp(Z).sum(axes=(1,)))           # (B,)；HW2 會換成穩定的 LogSumExp
    z_y = (Z * y_one_hot).sum(axes=(1,))                # (B,)
    return (lse - z_y).sum() / B

# 訓練：前向 → loss.backward() → 用 .numpy() / .data 更新 W1、W2
```

這時你會體會到：**不用再手推任何梯度了**——只要寫出前向，`backward()` 自動處理一切。

---

## 6. 迷你 Needle

[`code/mini_needle.py`](../code/mini_needle.py) 用約 400 行 NumPy 實作了本章所有概念（介面與官方作業不同，僅供理解）：
- `Tensor`、`Op`、`find_topo_sort`、`compute_gradient_of_variables`
- 16 個 Op（含 LogSumExp、批次 MatMul）的梯度檢查
- 利用「擴展計算圖」計算二階導數
- `nn` 模組、SGD/Adam 優化器，訓練 MLP

---

## 重點整理

- `Value` = op + inputs + cached_data + requires_grad；計算圖就是這些節點的 DAG
- `compute()` 用原始陣列；`gradient()` 用 Tensor（擴展計算圖）
- Eager 立刻計算、Lazy 延遲計算（可整體最佳化）
- `compute_gradient_of_variables`：反拓撲序、加總部分伴隨、呼叫 `op.gradient`
- Summation ↔ BroadcastTo 互為梯度；批次 MatMul 要加總被廣播的維度
- **更新參數務必用 `.data` / `detach`**，否則計算圖無限增長

## 自我檢測

1. 為什麼 `gradient()` 要回傳 Tensor 而不是 NumPy 陣列？
2. 下面的程式有什麼問題？`for x, y in data: loss = model(x, y); loss.backward(); running += loss`
3. `Exp.gradient` 為什麼可以直接使用 `node`？
4. `A (5, 1, 3) + B (4, 3)` 廣播成 `(5, 4, 3)`。寫出 `A` 與 `B` 的梯度需要對哪些軸加總。
5. Lazy 模式能帶來哪些最佳化機會？

<details>
<summary>參考答案</summary>

1. 回傳 Tensor 才能把梯度計算也記錄在計算圖中，支援高階導數；並且讓同一套運算能在不同後端（CPU/GPU NDArray）上執行。
2. `running += loss` 是 Tensor 運算，會把每個 batch 的整張計算圖串在一起，記憶體洩漏。應改為 `running += loss.numpy()`（或 `.data`）。
3. $\frac{d}{dx}e^x = e^x$，而 `node` 的值正是 $e^x$，直接重用避免重算。
4. A 的形狀補齊為 `(5, 1, 3)`，在 axis 1 被廣播 → 對 axis 1 加總後 reshape 成 `(5, 1, 3)`；B 補齊為 `(1, 4, 3)`，在 axis 0 被廣播 → 對 axis 0 加總得 `(4, 3)`。
5. 運算融合（減少中間結果的記憶體讀寫）、記憶體重用與規劃、刪除不需要的計算（dead code elimination）、選擇最佳 kernel、跨裝置排程。

</details>
