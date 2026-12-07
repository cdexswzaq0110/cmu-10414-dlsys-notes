# 09 神經網路函式庫實作

> 對應講次：Lecture 9「NN Library Implementation」（notebook 位於 dlsyscourse lecture8/lecture9 repo）
> 對應作業：HW2

## 學習目標

- 理解如何在 Needle 上實作 `Parameter`、`Module`、損失、優化器
- 掌握數值穩定性技巧（log-sum-exp）
- 理解**融合運算子**（fused operator）與 **tuple 值**的設計
- 實作 `Dataset`、`DataLoader`、資料增強 transforms
- 避免常見的記憶體與 dtype 陷阱

---

## 1. 修改 Tensor 的資料：`.data`

課堂 notebook 的第一個示範：

```python
w = ndl.Tensor([1, 2, 3], dtype="float32")
g = ndl.Tensor([1, 1, 1], dtype="float32")
grad = ndl.Tensor([1, 1, 1], dtype="float32")
lr = 0.1
for i in range(5):
    w = w + (-lr) * grad      # ❌ 每次都建立新節點，w 的計算圖越來越長
```

```python
w.op, w.inputs            # 可以看到 w 由一連串 add 構成，連到最初的 w
```

改用 `.data`：

```python
new_w = w.data + (-lr) * grad.data   # .data 回傳 detach 的 Tensor
new_w.op                             # 仍會產生 op，但它不連到 w 的歷史
w.data = new_w                       # 只替換 cached_data
```

`detach()` 的實作：建立一個 `op = None`、`requires_grad = False` 的新 Tensor，共享 `cached_data`。

---

## 2. 數值穩定性

### 2.1 Softmax 溢位

```python
def softmax_naive(x):
    z = np.exp(x)
    return z / z.sum()

softmax_naive(np.array([100, 100, 100]))   # exp(100) ≈ 2.7e43，仍可表示
softmax_naive(np.array([1000, 1000]))      # → [nan, nan]  溢位！
```

**解法**： $\text{softmax}(x) = \text{softmax}(x - c)$，取 $c = \max(x)$：

```python
def softmax_stable(x):
    x = x - x.max()
    z = np.exp(x)
    return z / z.sum()
```

### 2.2 LogSumExp 作為獨立運算（HW2）

softmax 交叉熵需要 $\log\sum_j\exp(z_j)$。若用 `log(sum(exp(z)))` 組合：前向可能溢位、反向的梯度也可能出現 `inf * 0 = nan`。

**作法**：把 LogSumExp 實作成一個**獨立的 Op**：

$$
\text{LogSumExp}(z) = \log\sum_i\exp(z_i - \max z) + \max z
$$

梯度（推導）：

$$
\frac{\partial}{\partial z_j}\text{LogSumExp}(z) = \frac{\exp(z_j)}{\sum_i\exp(z_i)} = \text{softmax}(z)_j = \exp\big(z_j - \text{LogSumExp}(z)\big)
$$

所以 gradient 可以重用輸出 `node`：`out_grad`（擴展到原形狀） $\times\exp(z - \text{broadcast}(\text{node}))$。

> ⚠️ 實作 `compute` 時，`max` 要用 `keepdims=True` 版本來相減（廣播），最後加回時再 reshape 成縮減後的形狀。`max` 本身是常數（不需要對它求梯度，數學上的梯度與它無關）。

---

## 3. 設計 `nn` 模組

### 3.1 `Parameter` 與參數收集

```python
class Parameter(ndl.Tensor):
    """與 Tensor 完全相同，只是型別標記"""

def _get_params(value):
    if isinstance(value, Parameter):
        return [value]
    if isinstance(value, dict):
        return [p for v in value.values() for p in _get_params(v)]
    if isinstance(value, Module):
        return value.parameters()
    if isinstance(value, (list, tuple)):
        return [p for v in value for p in _get_params(v)]
    return []

class Module:
    def parameters(self):
        return _get_params(self.__dict__)
    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)
```

**用型別標記 + 遞迴走訪 `__dict__`**——這就是 PyTorch `nn.Module` 自動收集參數的原理（PyTorch 用 `__setattr__` 攔截註冊，但概念相同）。

### 3.2 範例：一個簡單的 Module

```python
class ScaleAdd(Module):
    def __init__(self, init_s=1, init_b=0):
        self.s = Parameter([init_s], dtype="float32")
        self.b = Parameter([init_b], dtype="float32")
    def forward(self, x):
        return x * self.s + self.b

class MultiPathScaleAdd(Module):
    def __init__(self):
        self.path0 = ScaleAdd()
        self.path1 = ScaleAdd()
    def forward(self, x):
        return self.path0(x) + self.path1(x)

MultiPathScaleAdd().parameters()   # 自動找到 4 個參數
```

### 3.3 損失函數與優化器

```python
class L2Loss(Module):
    def forward(self, x, y):
        z = x + (-1) * y
        return z * z

class Optimizer:
    def __init__(self, params):
        self.params = params
    def reset_grad(self):
        for p in self.params:
            p.grad = None
    def step(self):
        raise NotImplementedError

class SGD(Optimizer):          # 課堂示範的最簡版（無動量）
    def __init__(self, params, lr):
        self.params, self.lr = params, lr
    def step(self):
        for w in self.params:
            w.data = w.data + (-self.lr) * w.grad
```

訓練迴圈：

```python
x = ndl.Tensor([2], dtype="float32")
y = ndl.Tensor([2], dtype="float32")
model = MultiPathScaleAdd()
l2loss = L2Loss()
opt = SGD(model.parameters(), lr=0.01)
for i in range(10):
    opt.reset_grad()
    loss = l2loss(model(x), y)
    loss.backward()
    opt.step()
```

### 3.4 初始化

```python
def kaiming_uniform(fan_in, fan_out, nonlinearity="relu", **kwargs):
    gain = math.sqrt(2)
    bound = gain * math.sqrt(3 / fan_in)
    return rand(fan_in, fan_out, low=-bound, high=bound, **kwargs)
```

（HW2 的 `init` 模組還包含 `rand`、`randn`、`zeros`、`ones`、`randb`、`one_hot` 等基本函數。）

---

## 4. 融合運算子與 Tuple 值

### 4.1 為什麼要融合（Fused Operator）？

例： $y = a\cdot x + b$。若拆成 `mul` 與 `add`：
- 產生一個中間 Tensor（記憶體配置 + 寫出 + 讀回）
- 計算圖多一個節點

**融合**成單一 Op `FusedAddScalars` 或 `fused_mul_add`：一次讀取、一次寫出，記憶體流量減半。在 GPU 上，很多運算受**記憶體頻寬**限制（第 12 章），融合帶來顯著加速。

### 4.2 回傳多個值的運算：TensorTuple

有些運算自然地回傳多個值，例如 `split`（把 Tensor 沿某軸切成多份）、LSTM cell（回傳 $h$ 與 $c$）。

Needle 的設計：
- `TensorTuple`：也是一種 `Value`，代表一組 Tensor
- `make_tuple(*tensors)`：把多個 Tensor 組成 TensorTuple
- `tuple_get_item(tuple, i)`：取出第 $i$ 個（也是一個 Op，所以可以反向傳播）

```python
class FusedAddScalars(TensorTupleOp):
    def __init__(self, c0, c1):
        self.c0, self.c1 = c0, c1
    def compute(self, a):
        return a + self.c0, a + self.c1
    def gradient(self, out_grad, node):
        return out_grad[0] + out_grad[1]       # out_grad 是 TensorTuple
```

梯度：兩個輸出的伴隨**相加**（多路徑！）。

HW4 中的 `Stack` / `Split` 就是基於這個機制。

---

## 5. 資料載入（HW2 `data` 模組）

### 5.1 Transforms（資料增強）

**RandomFlipHorizontal(p=0.5)**：以機率 $p$ 水平翻轉影像（`img[:, ::-1, :]`，H×W×C 格式）。

**RandomCrop(padding=3)**：
1. 先在四周補零 `padding` 像素
2. 隨機選位移 $(\text{shift}_x, \text{shift}_y)\in[-\text{padding}, \text{padding}]^2$
3. 裁切回原大小

等價於「隨機平移影像、超出的部分補零」。

### 5.2 Dataset

```python
class MNISTDataset(Dataset):
    def __init__(self, image_filename, label_filename, transforms=None):
        self.images, self.labels = parse_mnist(image_filename, label_filename)
        self.transforms = transforms
    def __getitem__(self, index):
        img = self.images[index].reshape(28, 28, 1)   # transform 需要 H×W×C
        img = self.apply_transforms(img)
        return img.reshape(-1), self.labels[index]
    def __len__(self):
        return len(self.labels)
```

注意：`index` 可能是一個 slice 或陣列（批次取樣），要能處理。

### 5.3 DataLoader

```
__iter__：
    若 shuffle：用 np.random.permutation 產生新的索引順序
    依 batch_size 把索引切成多段：np.array_split(indices, range(batch_size, n, batch_size))
    重設批次計數器

__next__：
    若已用完所有批次 → raise StopIteration
    取出這一批的樣本，把每個欄位（x, y）轉成 Tensor 回傳
```

**重要**：每個 epoch 開始（呼叫 `iter()`）時都要**重新打亂**，不是只在建構時打亂一次。

---

## 6. 常見陷阱總整理（HW2）

| 陷阱 | 症狀 | 解法 |
|---|---|---|
| 參數更新沒用 `.data` | 記憶體一直漲、越跑越慢 | `p.data = ...` |
| dtype 被升級成 float64 | 測試報 dtype 不符 | 注意 Python float 與 NumPy 運算；必要時 `astype("float32")` |
| Needle 沒有自動廣播 | 形狀錯誤 | 顯式 `reshape` + `broadcast_to` |
| BatchNorm running 統計量建立了計算圖 | 記憶體洩漏 | 用 `.data` 更新 |
| Dropout 在 eval 模式仍生效 | 測試準確率偏低 | 檢查 `self.training` |
| 沒有在每個 epoch 重新 shuffle | 訓練效果變差 | 在 `__iter__` 中打亂 |
| `Linear` 的 bias 形狀錯誤 | 廣播失敗 | bias 存成 `(1, out_features)`，前向時 `broadcast_to` |

---

## 重點整理

- 參數更新用 `.data`（detach）避免計算圖無限增長
- 數值穩定：softmax 減最大值；LogSumExp 實作成獨立 Op，梯度 = softmax
- `Parameter` 是型別標記；`Module.parameters()` 遞迴走訪 `__dict__`
- 融合運算子減少記憶體流量；TensorTuple 支援多輸出運算，梯度相加
- DataLoader：每個 epoch 重新 shuffle；transforms 在 `__getitem__` 中套用

## 自我檢測

1. 為什麼 `LogSumExp` 要實作成獨立的 Op，而不是用 `log`、`sum`、`exp` 組合？
2. `Module.parameters()` 如何找到巢狀在 list 中的子模組的參數？
3. 融合 `a * x + b` 成單一運算子，主要節省了什麼？
4. RandomCrop 補零 3 像素後隨機裁切，等價於什麼操作？
5. 若 DataLoader 只在 `__init__` 中 shuffle 一次，會有什麼問題？

<details>
<summary>參考答案</summary>

1. 組合版本在前向可能 `exp` 溢位、反向可能出現 `inf/inf` 或 `0 * inf` 的 NaN；獨立 Op 可以在 compute 中減最大值，梯度用穩定的 softmax 形式表示。
2. `_get_params` 遞迴處理：遇到 list/tuple 就逐一檢查元素，元素是 Module 時呼叫其 `parameters()`。
3. 中間結果的記憶體配置與一次完整的寫出/讀回（記憶體頻寬），以及計算圖節點數。
4. 把影像在 $[-3, 3]$ 範圍內隨機平移，移出的區域補 0。
5. 每個 epoch 看到的 batch 組成與順序完全相同，SGD 的隨機性降低，可能收斂到較差的解、泛化較差。

</details>
