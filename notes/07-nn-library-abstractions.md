# 07 神經網路函式庫的抽象設計

> 對應講次：Lecture 7「Neural Network Library Abstractions」
> 對應作業：HW2（`nn` 模組、`optim`、`data`）

## 學習目標

- 比較三代深度學習框架的程式設計抽象：Caffe、TensorFlow 1.x、PyTorch
- 理解命令式（imperative）與宣告式（declarative）計算圖的取捨
- 理解高階模組化函式庫的元件：Module、Loss、Optimizer、Initializer、DataLoader
- 能用「模組組合」的觀點描述任何深度學習模型

---

## 1. 框架抽象的演進

### 1.1 Caffe 1.0（2014）：Layer 抽象

```cpp
class Layer {
    void Forward(const vector<Blob*>& bottom, vector<Blob*>* top);
    void Backward(const vector<Blob*>& top,
                  const vector<bool>& propagate_down,
                  vector<Blob*>* bottom);
};
```

- 每一層同時定義**前向**與**反向**
- 反向直接在原地計算梯度數值（傳統 backprop）
- 網路以設定檔（prototxt）描述
- 優點：簡單、高效
- 缺點：新增層要自己寫反向；難以表達任意計算圖；無法求高階導數

### 1.2 TensorFlow 1.0（2015）：宣告式計算圖

```python
import tensorflow as tf
v1 = tf.Variable()
v2 = tf.exp(v1)
v3 = v2 + 1
v4 = v2 * v3

sess = tf.Session()
value4 = sess.run(v4, feed_dict={v1: numpy.array([1])})
```

- **先建圖，後執行**（define-and-run）
- 建圖時只是描述運算，`sess.run` 時才真正計算
- 反向傳播透過**擴展計算圖**實現（第 04 章）
- 優點：
  - 系統看得到**整張圖** → 可做全域最佳化（運算融合、記憶體規劃）
  - 只計算需要的部分（例如 `sess.run(v3)` 不會算 `v4`）
  - 容易部署到不同裝置、分散式執行
- 缺點：
  - 除錯困難（錯誤發生在 `run` 時，而不是寫程式那行）
  - 控制流（if/while）要用特殊運算子（`tf.cond`、`tf.while_loop`）
  - 不直覺

### 1.3 PyTorch（2016）：命令式 / 動態計算圖

```python
import torch
v1 = torch.Tensor([1])
v2 = torch.exp(v1)
v3 = v2 + 1
v4 = v2 * v3
if v4.numpy() > 0.5:          # 可以直接用 Python 控制流！
    v5 = v4 * 2
else:
    v5 = v4
v5.backward()
```

- **邊執行邊建圖**（define-by-run），每次前向都動態建立新的計算圖
- 優點：
  - 直覺、好除錯（就是一般 Python 程式，可以 `print`、用 debugger）
  - 自然支援動態結構（變長序列、樹狀網路、條件分支）
  - 研究友善 → 學術界壓倒性採用
- 缺點：
  - 較難做全域最佳化（每次只看到一個運算）
  - 部署較麻煩

### 1.4 現代：兩者融合

| 框架 | 作法 |
|---|---|
| PyTorch 2.x | `torch.compile`：追蹤 Python 程式（TorchDynamo）擷取計算圖，再用編譯器（Inductor/Triton）最佳化 |
| JAX | 函數式 + `jit`：以 tracing 擷取圖、交給 XLA 編譯 |
| TensorFlow 2.x | 預設 eager，`tf.function` 轉成圖 |

**Needle 的定位**：預設 eager（PyTorch 風格），但保留 lazy 模式以示範宣告式的可能。

---

## 2. 高階模組化函式庫元件

### 2.1 回顧：ML 的三要素對應到程式元件

```
假說類別      →  nn.Module（組合而成的模型）
損失函數      →  nn.Module（輸入預測與標籤，輸出純量）
最佳化方法    →  optim.Optimizer
           ＋ 初始化（init）、正則化、資料載入（data）
```

### 2.2 `nn.Module`：張量進、張量出

**核心想法**：深度學習本質上是**模組化**的。任何模型都是由「張量 → 張量」的模組組合而成：

```
          ┌───────────── Residual ─────────────┐
x ──→ Linear ──→ ReLU ──→ Linear ──→ (+) ──→ LayerNorm ──→ ...
          └──────────────────────────────────↗
```

一個 Module 需要：
1. **定義前向計算**：`forward(x) → y`
2. **管理可訓練參數**：`parameters()` 遞迴收集自己與子模組的所有 `Parameter`
3. **初始化參數**：在建構子中用 `init` 函數建立
4. **模式切換**：`train()` / `eval()`（影響 Dropout、BatchNorm 的行為）

```python
class Module:
    def parameters(self) -> List[Tensor]:
        """遞迴尋找 __dict__ 中所有的 Parameter（包括子 Module、list、dict 中的）"""
    def __call__(self, *args):
        return self.forward(*args)

class Parameter(Tensor):
    """只是一個標記：表示這個 Tensor 是要被訓練的參數"""
```

**組合模式**：
- `Sequential(m1, m2, m3)`：依序套用
- `Residual(fn)`：`fn(x) + x`
- 任意自訂：在 `forward` 中寫任意 Python 邏輯

### 2.3 損失函數也是 Module

```python
class SoftmaxLoss(Module):
    def forward(self, logits, y):
        ...  # 回傳純量 Tensor
```

把損失視為「特殊的 Module」——輸入是模型輸出與標籤，輸出是純量。這讓我們可以把正則化項也寫成「加到損失上的 Module」。

### 2.4 Optimizer

```python
class Optimizer:
    def __init__(self, params):    # 接收模型參數的列表
        self.params = params
    def reset_grad(self):          # 清空梯度（PyTorch 的 zero_grad）
        for p in self.params: p.grad = None
    def step(self):                # 根據 p.grad 更新 p.data
        raise NotImplementedError
```

**職責分離**：Optimizer 不需要知道模型的結構，只需要一組參數與它們的梯度。

**正則化的兩種放法**：
1. 寫進損失函數： $\ell + \frac{\lambda}{2}\Vert w\Vert^2$ → 自動微分處理
2. **寫進 optimizer**（weight decay）： $w \leftarrow (1 - \alpha\lambda)w - \alpha\nabla\ell$ → 更常見、更有效率

### 2.5 初始化

初始化通常在**建構 Module 時**完成。需要知道：
- 參數的形狀（fan_in、fan_out）
- 對應的激活函數（決定 gain）

```python
self.weight = Parameter(init.kaiming_uniform(in_features, out_features))
```

（偏差通常初始化為 0 或小值。）

### 2.6 資料載入與前處理

```python
class Dataset:
    def __getitem__(self, index) -> (x, y)   # 取單一樣本（並套用 transforms）
    def __len__(self) -> int

class DataLoader:
    def __init__(self, dataset, batch_size=1, shuffle=False): ...
    def __iter__(self):     # 每個 epoch 開始時（若 shuffle）重新打亂索引
    def __next__(self):     # 回傳一個 batch 的 Tensor
```

**資料增強（data augmentation）**：在 `__getitem__` 中對樣本做隨機轉換（翻轉、裁切、加雜訊），等於免費增加訓練資料、提升泛化。

---

## 3. 整體訓練迴圈

把所有元件組合起來：

```python
model = nn.Sequential(nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, 10))
loss_fn = nn.SoftmaxLoss()
opt = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
train_loader = data.DataLoader(train_set, batch_size=128, shuffle=True)

for epoch in range(n_epochs):
    model.train()
    for X, y in train_loader:
        opt.reset_grad()
        loss = loss_fn(model(X), y)
        loss.backward()
        opt.step()
```

每個元件都可以**獨立替換**：換模型、換損失、換優化器、換資料集，其他部分不必改。這就是良好抽象的價值。

---

## 重點整理

- Caffe：Layer 的 forward/backward；TF1：先建圖後執行（宣告式）；PyTorch：邊執行邊建圖（命令式）
- 宣告式利於全域最佳化與部署；命令式利於除錯與動態結構 → 現代框架以編譯器融合兩者
- 高階函式庫元件：`Module`（張量進出、管理參數）、損失、`Optimizer`、初始化、`Dataset`/`DataLoader`
- 深度學習本質上是模組化的：模型 = 模組的組合
- 職責分離讓每個元件可獨立替換

## 自我檢測

1. 宣告式與命令式計算圖各有什麼優缺點？舉一個命令式特別方便的例子。
2. `Module.parameters()` 要如何找到所有參數？
3. 為什麼把 weight decay 放在 optimizer 中，比放在損失函數中更有效率？
4. 為什麼損失函數也可以被設計成 Module？
5. `torch.compile` 解決了 PyTorch 的什麼問題？

<details>
<summary>參考答案</summary>

1. 宣告式：可全域最佳化、易部署，但難除錯、控制流不直覺；命令式：直覺好除錯、支援動態結構，但難以全域最佳化。例：樹狀遞迴神經網路（每個句子的剖析樹結構不同）、依資料決定的提前結束。
2. 遞迴走訪 `self.__dict__`：遇到 `Parameter` 就收集；遇到 `Module` 就遞迴呼叫其 `parameters()`；遇到 list/tuple/dict 就逐一檢查其元素。
3. 放在損失中需要額外建立 $\Vert w\Vert^2$ 的計算圖節點並反向傳播；放在 optimizer 中只是更新時多一個逐元素運算 $\lambda w$，不佔用計算圖。
4. 損失也是「張量進、張量出」的可微函數；統一介面後，可以把多個損失、正則化項像模組一樣組合。
5. PyTorch eager 模式一次只看一個運算，無法做運算融合等全域最佳化；`torch.compile` 透過 tracing 擷取計算圖並編譯，兼得 eager 的易用與圖模式的效能。

</details>
