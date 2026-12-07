# 13 硬體加速實作：NDArray 與 Strides

> 對應講次：Lecture 13「Hardware Acceleration Implementation」（notebook：hardware acceleration architecture overview）
> 對應作業：HW3（`ndarray.py` 的 Python 部分 + CPU/CUDA 後端）

## 學習目標

- 理解 Needle 的 `NDArray` 資料結構與多後端（device）設計
- **實作 reshape、permute、broadcast_to、getitem 作為「只改 metadata」的檢視（view）**
- 理解並實作 `compact()`：把任意 strides 的陣列轉成連續佈局
- 理解 setitem、縮減運算、分塊矩陣乘法如何建立在這些基礎上

---

## 1. Needle 的分層架構

```
needle.Tensor（自動微分）
    │ cached_data
    ▼
NDArray（Python：shape / strides / offset / device，以及檢視運算）
    │ _handle
    ▼
後端（device）：
    ├── numpy 後端：直接包 NumPy（除錯用）
    ├── CPU 後端：ndarray_backend_cpu.cc（C++，pybind11 綁定）
    └── CUDA 後端：ndarray_backend_cuda.cu
```

到 HW3 為止，`Tensor` 的 `cached_data` 都是 NumPy 陣列；HW3 之後換成自己的 `NDArray`，`array_api` 也從 `numpy` 換成 `needle.backend_ndarray`。**上層的自動微分與 nn 程式完全不用改**——這就是分層的好處。

---

## 2. NDArray 的資料結構

```python
class NDArray:
    _handle: Array        # 後端配置的一維記憶體（例如 C++ 的 AlignedArray）
    _shape: tuple         # 邏輯形狀
    _strides: tuple       # 每一維移動一格，在記憶體中跳幾個「元素」
    _offset: int          # 起始位置（元素數）
    _device: BackendDevice
```

元素 $(i_0, i_1, \dots, i_{d-1})$ 的記憶體位置：

$$
\text{addr} = \text{offset} + \sum_{k=0}^{d-1} i_k\cdot\text{strides}[k]
$$

**緊湊（compact）的 row-major strides**：

```python
def compact_strides(shape):
    stride, res = 1, []
    for i in range(1, len(shape) + 1):
        res.append(stride)
        stride *= shape[-i]
    return tuple(res[::-1])

compact_strides((2, 3, 4))   # (12, 4, 1)
```

一個 NDArray 是緊湊的，若 `offset == 0`、`strides == compact_strides(shape)`、且 handle 大小 = `prod(shape)`。

---

## 3. 只改 metadata 的運算（檢視，view）⭐

以下運算**不複製資料**，只建立一個新的 NDArray，共享同一個 `_handle`，但有不同的 shape/strides/offset。

### 3.1 Reshape

**前提**：陣列必須是緊湊的（否則先 compact）。新的 strides 就是 `compact_strides(new_shape)`，offset 不變（緊湊時為 0），共享同一塊記憶體。

> 這就是 PyTorch 中 `view()` 要求 contiguous 的原因；`reshape()` 則會在必要時自動複製。

### 3.2 Permute（轉置的一般化）

只要**依新的軸順序重新排列 shape 與 strides**，offset 不變。

例：形狀 `(2, 3)`、strides `(3, 1)` → `permute((1, 0))` → 形狀 `(3, 2)`、strides `(1, 3)`。

### 3.3 BroadcastTo

把大小為 1 的維度擴展成 $n$：**該維 stride 設為 0**，其餘維度的 stride 不變。

例：形狀 `(3, 1)`、strides `(1, 1)` → broadcast 成 `(3, 4)` → strides `(1, 0)`。

### 3.4 GetItem（切片）

對每一維的 slice `start:stop:step`：

$$
\text{new\_offset} = \text{offset} + \sum_k \text{start}_k\cdot\text{strides}_k, \quad
\text{new\_stride}_k = \text{strides}_k\cdot\text{step}_k, \quad
\text{new\_shape}_k = \left\lceil\frac{\text{stop}_k - \text{start}_k}{\text{step}_k}\right\rceil
$$

（Needle 簡化版：整數索引也轉成長度 1 的 slice，維度數不變。）

> 以上四個運算的完整可執行範例（介面與作業不同）見 [`code/ndarray_strides.py`](../code/ndarray_strides.py)。

### 3.5 小結

| 運算 | 改什麼 | 需要緊湊？ |
|---|---|---|
| reshape | shape + strides（緊湊） | ✅ |
| permute / transpose | 重排 shape 與 strides | ❌ |
| broadcast_to | 被廣播維 stride = 0 | ❌ |
| getitem（切片） | offset、shape、strides × step | ❌ |

---

## 4. Compact：把檢視變成連續的陣列 ⭐

很多 kernel（逐元素運算、矩陣乘法）假設輸入是**緊湊且連續**的。`compact()` 把任意 strides 的陣列複製成緊湊佈局：

```
對每個多維索引 (i₀, i₁, ..., i_{d-1})（依 row-major 順序走訪）：
    out[cnt++] = a[offset + Σ i_k · strides[k]]
```

### 4.1 C++ 實作的關鍵：任意維度的迴圈

維度數 $d$ 是動態的，不能寫死 $d$ 層迴圈。兩種常見做法：

**做法 A：用「計數器（里程表）」模擬巢狀迴圈**（適合 CPU 單執行緒）

```
idx ← [0, 0, ..., 0]                       # 目前的多維索引
for cnt in 0 .. size-1:
    out[cnt] ← a[offset + Σ_k idx[k]·strides[k]]
    把 idx 的最後一維 +1；若等於 shape[k] 就歸零並進位到前一維（像里程表）
```

**做法 B：由線性索引反推多維索引**（適合 CUDA：每個 thread 用自己的 `gid`）

```
rem ← gid; pos ← offset
for k = ndim-1 down to 0:
    i_k ← rem mod shape[k];  rem ← rem div shape[k]
    pos ← pos + i_k · strides[k]
out[gid] ← a[pos]
```

（Python 版的實作與驗證見 [`code/ndarray_strides.py`](../code/ndarray_strides.py)。）

### 4.2 Setitem：Compact 的反向

`a[1:3, ::2] = b`：把**緊湊的** `b` 寫進 `a` 的一個非緊湊檢視中——走訪的邏輯與 compact 相同，只是讀寫方向相反：

```
EwiseSetitem:  out[offset + Σ i_k·strides[k]] = a[cnt++]
ScalarSetitem: out[offset + Σ i_k·strides[k]] = val
```

---

## 5. 建立在檢視之上的其他運算

### 5.1 逐元素運算

```python
def __add__(self, other):
    out = NDArray.make(self.shape, device=self.device)
    if isinstance(other, NDArray):
        self.device.ewise_add(self.compact()._handle, other.compact()._handle, out._handle)
    else:
        self.device.scalar_add(self.compact()._handle, other, out._handle)
    return out
```

先 compact，後端的 kernel 就只需處理一維連續陣列（非常好向量化 / 平行化）。

### 5.2 縮減運算（Reduce）

沿某個軸 `axis` 做 sum / max：
1. `permute` 把 `axis` 移到最後
2. `compact()`，讓縮減的元素在記憶體中連續
3. 後端 kernel：每 `reduce_size` 個連續元素縮減成一個

```python
def reduce_view_out(self, axis):
    view = self.permute(tuple(a for a in range(self.ndim) if a != axis) + (axis,))
    out_shape = tuple(1 if i == axis else s for i, s in enumerate(self.shape))
    out = NDArray.make(out_shape, device=self.device)
    return view, out

# self.device.reduce_sum(view.compact()._handle, out._handle, view.shape[-1])
```

### 5.3 分塊矩陣乘法：用 strides 做「免費」的分塊重排

第 10 章的 `MatmulTiled` 要求輸入排成 `(m/T, n/T, T, T)` 的分塊格式。用 `as_strided` **不複製**就能得到這個檢視，再 `compact()` 一次即可：

```python
def tile(a, tile):
    # a: 緊湊的 (m, n) → (m/T, n/T, T, T)
    return a.as_strided((a.shape[0] // tile, a.shape[1] // tile, tile, tile),
                        (a.shape[1] * tile, tile, a.shape[1], 1))

t = self.device.__tile_size__
a = tile(self.compact(), t).compact()
b = tile(other.compact(), t).compact()
out = NDArray.make((a.shape[0], b.shape[1], t, t), device=self.device)
self.device.matmul_tiled(a._handle, b._handle, out._handle, m, n, p)
# 最後 permute((0, 2, 1, 3)).compact().reshape((m, p)) 還原成一般佈局
```

**驗證 strides**：`(m/T, n/T, T, T)` 中：
- 第 0 維（下一個列區塊）：跳 $T$ 列 = $n\cdot T$ 個元素
- 第 1 維（下一個行區塊）：跳 $T$ 行 = $T$ 個元素
- 第 2 維（區塊內下一列）：跳 1 列 = $n$ 個元素
- 第 3 維（區塊內下一行）：1 個元素

---

## 6. 程式範例

[`code/ndarray_strides.py`](../code/ndarray_strides.py) 用純 Python + 一維 NumPy buffer 實作了一個迷你 NDArray：
- `reshape`、`permute`、`broadcast_to`、`__getitem__` 都只改 metadata
- `compact()` 用「里程表」迴圈實作
- 分塊矩陣乘法的 tile 檢視
- 每個運算都與 NumPy 的結果比對驗證

---

## 重點整理

- NDArray = handle（一維記憶體）+ shape + strides + offset + device
- 位址公式： $\text{offset} + \sum_k i_k\cdot\text{strides}_k$
- **檢視運算**（不複製）：reshape（需緊湊）、permute（重排 strides）、broadcast（stride=0）、切片（offset + strides×step）
- **compact**：走訪所有多維索引，複製到連續佈局；setitem 是它的反向
- 逐元素運算先 compact 再交給一維 kernel；縮減運算先 permute 到最後一維
- 分塊矩陣乘法的 tile 格式也用 strides 檢視產生

## 自我檢測

1. 形狀 `(4, 5)` 的緊湊陣列取 `a[1:4:2, 2:]`，新的 offset、shape、strides 為何？
2. 為什麼 reshape 一個轉置後的陣列需要先 compact？
3. `(3, 1)` 廣播成 `(3, 4)` 的 strides 為何？對這個廣播結果做 compact 會得到什麼？
4. 用 compact 中「由線性索引反推多維索引」的方法，計算形狀 `(2, 3, 4)` 中 gid = 17 對應的索引。
5. 縮減運算為什麼要先把縮減軸 permute 到最後？

<details>
<summary>參考答案</summary>

1. 原 strides `(5, 1)`；offset $= 1\cdot5 + 2\cdot1 = 7$；shape $= (\lceil(4-1)/2\rceil, 5-2) = (2, 3)$；strides $= (10, 1)$。
2. 轉置後的 strides 不是 row-major 的，邏輯上相鄰的元素在記憶體中不相鄰；新形狀的元素順序無法用單一組 strides 描述，必須先複製成連續佈局。
3. strides `(1, 0)`（假設原陣列緊湊）；compact 後得到一個 12 個元素的連續陣列，每列是原元素重複 4 次。
4. $17 \bmod 4 = 1$、 $\lfloor17/4\rfloor = 4$； $4\bmod3 = 1$、 $\lfloor4/3\rfloor = 1$； $1\bmod 2 = 1$ → 索引 $(1, 1, 1)$。驗證： $1\cdot12 + 1\cdot4 + 1 = 17$ ✅
5. compact 後，同一輸出位置要縮減的元素在記憶體中連續排列，kernel 只需對每段連續的 `reduce_size` 個元素做縮減，簡單且快取友善。

</details>
