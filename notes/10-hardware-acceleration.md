# 10 線性代數的硬體加速（CPU）

> 對應講次：Lecture 10「Hardware Acceleration for Linear Algebra」（Tianqi Chen）
> 對應作業：HW3（CPU 後端：`Matmul`、`MatmulTiled`、`AlignedDot`）

## 學習目標

- 了解一般性的加速技巧：向量化、資料佈局、平行化
- 理解 **strides** 的資料表示及其優缺點
- 理解記憶體階層（memory hierarchy）對效能的影響
- **分析暫存器分塊（register tiling）與快取分塊（cache tiling）的記憶體載入成本**
- 掌握「資料重用（reuse）」這個加速的核心原則

---

## 1. 深度學習系統的分層

```
   模型（Python）          ← 使用者
   ─────────────────
   自動微分 / nn 函式庫     ← HW1、HW2
   ─────────────────
   張量運算（NDArray）      ← HW3：本章與第 12、13 章
   ─────────────────
   硬體（CPU / GPU / 加速器）
```

到目前為止，Needle 用 NumPy 做底層計算。從這章開始，我們要**自己實作**底層的陣列運算，並讓它跑得快。

---

## 2. 一般性的加速技巧

### 2.1 向量化（Vectorization / SIMD）

現代 CPU 有 SIMD（Single Instruction, Multiple Data）指令，一次對多個資料做相同運算（例如 AVX-512 一次處理 16 個 float32）。

```cpp
// 向量加法：一次處理 4 個 float
void vecadd(float* A, float* B, float* C) {
    for (int i = 0; i < 64; ++i) {
        float4 a = load_float4(A + i * 4);
        float4 b = load_float4(B + i * 4);
        float4 c = add_float4(a, b);
        store_float4(C + i * 4, c);
    }
}
```

**額外要求**：記憶體要**對齊**（aligned）到特定邊界（如 16、32、64 bytes），因此 NDArray 配置記憶體時通常用對齊的配置（HW3 中 `ALIGNMENT = 256`）。

### 2.2 資料佈局與 Strides ⭐

記憶體是**一維**的，多維陣列要決定怎麼攤平：

| 佈局 | 存取 `A[i, j]`（形狀 $m\times n$） | 使用者 |
|---|---|---|
| Row major（列優先） | `A[i * n + j]` | C、NumPy 預設、PyTorch |
| Column major（行優先） | `A[j * m + i]` | Fortran、MATLAB、BLAS 傳統 |
| **Strides 格式** | `A[offset + i * strides[0] + j * strides[1]]` | NumPy、PyTorch、Needle |

**Strides 格式**用一組 `strides`（每一維移動一格時，在記憶體中要跳幾個元素）一般化了前兩者：
- Row major：`strides = (n, 1)`
- Column major：`strides = (1, m)`

**Strides 的優點：很多運算不需要複製資料（只改 metadata）**：

| 運算 | 怎麼做 |
|---|---|
| **切片（slice）** `A[2:5, ::2]` | 改 `offset` 與 `shape`，strides 乘上步長 |
| **轉置（transpose）** | 交換 `strides` 與 `shape` 的順序 |
| **廣播（broadcast）** | 把被廣播維度的 stride 設為 **0**（同一個元素被重複讀取） |

**缺點**：記憶體存取可能**不連續** → 向量化困難、快取效率差。很多線性代數 kernel 要求輸入是**緊湊**（compact）的，所以需要先做 `compact()`（複製成連續佈局）。

> 這就是 PyTorch 中 `x.transpose(0,1).view(-1)` 會報錯、要求先 `.contiguous()` 的原因！

詳細實作見第 13 章與 [`code/ndarray_strides.py`](../code/ndarray_strides.py)。

### 2.3 平行化（Parallelization）

多核 CPU 可以用 OpenMP 把迴圈分給多個執行緒：

```cpp
void vecadd(float* A, float* B, float* C) {
    #pragma omp parallel for
    for (int i = 0; i < 64; ++i) {
        float4 a = load_float4(A + i * 4);
        float4 b = load_float4(B + i * 4);
        float4 c = add_float4(a, b);
        store_float4(C + i * 4, c);
    }
}
```

---

## 3. 案例研究：矩陣乘法

$C = A B^\top$（用 $B^\top$ 讓兩者都按列存取，分析較簡潔）， $A, B, C\in\mathbb{R}^{n\times n}$：

$$
C_{ij} = \sum_k A_{ik}B_{jk}
$$

### 3.1 最簡單的實作： $O(n^3)$

```cpp
float A[n][n], B[n][n], C[n][n];
for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j) {
        C[i][j] = 0;
        for (int k = 0; k < n; ++k)
            C[i][j] += A[i][k] * B[j][k];
    }
```

（ $O(n^{2.37})$ 的演算法存在，但常數太大，實務上不用。實務上的加速來自**更好地使用記憶體階層**。）

### 3.2 記憶體階層

| 層級 | 存取延遲（約） |
|---|---|
| 暫存器（Register） | ~0.5 ns（可視為與運算同速） |
| L1 快取 | ~0.5–1 ns |
| L2 快取 | ~7 ns |
| DRAM（主記憶體） | ~100–200 ns |

**運算很快，搬資料很慢。** 加速的關鍵是：**資料一旦搬到近處（暫存器、快取），就盡量重複使用**。

### 3.3 架構感知的分析：Vanilla 版本

把載入過程寫清楚：

```cpp
dram float A[n][n], B[n][n], C[n][n];
for i in range(n):
    for j in range(n):
        register float c = 0;
        for k in range(n):
            register float a = A[i][k];     // 從 DRAM 載入
            register float b = B[j][k];     // 從 DRAM 載入
            c += a * b;
        C[i][j] = c;
```

- A 的載入次數： $n^3$；B 的載入次數： $n^3$
- 暫存器使用：3 個
- **載入成本 $\approx 2\cdot\text{dramspeed}\cdot n^3$**

### 3.4 暫存器分塊（Register Tiling）⭐

把 $C$ 分成 $v_1\times v_2$ 的小塊，每塊在**暫存器**中累加：

```cpp
dram float A[n/v1][n/v3][v1][v3];
dram float B[n/v2][n/v3][v2][v3];
dram float C[n/v1][n/v2][v1][v2];

for (int i = 0; i < n/v1; ++i)
    for (int j = 0; j < n/v2; ++j) {
        register float c[v1][v2] = 0;
        for (int k = 0; k < n/v3; ++k) {
            register float a[v1][v3] = A[i][k];
            register float b[v2][v3] = B[j][k];
            c += dot(a, b.T);                // v1×v3 與 v2×v3 → v1×v2
        }
        C[i][j] = c;
    }
```

**成本分析**：
- A 的載入：外層迴圈 $\frac{n}{v_1}\cdot\frac{n}{v_2}\cdot\frac{n}{v_3}$ 次，每次 $v_1v_3$ 個元素 → $\boxed{n^3/v_2}$
- B 的載入：同理 → $\boxed{n^3/v_1}$
- 暫存器需求： $v_1v_3 + v_2v_3 + v_1v_2$

**觀察**：
- **$v_3$ 不影響載入成本** → 取 $v_3 = 1$ 減少暫存器用量
- **$v_1, v_2$ 越大，載入越少**，但受限於暫存器數量
- 載入成本從 $2n^3$ 降到 $n^3(1/v_1 + 1/v_2)$

**為什麼有效？** 每個 $a$ 被重用 $v_2$ 次（與 $v_2$ 個 $b$ 相乘），每個 $b$ 被重用 $v_1$ 次。

### 3.5 快取分塊（Cache Line Aware Tiling）

把 A 的 $b_1$ 列與 B 的 $b_2$ 列放進 **L1 快取**：

```cpp
dram float A[n/b1][b1][n];
dram float B[n/b2][b2][n];
dram float C[n/b1][n/b2][b1][b2];

for (int i = 0; i < n/b1; ++i) {
    l1cache float a[b1][n] = A[i];
    for (int j = 0; j < n/b2; ++j) {
        l1cache float b[b2][n] = B[j];
        C[i][j] = dot(a, b.T);           // 內部可再用暫存器分塊
    }
}
```

**成本分析**：
- A：DRAM → L1 共 $n^2$（每列只載入一次）
- B：DRAM → L1 共 $\frac{n}{b_1}\cdot n^2 = n^3/b_1$
- **限制**： $b_1 n + b_2 n \lt  \text{L1 快取大小}$
- 還要讓子塊的大小能被暫存器分塊整除

### 3.6 兩者結合

```cpp
for (int i = 0; i < n/b1; ++i) {
    l1cache float a[b1][n] = A[i];
    for (int j = 0; j < n/b2; ++j) {
        l1cache float b[b2][n] = B[j];
        for (int x = 0; x < b1/v1; ++x)
            for (int y = 0; y < b2/v2; ++y) {
                register float c[v1][v2] = 0;
                for (int k = 0; k < n; ++k) {
                    register float ar[v1] = a[x][k][:];
                    register float br[v2] = b[y][k][:];
                    c += dot(ar, br.T);
                }
            }
    }
}
```

$$
\text{總載入成本} = \underbrace{\text{l1speed}\cdot\left(\frac{n^3}{v_2} + \frac{n^3}{v_1}\right)}_{\text{L1} \to \text{暫存器}} + \underbrace{\text{dramspeed}\cdot\left(n^2 + \frac{n^3}{b_1}\right)}_{\text{DRAM}\to\text{L1}}
$$

每一層記憶體階層都做分塊，讓昂貴的載入盡量少。

### 3.7 核心原則：資料重用

$$
C[i][j] = \sum_k A[i][k]\times B[j][k]
$$

**$A[i][k]$ 的存取與 $j$ 無關** → 沿 $j$ 維度分塊 $v$，就能讓 $A[i][k]$ 被重用 $v$ 次。

尋找「**某個輸入的存取與某個迴圈變數無關**」的模式，就是找到重用的機會。這個原則同樣適用於卷積（第 14 章）與 GPU（第 12 章的 shared memory tiling）。

---

## 4. HW3 的 CPU 後端

| 函數 | 說明 |
|---|---|
| `Compact`、`EwiseSetitem`、`ScalarSetitem` | strides 與連續佈局間的轉換（第 13 章） |
| `EwiseAdd`、`ScalarMul`、`EwiseMaximum`、`EwiseLog`… | 逐元素運算（需處理緊湊陣列） |
| `ReduceMax`、`ReduceSum` | 沿最後一維的縮減（呼叫前先 permute + compact，讓縮減維連續） |
| `Matmul` | 樸素三層迴圈 |
| `AlignedDot` | 兩個 `TILE × TILE` 小塊相乘並累加；用 `__restrict__` 與 `__builtin_assume_aligned` 提示編譯器自動向量化 |
| `MatmulTiled` | 輸入已預先排成 `(m/T, n/T, T, T)` 的分塊格式，逐塊呼叫 `AlignedDot` |

---

## 重點整理

- 加速技巧：向量化（SIMD + 對齊）、資料佈局（strides）、平行化（OpenMP）
- Strides 讓切片、轉置、廣播（stride=0）不需複製；代價是存取不連續，常需 `compact`
- 運算快、搬資料慢 → 利用記憶體階層
- **暫存器分塊**：載入成本 $n^3/v_1 + n^3/v_2$； $v_3$ 無影響
- **快取分塊**：DRAM 載入 $n^2 + n^3/b_1$；受 L1 大小限制
- 核心原則：**找出與某迴圈變數無關的存取，沿該維分塊以重用資料**

## 自我檢測

1. 形狀 $(4, 6)$ 的 row-major 陣列，strides 是多少？轉置後呢？
2. 為什麼廣播可以用 stride = 0 實現？
3. 暫存器分塊中，為什麼 $v_3$ 不影響載入成本？
4. 若 $v_1 = v_2 = 4$，暫存器分塊相較樸素版本減少了多少 DRAM 載入？
5. 在 $C = AB^\top$ 中， $B[j][k]$ 的存取與哪個迴圈變數無關？這提供了什麼重用機會？

<details>
<summary>參考答案</summary>

1. `(6, 1)`；轉置後形狀 `(6, 4)`、strides `(1, 6)`。
2. stride 為 0 表示沿該維移動時記憶體位置不變，所以每個索引都讀到同一個元素，效果等於複製但不佔額外記憶體。
3. A 的載入量 $= \frac{n}{v_1}\frac{n}{v_2}\frac{n}{v_3}\cdot v_1v_3 = n^3/v_2$， $v_3$ 被約掉；B 同理。
4. 從 $2n^3$ 降到 $n^3/4 + n^3/4 = n^3/2$，減少 4 倍。
5. 與 $i$ 無關；沿 $i$ 分塊 $v_1$，每個 $B[j][k]$ 可重用 $v_1$ 次。

</details>

## 延伸閱讀

- Goto & van de Geijn (2008). *Anatomy of High-Performance Matrix Multiplication*
- *How to Optimize GEMM*（flame/how-to-optimize-gemm wiki）
- Siboehm. *Fast Multidimensional Matrix Multiplication on CPU from Scratch*（部落格）
