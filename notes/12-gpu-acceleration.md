# 12 GPU 加速與 CUDA 程式設計

> 對應講次：Lecture 12「Hardware Acceleration + GPUs」（Tianqi Chen）
> 對應作業：HW3（CUDA 後端：`ndarray_backend_cuda.cu`）

## 學習目標

- 理解 GPU 與 CPU 的設計差異
- 掌握 CUDA 程式設計模型：thread、block、grid、kernel
- 理解 GPU 記憶體階層：global、shared、register
- 理解 **shared memory 協作載入（cooperative fetching）**
- **掌握 GPU 矩陣乘法的兩層分塊**：thread 層級暫存器分塊 + block 層級 shared memory 分塊
- 理解記憶體合併存取（coalescing）與 arithmetic intensity

---

## 1. GPU vs CPU

| | CPU | GPU |
|---|---|---|
| 核心數 | 少（數個到數十個）但強大 | 多（數千個）但簡單 |
| 設計目標 | 低延遲（單執行緒快） | 高吞吐量（大量平行） |
| 控制邏輯 | 複雜（分支預測、亂序執行） | 簡單 |
| 快取 | 大 | 小（但有可程式化的 shared memory） |
| 適合 | 複雜控制流、序列任務 | 大量相同運算（矩陣、影像） |

GPU 原本為圖形渲染設計（每個像素獨立計算），恰好適合深度學習的大量矩陣運算。

**峰值算力的對比**（量級）：現代資料中心 GPU 的 FP16/BF16 Tensor Core 算力達數百 TFLOPS 到 PFLOPS 等級，比同世代 CPU 高 1–2 個數量級；記憶體頻寬（HBM）也高出約一個數量級。

---

## 2. CUDA 程式設計模型

### 2.1 SIMT（Single Instruction, Multiple Threads）

所有執行緒執行**同一段程式（kernel）**，但每個執行緒有自己的索引，處理不同的資料。

### 2.2 執行緒階層

```
Grid（一次 kernel 啟動）
├── Block (0,0)  ├── Block (1,0)  ├── Block (2,0) ...
│   ├── Thread (0,0) ... Thread (blockDim.x-1, ...)
│   └── 同一個 block 的 threads 可以共享 shared memory、互相同步
...
```

- **Thread**：最小的執行單位
- **Block**：一群 threads（最多 1024 個），在同一個 SM（Streaming Multiprocessor）上執行，可共享 **shared memory**、用 `__syncthreads()` 同步
- **Grid**：所有 blocks
- **Warp**：硬體上 32 個 threads 一組，**同步執行同一條指令**（分支發散會降低效率）

內建變數：`threadIdx`、`blockIdx`、`blockDim`、`gridDim`（各有 `.x`、`.y`、`.z`）。

### 2.3 範例：向量加法

```cpp
__global__ void VecAddKernel(float* A, float* B, float* C, int n) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;     // 全域索引
    if (i < n) {                                        // 邊界檢查！
        C[i] = A[i] + B[i];
    }
}
```

**Host 端（CPU）程式**：

```cpp
void VecAddCUDA(float* Acpu, float* Bcpu, float* Ccpu, int n) {
    float *dA, *dB, *dC;
    cudaMalloc(&dA, n * sizeof(float));               // 在 GPU 上配置記憶體
    cudaMalloc(&dB, n * sizeof(float));
    cudaMalloc(&dC, n * sizeof(float));
    cudaMemcpy(dA, Acpu, n * sizeof(float), cudaMemcpyHostToDevice);   // CPU → GPU
    cudaMemcpy(dB, Bcpu, n * sizeof(float), cudaMemcpyHostToDevice);
    int threads_per_block = 512;
    int nblocks = (n + threads_per_block - 1) / threads_per_block;      // 無條件進位
    VecAddKernel<<<nblocks, threads_per_block>>>(dA, dB, dC, n);       // 啟動 kernel
    cudaMemcpy(Ccpu, dC, n * sizeof(float), cudaMemcpyDeviceToHost);   // GPU → CPU
    cudaFree(dA); cudaFree(dB); cudaFree(dC);
}
```

> ⚠️ **CPU ↔ GPU 的資料傳輸很慢**（PCIe）。實務上要讓資料**盡量留在 GPU 上**，整個計算流程都在 GPU 完成。這就是為什麼 NDArray 要有 `device` 屬性，並且運算都在同一裝置上進行。

### 2.4 其他 GPU 程式設計模型

CUDA（NVIDIA）、OpenCL、Metal（Apple）、ROCm/HIP（AMD）、SYCL，以及更高階的 **Triton**（用 Python 寫 block 層級的 kernel）。概念大同小異。

---

## 3. GPU 記憶體階層

```
                ┌──────────── GPU ─────────────┐
                │  SM 0              SM 1 ...  │
                │ ┌──────────┐   ┌──────────┐  │
                │ │Registers │   │Registers │  │  ← 每個 thread 私有，最快
                │ │(per thr.)│   │          │  │
                │ ├──────────┤   ├──────────┤  │
                │ │ Shared   │   │ Shared   │  │  ← 每個 block 共享，很快（~L1）
                │ │ Memory   │   │ Memory   │  │
                │ └──────────┘   └──────────┘  │
                │         L2 Cache             │
                │   Global Memory (HBM/GDDR)   │  ← 所有 thread 可存取，慢
                └──────────────────────────────┘
```

| 記憶體 | 範圍 | 速度 | 大小（量級） |
|---|---|---|---|
| Register | 單一 thread | 最快 | 每個 SM 約 256KB，分給所有 threads |
| Shared memory | 同一 block | 快 | 每個 SM 約 100–228KB |
| Global memory | 全部 | 慢 | 數十 GB |

---

## 4. 範例：視窗加總（Window Sum）與 Shared Memory

計算 $B[i] = \sum_{k=-R}^{R}A[i + k]$（1D 卷積，半徑 $R$）。

### 4.1 樸素版本

```cpp
#define RADIUS 2
__global__ void WindowSumSimpleKernel(float* A, float* B, int n) {
    int out_idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (out_idx < n) {
        float sum = 0;
        for (int dx = -RADIUS; dx <= RADIUS; ++dx)
            sum += A[out_idx + dx + RADIUS];     // A 已在兩端補 RADIUS 個 0
        B[out_idx] = sum;
    }
}
```

問題：每個 $A$ 元素被**相鄰的 $2R+1$ 個 threads 重複從 global memory 讀取**。

### 4.2 Shared memory 版本：協作載入

```cpp
#define THREADS_PER_BLOCK 4
__global__ void WindowSumSharedKernel(float* A, float* B, int n) {
    __shared__ float temp[THREADS_PER_BLOCK + 2 * RADIUS];
    int base = blockDim.x * blockIdx.x;
    int out_idx = base + threadIdx.x;

    // 協作載入：block 內的 threads 一起把需要的 A 區段搬進 shared memory
    if (base + threadIdx.x < n + 2 * RADIUS)
        temp[threadIdx.x] = A[base + threadIdx.x];
    if (threadIdx.x < 2 * RADIUS && base + THREADS_PER_BLOCK + threadIdx.x < n + 2 * RADIUS)
        temp[threadIdx.x + THREADS_PER_BLOCK] = A[base + THREADS_PER_BLOCK + threadIdx.x];
    __syncthreads();                            // 等所有 thread 載入完成！

    if (out_idx < n) {
        float sum = 0;
        for (int dx = -RADIUS; dx <= RADIUS; ++dx)
            sum += temp[threadIdx.x + dx + RADIUS];   // 從 shared memory 讀
        B[out_idx] = sum;
    }
}
```

**要點**：
- 每個 $A$ 元素只從 global memory 讀**一次**（每個 block 內）
- **協作載入（cooperative fetching）**：block 內每個 thread 各負責搬一部分
- `__syncthreads()`：確保資料都載入後才開始計算

---

## 5. GPU 矩陣乘法 ⭐

計算 $C = A^\top B$（ $A, B\in\mathbb{R}^{N\times N}$，記號沿用課堂：`C[i][j] = sum_k A[k][i] * B[k][j]`）。

### 5.1 Thread 層級：暫存器分塊

每個 thread 計算 $C$ 的一個 $V\times V$ 小塊：

```cpp
__global__ void mm(float A[N][N], float B[N][N], float C[N][N]) {
    int ybase = blockIdx.y * blockDim.y + threadIdx.y;
    int xbase = blockIdx.x * blockDim.x + threadIdx.x;

    float c[V][V] = {0};
    float a[V], b[V];
    for (int k = 0; k < N; ++k) {
        a[:] = A[k, ybase*V : ybase*V + V];     // 載入 V 個 A 元素到暫存器
        b[:] = B[k, xbase*V : xbase*V + V];     // 載入 V 個 B 元素到暫存器
        for (int y = 0; y < V; ++y)
            for (int x = 0; x < V; ++x)
                c[y][x] += a[y] * b[x];          // V² 次乘加，只用了 2V 次載入
    }
    C[ybase*V : ybase*V + V, xbase*V : xbase*V + V] = c[:];
}
```

每次迴圈：載入 $2V$ 個元素、做 $V^2$ 次乘加 → 計算/載入比提升 $V/2$ 倍。

### 5.2 Block 層級：Shared memory 分塊

每個 block 計算 $C$ 的 $L\times L$ 區塊；沿 $k$ 維每次取 $S$ 列，把 $A$、 $B$ 的對應條帶（ $S\times L$）協作載入 shared memory：

```cpp
__global__ void mm(float A[N][N], float B[N][N], float C[N][N]) {
    __shared__ float sA[S][L], sB[S][L];
    float c[V][V] = {0};
    float a[V], b[V];
    int yblock = blockIdx.y, xblock = blockIdx.x;

    for (int ko = 0; ko < N; ko += S) {
        __syncthreads();
        // 協作載入：block 內所有 threads 一起搬
        sA[:, :] = A[ko : ko + S, yblock * L : yblock * L + L];
        sB[:, :] = B[ko : ko + S, xblock * L : xblock * L + L];
        __syncthreads();

        for (int ki = 0; ki < S; ++ki) {
            a[:] = sA[ki, threadIdx.y * V : threadIdx.y * V + V];   // shared → register
            b[:] = sB[ki, threadIdx.x * V : threadIdx.x * V + V];
            for (int y = 0; y < V; ++y)
                for (int x = 0; x < V; ++x)
                    c[y][x] += a[y] * b[x];
        }
    }
    int ybase = blockIdx.y * blockDim.y + threadIdx.y;
    int xbase = blockIdx.x * blockDim.x + threadIdx.x;
    C[ybase * V : ybase * V + V, xbase * V : xbase * V + V] = c[:];
}
```

**成本分析**：
- Global → shared：每個 block 讀 $2 \cdot N \cdot L$，共 $(N/L)^2$ 個 block → $\boxed{2N^3/L}$
- Shared → register：每個 thread 讀 $2 \cdot N \cdot V$，共 $(N/V)^2$ 個 thread → $\boxed{2N^3/V}$

又是**多層分塊 + 資料重用**的模式（與第 10 章 CPU 版完全對應）。

### 5.3 協作載入的實作

```cpp
int nthreads = blockDim.y * blockDim.x;
int tid = threadIdx.y * blockDim.x + threadIdx.x;
for (int j = 0; j < L * S / nthreads; ++j) {
    int y = (j * nthreads + tid) / L;
    int x = (j * nthreads + tid) % L;
    sA[y][x] = A[k + y][yblock * L + x];
}
```

相鄰的 thread（`tid` 連續）讀取**相鄰的記憶體位址** → **記憶體合併存取（memory coalescing）**：一個 warp 的 32 個存取合併成少數幾次記憶體交易。

### 5.4 更多 GPU 最佳化技巧

| 技巧 | 說明 |
|---|---|
| **Memory coalescing** | 同一個 warp 的 threads 存取連續位址 |
| **避免 shared memory bank conflict** | shared memory 分成 32 個 bank，同一 warp 存取同一 bank 的不同位址會序列化；可用 padding 解決 |
| **Software pipelining / double buffering** | 載入下一塊資料的同時計算目前這塊，隱藏記憶體延遲 |
| **Warp-level 原語** | `__shfl_sync` 等在 warp 內交換資料 |
| **Tensor Cores** | 專門做小矩陣乘加（如 16×16×16）的硬體單元，比一般 CUDA core 快數倍到十幾倍 |
| **選擇 L、V、S** | 受 shared memory 大小、暫存器數量、occupancy 限制；實務上用 auto-tuning 搜尋 |

---

## 6. Arithmetic Intensity 與 Roofline

**Arithmetic intensity（運算強度）** = FLOPs / 搬移的位元組數。

- 硬體有兩個上限：**峰值算力**（FLOPs/s）與**記憶體頻寬**（bytes/s）
- 若運算強度低於「峰值算力 / 頻寬」，效能受**記憶體頻寬**限制（memory-bound）；否則受**算力**限制（compute-bound）

| 運算 | 運算強度 | 通常 |
|---|---|---|
| 逐元素加法 $C = A + B$ | 每元素 1 FLOP / 12 bytes（fp32） | **memory-bound** |
| 矩陣乘法 $n\times n$ | $O(n)$（ $2n^3$ FLOPs / $3n^2$ 元素） | 大矩陣 **compute-bound** |
| LLM 推論（batch=1 的 matvec） | 很低 | memory-bound |

**啟示**：
- 逐元素運算很難「算」得更快，只能**減少記憶體讀寫** → **運算融合（kernel fusion）**
- 這就是 FlashAttention、torch.compile 融合等技術的動機

---

## 7. HW3 的 CUDA 後端要點

- 大部分逐元素運算：**一個 thread 處理一個輸出元素**；用 `CudaOneDim(size)` 計算 grid/block 維度
- `Compact` / `EwiseSetitem` / `ScalarSetitem`：每個 thread 由自己的**線性索引 `gid`** 反推多維索引，再用 strides 算出非緊湊陣列中的位址（第 13 章）
- 小陣列（shape、strides）以**傳值**方式（`CudaVec` 結構）傳進 kernel，不能直接傳 `std::vector`
- `ReduceMax` / `ReduceSum`：簡單版本可讓每個 thread 負責一個輸出元素、迴圈走過 `reduce_size` 個輸入
- `Matmul`：至少要寫出正確的樸素版本；進階可加入 shared memory 分塊（作業可能有額外的效能測試）

---

## 重點整理

- GPU：大量簡單核心、高吞吐量；資料搬移（CPU↔GPU、global memory）是瓶頸
- CUDA：kernel 由大量 thread 執行；thread → block（共享 shared memory、可同步）→ grid
- 記憶體階層：register（thread）→ shared（block）→ global（全部）
- Shared memory + 協作載入 + `__syncthreads()` 避免重複讀取 global memory
- 矩陣乘法：thread 層級暫存器分塊（ $V\times V$）+ block 層級 shared memory 分塊（ $L\times L$，步長 $S$）
- Coalescing、bank conflict、pipelining、Tensor Core
- Arithmetic intensity 決定 memory-bound 或 compute-bound；逐元素運算靠融合加速

## 自我檢測

1. `VecAddKernel<<<nblocks, 512>>>` 中，第 3 個 block 的第 10 個 thread 處理哪個元素？
2. 為什麼 kernel 中要做 `if (i < n)` 的邊界檢查？
3. Window sum 中，若沒有 `__syncthreads()` 會發生什麼事？
4. GPU 矩陣乘法中，block 大小 $L = 64$、thread 小塊 $V = 4$，每個 block 需要多少個 threads？
5. 為什麼逐元素運算通常是 memory-bound？如何加速？

<details>
<summary>參考答案</summary>

1. 索引從 0 開始： $512\times 2 + 9 = 1033$（若「第 3 個」指 `blockIdx.x = 2`、「第 10 個」指 `threadIdx.x = 9`）。
2. 總 thread 數會無條件進位成 block 大小的倍數，可能超過 $n$，多出的 thread 不能存取陣列範圍外的記憶體。
3. 有些 thread 可能在其他 thread 還沒把資料寫進 shared memory 前就開始讀取，得到錯誤（未初始化）的值——race condition。
4. 每個 thread 負責 $4\times4$，block 負責 $64\times64$ → $(64/4)^2 = 256$ 個 threads。
5. 每個元素只做 1 次運算卻要讀 2 個、寫 1 個數，運算強度遠低於硬體的算力/頻寬比；加速方法是運算融合，把多個逐元素運算合成一個 kernel，減少中間結果的讀寫。

</details>

## 延伸閱讀

- NVIDIA. *CUDA C++ Programming Guide*
- Kirk & Hwu. *Programming Massively Parallel Processors*
- Simon Boehm. *How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance*（部落格）
- Horace He. *Making Deep Learning Go Brrrr From First Principles*（部落格，compute/memory/overhead-bound 的經典解說）
- OpenAI Triton 教學
