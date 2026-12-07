# 23 模型部署與機器學習編譯

> 對應講次：Lecture「Model Deployment」與「Machine Learning Compilation」（Tianqi Chen）
> 對應作業：無（延伸學習：Tianqi Chen 的 MLC 課程 mlc.ai）

## 學習目標

- 理解模型部署面臨的挑戰：硬體多樣、延遲/記憶體/功耗限制
- 認識推論引擎與部署工作流程
- **理解機器學習編譯（MLC）的抽象層次：計算圖 IR 與張量程式 IR**
- 掌握圖層級最佳化（運算子融合、常數折疊、佈局轉換）
- 掌握張量程式層級的變換（分塊、重排、向量化、平行化、張量化）
- 理解基於搜尋的自動調校（AutoTVM / Ansor / MetaSchedule）與 cost model
- 認識現代工具鏈：TVM、`torch.compile`（Dynamo + Inductor + Triton）、LLM 服務系統

---

## 1. 部署的挑戰

訓練通常在資料中心的 GPU 上完成，部署卻可能在：

| 環境 | 特性 | 限制 |
|---|---|---|
| 雲端伺服器 GPU | 高吞吐 | 成本、延遲 SLA |
| 手機 | ARM CPU、行動 GPU、NPU | 記憶體、功耗、散熱 |
| 瀏覽器 | WebGPU / WebAssembly | 沙盒、沒有原生函式庫 |
| 嵌入式 / IoT | 微控制器 | KB 級記憶體 |
| 專用加速器 | TPU、各家 NPU | 專屬指令集 |

**核心矛盾**：模型 $M$ 種 × 硬體 $H$ 種。若每種運算子在每種硬體上都要手寫最佳化的 kernel，工作量是 $O(M\cdot H)$，而且新的運算子（例如新的注意力變體）無法立刻受益。

---

## 2. 推論引擎與部署流程

```
訓練框架（PyTorch / JAX）
      │  匯出（TorchScript / torch.export / ONNX）
      ▼
計算圖表示
      │  最佳化 + 編譯
      ▼
推論引擎 / 執行期
  ├─ TensorRT（NVIDIA GPU）
  ├─ ONNX Runtime（跨平台）
  ├─ TFLite / LiteRT、Core ML（行動裝置）
  ├─ TVM / MLC-LLM（多種硬體、含瀏覽器）
  └─ llama.cpp、vLLM、SGLang、TensorRT-LLM（LLM 專用）
```

推論相對訓練的特殊性：
- 不需要反向傳播 → 可以激進地融合運算、重用記憶體（第 19 章 liveness）
- 參數是**常數** → 可以預先折疊、預先轉換佈局
- BatchNorm 可以**折疊**進前一層卷積的權重與 bias

**BatchNorm 折疊**：推論時 BN 是逐通道的仿射變換 $y = \gamma\frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta$，接在卷積 $x = W \ast z + b$ 後面，可以合成一個新的卷積：

$$
W' = \frac{\gamma}{\sqrt{\sigma^2+\epsilon}}W, \qquad b' = \frac{\gamma(b - \mu)}{\sqrt{\sigma^2+\epsilon}} + \beta
$$

---

## 3. 機器學習編譯（MLC）的抽象 ⭐

**MLC 的定義**：把機器學習的執行從**開發形式**（訓練框架中的模型）轉換、最佳化成**部署形式**（特定硬體上可執行的程式）的過程。

### 3.1 兩層抽象

| 層次 | 表示什麼 | 例子 | 最佳化 |
|---|---|---|---|
| **計算圖 IR**（graph-level） | 運算子之間的資料流 | Relax（TVM）、FX Graph、MLIR 的高層 dialect | 融合、常數折疊、佈局轉換、記憶體規劃 |
| **張量程式 IR**（tensor-level / loop-level） | 單一（或融合後）運算子的迴圈程式 | TensorIR（TVM）、Triton、Halide | 分塊、重排、向量化、平行化、張量化 |

最底層再交給 LLVM / NVCC / Metal 等產生機器碼。

### 3.2 一個例子：Linear + ReLU

計算圖層級：

```
x ──▶ [matmul W] ──▶ [add b] ──▶ [relu] ──▶ y
```

張量程式層級（融合後，原始版本）：

```python
for i in range(n):
    for j in range(m):
        Y[i, j] = 0
        for k in range(d):
            Y[i, j] += X[i, k] * W[k, j]
        Y[i, j] = max(Y[i, j] + B[j], 0)
```

---

## 4. 圖層級最佳化

### 4.1 運算子融合（Operator Fusion）

把多個運算子合併成一個 kernel：
- 中間結果留在暫存器 / 共享記憶體，不寫回全域記憶體
- 減少 kernel 啟動開銷

常見的融合模式（TVM 的分類）：

| 運算子種類 | 例子 | 可融合方式 |
|---|---|---|
| 逐元素（injective / elementwise） | add、relu、cast | 任意串接融合 |
| 縮減（reduction） | sum、max | 可融合前面的逐元素運算 |
| 複雜輸出可融合（complex-out-fusable） | conv、matmul | 可融合**後面**的逐元素運算（epilogue） |
| 不透明（opaque） | sort、外部函式庫呼叫 | 不融合 |

例：`conv → bn → relu` 融合成一個 kernel；Transformer 中的 `matmul → bias → gelu` 融合。

### 4.2 其他圖最佳化

- **常數折疊**：輸入全是常數的子圖在編譯時就算好
- **公共子表達式消除**、死碼消除
- **佈局轉換**：例如 NCHW → NCHW16c（把通道維切塊放到最內層，配合 SIMD），在整個圖中盡量減少佈局轉換的次數
- **記憶體規劃**：靜態分配所有中間張量的位置，重用記憶體

---

## 5. 張量程式最佳化 ⭐

把同一個數學運算寫成不同的迴圈結構，效能可以差好幾個數量級（第 10、12 章）。常見的**程式變換（schedule primitives）**：

| 變換 | 作用 | 第幾章學過 |
|---|---|---|
| `split` | 把一個迴圈拆成兩層（外層 × 內層） | 第 10 章分塊 |
| `reorder` | 改變迴圈順序（影響記憶體存取模式） | 第 10 章 |
| `tile`（split + reorder） | 二維/多維分塊，提升快取重用 | 第 10、12 章 |
| `vectorize` | 最內層迴圈用 SIMD 指令 | 第 10 章 |
| `parallel` | 外層迴圈多執行緒 | 第 10 章 |
| `bind` | 把迴圈綁定到 GPU 的 blockIdx / threadIdx | 第 12 章 |
| `cache_read` / `cache_write` | 把資料先載入共享記憶體 / 暫存器 | 第 12 章 |
| `unroll` | 展開迴圈 | |
| `compute_at` | 把一個運算移到另一個運算的迴圈內（融合） | |
| **`tensorize`** | 把一段迴圈替換成硬體的矩陣指令（Tensor Core 的 `mma`） | |

### 5.1 TensorIR 範例（TVM）

```python
@T.prim_func
def mm_relu(A: T.Buffer((128, 128), "float32"),
            B: T.Buffer((128, 128), "float32"),
            C: T.Buffer((128, 128), "float32")):
    Y = T.alloc_buffer((128, 128), "float32")
    for i, j, k in T.grid(128, 128, 128):
        with T.block("Y"):
            vi, vj, vk = T.axis.remap("SSR", [i, j, k])   # S=空間軸, R=縮減軸
            with T.init():
                Y[vi, vj] = T.float32(0)
            Y[vi, vj] = Y[vi, vj] + A[vi, vk] * B[vk, vj]
    for i, j in T.grid(128, 128):
        with T.block("C"):
            vi, vj = T.axis.remap("SS", [i, j])
            C[vi, vj] = T.max(Y[vi, vj], T.float32(0))

sch = tvm.tir.Schedule(mm_relu)
block_Y = sch.get_block("Y")
i, j, k = sch.get_loops(block_Y)
j0, j1 = sch.split(j, factors=[None, 4])        # 內層 4 個元素
sch.reorder(j0, k, j1)                          # 讓 k 在 j1 外面 → j1 可以向量化
sch.reverse_compute_at(sch.get_block("C"), j0)  # 把 ReLU 融合進來
```

（介面依 TVM 版本可能不同，這裡展示概念。）

**變換是「保持語意」的**：不管怎麼 split/reorder，計算結果都相同；改變的只有執行效率。這讓「找最快的寫法」變成一個**搜尋問題**。

---

## 6. 自動調校（Auto-tuning）

### 6.1 為什麼要搜尋？

同一個矩陣乘法，可能的 schedule 有：分塊大小（每一層幾種選擇）× 迴圈順序 × 向量化寬度 × 展開因子 × 執行緒配置……輕易超過 $10^9$ 種組合。最佳選擇依硬體、形狀而異，人工很難窮舉。

### 6.2 搜尋框架

```
         ┌──────────────────────────────┐
         │   搜尋空間（schedule 範本 /    │
         │   自動產生的變換組合）          │
         └──────────────┬───────────────┘
                        ▼
   ┌─────────▶ 搜尋演算法（演化演算法、模擬退火）
   │                    │ 候選程式
   │                    ▼
   │            Cost Model（ML 模型預測執行時間）
   │                    │ 挑出最有希望的幾個
   │                    ▼
   │            在真實硬體上量測
   │                    │
   └──── 用量測結果更新 cost model ◀──┘
```

- **AutoTVM**：人寫 schedule 範本（定義可調參數），機器搜尋參數
- **Ansor**：自動產生搜尋空間（不需範本），階層式取樣 + 演化搜尋
- **MetaSchedule**：統一的可程式化搜尋框架（TVM Unity）
- **Cost model**：用 XGBoost 或神經網路，從程式特徵預測執行時間——因為真實量測很慢（每次編譯+執行要秒級），用模型過濾掉大部分候選

這就是「**用機器學習來最佳化機器學習系統**」。

---

## 7. 現代工具鏈

### 7.1 `torch.compile`（PyTorch 2）

```python
model = torch.compile(model)      # 一行啟用
```

- **TorchDynamo**：在 Python bytecode 層級攔截，把 PyTorch 程式擷取成 FX 計算圖（遇到無法擷取的 Python 程式就 graph break，回退到 eager）
- **AOTAutograd**：預先追蹤出反向傳播的計算圖
- **TorchInductor**：圖層級最佳化 + 融合，為 GPU 產生 **Triton** kernel、為 CPU 產生 C++/OpenMP 程式

### 7.2 Triton

以「**區塊（block）**」為單位寫 GPU kernel 的 Python DSL：程式設計者決定每個 program 處理哪個資料區塊，編譯器負責區塊內的執行緒分配、共享記憶體、合併存取。

```python
@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, x + y, mask=mask)
```

比 CUDA 簡單得多，效能常常接近手寫 CUDA；FlashAttention 也有 Triton 版本。

### 7.3 LLM 服務系統

| 技術 | 解決的問題 |
|---|---|
| KV cache（第 18 章） | 避免重算歷史 |
| **Continuous batching**（Orca） | 請求長度不一；在每個生成步驟動態加入/移除請求，而不是等整批結束 |
| **PagedAttention**（vLLM） | KV cache 像作業系統的虛擬記憶體一樣分頁管理，減少碎片、支援共享前綴 |
| 前綴快取（RadixAttention，SGLang） | 多個請求共享相同的系統提示 |
| Speculative decoding | 小模型草擬多個 token，大模型一次驗證 |
| 權重量化（第 22 章） | 記憶體頻寬瓶頸 |
| Prefill / decode 分離 | prefill 計算受限、decode 記憶體受限，分到不同硬體 |

### 7.4 MLC-LLM / WebLLM

用 TVM 的 MLC 流程，把同一個 LLM 編譯部署到 CUDA、Metal、Vulkan、Android、iOS，甚至**瀏覽器（WebGPU）**——展示了「一次編譯、到處部署」的 MLC 願景。

---

## 8. 與本課程的連結

| 本課程學到的 | 在 MLC 中的角色 |
|---|---|
| 計算圖、自動微分（第 4–5 章） | 計算圖 IR、AOTAutograd |
| NDArray、strides、compact（第 13 章） | 佈局轉換、記憶體規劃 |
| CPU 分塊、向量化（第 10 章） | 張量程式變換 |
| CUDA 共享記憶體分塊（第 12 章） | GPU schedule（cache_read、bind） |
| 融合運算子（第 9 章） | 圖層級融合 |
| im2col、卷積實作（第 14 章） | 運算子的多種實作策略，由搜尋決定 |

**整門課的觀點**：深度學習系統 = 一連串的抽象層；MLC 是把這些抽象**自動化**的方法。

---

## 重點整理

- 部署挑戰： $M$ 模型 × $H$ 硬體；推論可以利用「參數是常數、不需反向」進行激進最佳化（BN 折疊、融合、記憶體重用）
- MLC 兩層抽象：計算圖 IR（融合、佈局、常數折疊）與張量程式 IR（split、reorder、vectorize、bind、tensorize）
- 程式變換保持語意 → 最佳化變成搜尋問題；cost model 加速搜尋
- `torch.compile` = Dynamo（擷取圖）+ AOTAutograd + Inductor（產生 Triton/C++）
- LLM 服務：KV cache、continuous batching、PagedAttention、speculative decoding、量化

## 自我檢測

1. 推論時為什麼能把 BatchNorm 折疊進卷積？訓練時為什麼不行？
2. 為什麼 `matmul → relu` 可以融合，但 `relu → matmul` 通常不融合成同一個 kernel？
3. 舉例說明一個 schedule 變換為什麼「不改變結果但改變效能」。
4. 自動調校中為什麼需要 cost model，而不是每個候選都在硬體上量測？
5. continuous batching 解決了靜態批次的什麼問題？

<details>
<summary>參考答案</summary>

1. 推論時 BN 使用固定的 running mean/var，是一個固定的逐通道仿射變換，可以與前面的線性運算（卷積）合併。訓練時 BN 使用**當前批次**的統計量，每個批次都不同，而且需要對統計量反向傳播，無法預先合併。
2. matmul 的輸出元素算完後可以立刻套用 relu（epilogue 融合，在暫存器中完成）。`relu → matmul` 中，matmul 會**多次讀取**每個輸入元素，若融合就要重複計算 relu，或在 matmul 的載入階段做（prologue 融合，可行但較少見、收益小）；通常 relu 很便宜，主要問題是 matmul 的分塊結構讓融合變複雜。
3. 例如把矩陣乘法的迴圈順序從 `i, j, k` 換成 `i, k, j`：同樣是把所有 $A_{ik}B_{kj}$ 加到 $C_{ij}$，加法的組合相同（浮點誤差可能有微小差異），但最內層 `j` 存取 `B[k, j]` 與 `C[i, j]` 都是連續記憶體，快取命中率與向量化能力大幅提升。
4. 真實量測需要編譯、上傳到裝置、多次執行取平均，每個候選可能要數秒；搜尋空間有數十億種。cost model 預測一次只要微秒，可以快速過濾，只把最有希望的少數候選送去量測。
5. 靜態批次中，整批要等最長的請求生成完才結束，短請求完成後其位置閒置（浪費算力），新請求也要等下一批。continuous batching 在每個解碼步驟都可以移除完成的請求、加入新請求，大幅提高 GPU 利用率與吞吐量。

</details>

## 延伸閱讀

- Chen et al., *TVM: An Automated End-to-End Optimizing Compiler for Deep Learning*（OSDI 2018）
- Zheng et al., *Ansor*（OSDI 2020）；Shao et al., *Tensor Program Optimization with Probabilistic Programs*（MetaSchedule，NeurIPS 2022）
- Feng et al., *TensorIR*（ASPLOS 2023）
- Tillet et al., *Triton: An Intermediate Language and Compiler for Tiled Neural Network Computations*（2019）
- Ansel et al., *PyTorch 2*（ASPLOS 2024）
- Yu et al., *Orca*（OSDI 2022）；Kwon et al., *vLLM / PagedAttention*（SOSP 2023）；Zheng et al., *SGLang*（2024）
- Tianqi Chen, *Machine Learning Compilation* 線上課程（mlc.ai）
