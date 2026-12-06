# 19 訓練大型模型：記憶體優化與平行化

> 對應講次：Lecture 19「Training Large Models」（Tianqi Chen）
> 對應作業：無直接作業（期末專題常見主題）

## 學習目標

- 分析訓練時 GPU 記憶體的組成
- 理解推論時的**記憶體重用**（liveness 分析）
- **掌握 activation checkpointing（梯度檢查點）的原理與 $O(\sqrt N)$ 記憶體推導**
- 理解資料平行：參數伺服器 vs **allreduce**，ring allreduce 的通訊成本
- 理解模型平行：pipeline parallel（含 bubble 分析）、tensor parallel
- 了解 ZeRO 與混合精度訓練

---

## 1. 為什麼需要這一章？

模型規模的成長遠快於單一 GPU 記憶體的成長：

| 年份 | 代表模型 | 參數量 |
|---|---|---|
| 2018 | BERT-large | 3.4 億 |
| 2019 | GPT-2 | 15 億 |
| 2020 | GPT-3 | 1750 億 |
| 2022+ | 各種 LLM | 數千億～兆（含 MoE） |

而單張 GPU 的記憶體大約是數十 GB 到一兩百 GB。兩個核心挑戰：
1. **記憶體**：模型 + 訓練狀態放不進一張卡
2. **計算**：一張卡算太久 → 需要多卡/多機平行

---

## 2. 訓練時的記憶體組成

| 項目 | 大小 | 說明 |
|---|---|---|
| 模型參數 | $\Psi$ 個數 | |
| 梯度 | $\Psi$ | |
| 優化器狀態 | Adam：$2\Psi$（$m$ 與 $v$） | |
| **中間激活值（activations）** | 與 batch、序列長度、層數成正比 | 反向傳播需要 |
| 暫存 / 碎片 | | |

**混合精度 + Adam 的經典估算**（ZeRO 論文）：每個參數需要

$$
\underbrace{2}_{\text{fp16 參數}} + \underbrace{2}_{\text{fp16 梯度}} + \underbrace{4 + 4 + 4}_{\text{fp32 主權重、}m\text{、}v} = 16 \text{ bytes}
$$

70 億參數的模型 → 112 GB，**還沒算激活值**。

---

## 3. 推論的記憶體重用

推論（只有前向）時，中間結果用完就可以丟。考慮一條長鏈：

```
x → [op₁] → a₁ → [op₂] → a₂ → [op₃] → a₃ → ...
```

$a_2$ 算出來後 $a_1$ 就不再需要 → 只需要**兩塊緩衝區輪流使用**：

```
buffer A: x   → a₂ → a₄ → ...
buffer B: a₁  → a₃ → a₅ → ...
```

一般的計算圖中，框架做 **liveness 分析**：每個張量在最後一次被使用後即可釋放，或把它的記憶體分配給之後的張量（in-place、記憶體規劃）。推論的記憶體因此是 $O(1)$（相對於層數）。

**訓練不一樣**：反向傳播需要前向的中間值（例如 ReLU 的遮罩、矩陣乘法的輸入）→ 所有激活值都要保留到反向用完，記憶體 $O(N)$（$N$ 層）。

---

## 4. Activation Checkpointing（梯度檢查點）⭐

### 4.1 想法：用計算換記憶體

前向時**只保存部分層的輸出**（檢查點），反向傳播需要某段的激活值時，**從最近的檢查點重新計算**那一段的前向。

```
前向：   ■ → □ → □ → ■ → □ → □ → ■ → □ → □ → ■
              (■ = 保存的檢查點, □ = 丟棄)

反向第 3 段時：從第 3 個 ■ 重算該段的 □，用完即丟
```

### 4.2 $O(\sqrt N)$ 推導

$N$ 層，每 $k$ 層放一個檢查點：
- 檢查點記憶體：$N/k$
- 重算某一段時的臨時記憶體：$k$
- 總記憶體：$\dfrac{N}{k} + k$

對 $k$ 最小化：$k = \sqrt N$，記憶體 $= 2\sqrt N = O(\sqrt N)$。

**代價**：每一段都要多做一次前向 → 總計算量大約增加**一次前向**（約 +33%，因為反向約為前向的 2 倍）。

### 4.3 實務

- 不必所有層都重算：**選擇性重算**——只重算便宜但佔記憶體的部分（例如注意力的 softmax、dropout 遮罩、激活函數），保留昂貴的矩陣乘法輸出
- 遞迴地套用可以把記憶體降到 $O(\log N)$，代價是 $O(N\log N)$ 的計算
- PyTorch：`torch.utils.checkpoint.checkpoint(fn, *args)`

---

## 5. 平行化總覽

| 策略 | 切分什麼 | 每張卡持有 | 主要通訊 |
|---|---|---|---|
| **資料平行（DP）** | 資料（batch） | 完整模型 | 梯度 allreduce |
| **Pipeline 平行（PP）** | 模型的**層** | 部分層 | 層間的激活值 / 梯度（點對點） |
| **Tensor 平行（TP）** | 單層內的**矩陣** | 每個矩陣的一部分 | 每層內的 allreduce / allgather |
| **ZeRO / FSDP** | 優化器狀態、梯度、參數 | 一部分的訓練狀態 | reduce-scatter + allgather |

大型訓練通常**組合使用**（3D parallelism：DP × PP × TP）。

---

## 6. 資料平行 ⭐

### 6.1 基本流程

$P$ 張卡，每張持有完整模型副本：
1. 把 batch 切成 $P$ 份，各卡做前向 + 反向，得到局部梯度 $g_i$
2. **同步**：所有卡得到 $\bar g = \frac{1}{P}\sum_i g_i$
3. 各卡用 $\bar g$ 更新自己的參數（保持一致）

等價於用 $P$ 倍的 batch size 訓練。

### 6.2 方案一：參數伺服器（Parameter Server）

```
worker₁ ─push g₁─▶ ┌────────┐ ─pull w─▶ worker₁
worker₂ ─push g₂─▶ │ server │ ─pull w─▶ worker₂
worker₃ ─push g₃─▶ └────────┘ ─pull w─▶ worker₃
```

- 伺服器加總梯度、更新參數，再讓 worker 拉回
- 好處：可以做非同步更新、容錯
- 問題：伺服器的頻寬是瓶頸（要接收 $P$ 份梯度）

### 6.3 方案二：Allreduce

$$
\text{allreduce}(g_1, \dots, g_P): \text{ 每張卡都得到 } \textstyle\sum_i g_i
$$

**Ring allreduce**：把 $P$ 張卡排成環，梯度切成 $P$ 塊：
1. **reduce-scatter**（$P-1$ 步）：每步每張卡把一塊傳給下一張卡並累加 → 結束時每張卡擁有**一塊**完整加總的結果
2. **allgather**（$P-1$ 步）：再繞一圈，把加總完的各塊傳給所有人

每張卡傳送的資料量：

$$
2\cdot\frac{P-1}{P}\cdot|g| \approx 2|g|
$$

**與卡數 $P$ 幾乎無關**——這是 ring allreduce 能擴展到大量 GPU 的原因（NCCL、Horovod）。

### 6.4 通訊與計算重疊

反向傳播是**從最後一層往前**算的。最後一層的梯度算好後，立刻開始 allreduce，同時繼續計算前面層的梯度：

```
計算： [反向 L] [反向 L-1] [反向 L-2] ... [反向 1]
通訊：          [AR 梯度 L] [AR 梯度 L-1] ...      [AR 梯度 1]
```

實務上會把小梯度**分桶（bucketing）**合併後再通訊（PyTorch DDP 預設 25 MB 一桶），降低延遲開銷。

### 6.5 限制

- 每張卡仍要放**完整模型 + 優化器狀態** → 不解決記憶體問題
- 全域 batch size 很大時可能需要調整學習率（linear scaling rule + warmup）

---

## 7. ZeRO（Zero Redundancy Optimizer）

資料平行中，$P$ 張卡各存一份完全相同的參數、梯度、優化器狀態——**冗餘**。ZeRO 把它們切分到各卡：

| 階段 | 切分 | 每卡記憶體（$\Psi$ 參數，混合精度 Adam） |
|---|---|---|
| 一般 DP | 無 | $16\Psi$ |
| ZeRO-1 | 優化器狀態 | $4\Psi + 12\Psi/P$ |
| ZeRO-2 | + 梯度 | $2\Psi + 14\Psi/P$ |
| ZeRO-3（≈ FSDP） | + 參數 | $16\Psi/P$ |

ZeRO-3 在每層前向/反向前，用 **allgather** 臨時取回該層完整參數，用完即丟；梯度用 **reduce-scatter**。通訊量約為一般 DP 的 1.5 倍，換來記憶體隨 $P$ 線性下降。

---

## 8. 模型平行

### 8.1 Pipeline 平行

把網路的層切成 $P$ 段，每張卡負責一段：

```
GPU 1: 層 1-8   →  GPU 2: 層 9-16  →  GPU 3: 層 17-24  →  GPU 4: 層 25-32
```

**問題：bubble（閒置）**。若一次只送一個 batch，同時只有一張卡在工作：

```
時間 →
GPU1: F . . . . . B
GPU2: . F . . . B .
GPU3: . . F . B . .
GPU4: . . . FB . . .
```

**GPipe 的解法：micro-batch**。把一個 batch 切成 $M$ 個 micro-batch，流水線式地送入：

```
GPU1: F1 F2 F3 F4 .  .  .  .  .  .  B4 B3 B2 B1
GPU2: .  F1 F2 F3 F4 .  .  .  .  B4 B3 B2 B1 .
GPU3: .  .  F1 F2 F3 F4 .  .  B4 B3 B2 B1 .  .
GPU4: .  .  .  F1 F2 F3 F4 B4 B3 B2 B1 .  .  .
```

**bubble 比例**：

$$
\text{bubble} = \frac{P - 1}{M + P - 1}
$$

$M\gg P$ 時 bubble 變小。（1F1B 排程可以進一步降低激活值記憶體；interleaved 排程進一步降低 bubble。）

### 8.2 Tensor 平行（Megatron-LM）

把**單一層的矩陣**切到多張卡。以 MLP $Y = \text{GeLU}(XA)B$ 為例：

- $A$ **按欄切**：$A = [A_1, A_2]$，GPU $i$ 算 $\text{GeLU}(XA_i)$——GeLU 是逐元素的，可以各自算，**不需通訊**
- $B$ **按列切**：$B = \begin{bmatrix}B_1\\B_2\end{bmatrix}$，GPU $i$ 算 $\text{GeLU}(XA_i)B_i$，最後 **allreduce 相加**得到 $Y$

每個 MLP（以及每個注意力層，按 head 切）只需要一次 allreduce（前向）+ 一次（反向）。通訊非常頻繁 → 通常限制在**同一台機器內**（NVLink 高頻寬）。

---

## 9. 混合精度訓練

| 格式 | 位元 | 指數位 | 尾數位 | 範圍 | 說明 |
|---|---|---|---|---|---|
| fp32 | 32 | 8 | 23 | ~$10^{\pm38}$ | |
| fp16 | 16 | 5 | 10 | ~$6\times10^{-8}$ ~ $65504$ | 範圍小，易下溢 |
| **bf16** | 16 | 8 | 7 | 同 fp32 | 精度低但範圍大，現代主流 |
| fp8（E4M3 / E5M2） | 8 | 4 / 5 | 3 / 2 | | Hopper 之後的 GPU |

**做法**（Micikevicius et al. 2018）：
1. 保留一份 **fp32 主權重（master weights）**
2. 前向、反向用 fp16/bf16（Tensor Core 快數倍、記憶體減半）
3. 梯度轉回 fp32 更新主權重（小的更新量加到大的權重上，fp16 精度不夠會被「吃掉」）
4. **損失縮放（loss scaling）**（fp16 需要）：把 loss 乘上一個大數 $S$ 再反向，避免小梯度下溢成 0；更新前再除以 $S$。動態調整 $S$：出現 inf/nan 就減半並跳過這一步

bf16 的指數位與 fp32 相同，通常**不需要** loss scaling。

---

## 重點整理

- 混合精度 Adam：每參數約 16 bytes，還沒算激活值
- 推論：liveness 分析讓記憶體 $O(1)$；訓練要保留激活值，$O(N)$
- **Checkpointing**：每 $\sqrt N$ 層存一次，記憶體 $O(\sqrt N)$，多一次前向
- 資料平行：ring allreduce 每卡通訊量 $\approx 2|g|$，與卡數無關；通訊與反向計算重疊
- ZeRO 切分優化器狀態 / 梯度 / 參數，消除資料平行的冗餘
- Pipeline：micro-batch 降低 bubble $=(P-1)/(M+P-1)$；Tensor 平行：欄切 + 列切，一次 allreduce
- 混合精度：fp32 主權重 + 低精度計算 + 損失縮放（fp16）

## 自我檢測

1. 100 層的網路，用 checkpointing 最佳的分段大小是多少？激活值記憶體大約是原本的幾分之一？
2. 為什麼 ring allreduce 的每卡通訊量與 GPU 數量幾乎無關？
3. 4 段 pipeline、8 個 micro-batch，bubble 比例是多少？
4. Tensor 平行的 MLP 中，為什麼第一個矩陣要按欄切、第二個按列切？
5. 為什麼混合精度訓練需要 fp32 主權重？

<details>
<summary>參考答案</summary>

1. $k = \sqrt{100} = 10$；記憶體 $\approx 100/10 + 10 = 20$ 層的量，約為原本的 1/5。
2. 梯度被切成 $P$ 塊，每步每張卡只傳一塊（$|g|/P$），兩個階段共 $2(P-1)$ 步，總量 $2(P-1)|g|/P\to2|g|$。卡越多，每塊越小，總量不變（但步數增加，延遲項會隨 $P$ 增加）。
3. $(4-1)/(8+4-1) = 3/11\approx27\%$。
4. 按欄切 $A$ 讓每張卡得到 $XA$ 的一部分**欄**，非線性是逐元素的，可以在本地完成；接著按列切 $B$，每張卡的部分乘積相加就是完整結果，整個 MLP 只需一次 allreduce。若反過來切，非線性前就必須通訊。
5. 學習率 × 梯度的更新量通常比權重小好幾個數量級；fp16 只有約 3 位有效數字，加上去可能完全不改變權重（被捨入掉）。fp32 主權重保留了足夠精度來累積小更新。

</details>

## 延伸閱讀

- Chen et al., *Training Deep Nets with Sublinear Memory Cost*（2016，checkpointing；Tianqi Chen 為作者）
- Rajbhandari et al., *ZeRO: Memory Optimizations Toward Training Trillion Parameter Models*（2020）
- Huang et al., *GPipe*（2019）；Narayanan et al., *PipeDream*（2019）
- Shoeybi et al., *Megatron-LM*（2019）；Narayanan et al., *Efficient Large-Scale Language Model Training on GPU Clusters*（2021，3D parallelism）
- Micikevicius et al., *Mixed Precision Training*（2018）
- Hugging Face, *The Ultra-Scale Playbook*（大規模訓練的實務總整理）
