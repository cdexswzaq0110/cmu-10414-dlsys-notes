# 24 總結與未來方向

> 對應講次：最後一講「Future Directions / Course Summary」
> 對應作業：期末專題

## 學習目標

- 用一張圖串起整門課的所有元件
- 回顧每個抽象層「解決了什麼問題、付出了什麼代價」
- 了解深度學習系統的研究與產業趨勢
- 規劃課後的學習路線

---

## 1. 整門課回顧：從零打造一個深度學習框架

```
                    ┌─────────────────────────────────────────────┐
  應用模型           │  MLP · CNN/ResNet · RNN/LSTM · Transformer · GAN │  第 11、15–18、20–21 章
                    └─────────────────────────────────────────────┘
                                         ▲
                    ┌─────────────────────────────────────────────┐
  nn 函式庫          │ Module · Parameter · Optimizer · DataLoader  │  第 6–9 章（HW2）
                    │ init · BatchNorm · LayerNorm · Dropout       │
                    └─────────────────────────────────────────────┘
                                         ▲
                    ┌─────────────────────────────────────────────┐
  自動微分           │ Tensor · Op · 計算圖 · 反向模式 AD            │  第 4–5 章（HW1）
                    └─────────────────────────────────────────────┘
                                         ▲
                    ┌─────────────────────────────────────────────┐
  張量 / NDArray     │ shape · strides · offset · compact · 檢視    │  第 13 章（HW3）
                    └─────────────────────────────────────────────┘
                                         ▲
                    ┌──────────────────────┬──────────────────────┐
  硬體後端           │ CPU：分塊、SIMD       │ GPU：CUDA、共享記憶體  │  第 10、12 章（HW3）
                    └──────────────────────┴──────────────────────┘
```

上方是**機器學習**（模型怎麼設計），下方是**系統**（怎麼算得快、算得下）。這門課的核心精神：**兩者是不可分割的**。

---

## 2. 每一層的關鍵洞察

| 層 | 關鍵洞察 | 代價 / 取捨 |
|---|---|---|
| 機器學習三要素（第 1–3 章） | 假設類別 + 損失 + 優化方法；手推梯度不可擴展 | |
| 自動微分（第 4–5 章） | 反向模式 AD 用一次反向傳播得到所有梯度；梯度本身也是計算圖 | 必須保存中間值（記憶體） |
| 優化與初始化（第 6 章） | 初始化決定訓練能否開始；動量/Adam 改善條件數 | 優化器狀態佔記憶體 |
| nn 抽象（第 7–9 章） | Module 組合、參數自動收集；`.data` 避免計算圖增長 | 抽象太多會隱藏效能問題 |
| 硬體加速（第 10、12 章） | 記憶體階層 > 算力；分塊提高資料重用 | 程式複雜度大增 |
| NDArray（第 13 章） | strides 讓轉置、廣播、切片「免費」 | 非緊湊陣列需要 compact |
| 卷積（第 11、14 章） | 卷積 = 矩陣乘法（im2col）；反向傳播也是卷積 | im2col 的 $K^2$ 倍記憶體 |
| 序列模型（第 15–18 章） | RNN 的梯度問題 → 閘門；注意力讓任意位置直接互動 | 注意力 $O(T^2)$ |
| 大模型訓練（第 19 章） | checkpointing 以計算換記憶體；ring allreduce 擴展性 | 通訊、重算 |
| 生成模型（第 20–21 章） | 判別器 = 可學習的損失函數 | 訓練不穩定 |
| 適配與部署（第 22–23 章） | 低秩、量化、編譯：把大模型變得可用 | 精度損失、工程複雜度 |

---

## 3. 研究與產業趨勢

### 3.1 規模定律與系統的共同演化

- 模型越大、資料越多、計算越多 → 效果可預測地提升（scaling laws）
- **系統能力決定了能訓練多大的模型**：沒有 ZeRO / 3D 平行 / FlashAttention，就沒有今天的 LLM
- 反過來，模型架構的選擇也受硬體影響（「硬體彩票」：Transformer 之所以勝出，部分原因是它非常適合 GPU 的矩陣乘法）

### 3.2 硬體專用化

- GPU 的 Tensor Core、TPU 的脈動陣列、各家 NPU
- 低精度格式：bf16 → fp8 → fp4 / microscaling（MX）格式
- 記憶體頻寬成為主要瓶頸（HBM、近記憶體計算）
- 互連：NVLink、InfiniBand，以及大規模叢集的網路拓撲

### 3.3 編譯器與程式設計模型

- 機器學習編譯（TVM、XLA、Inductor、MLIR）
- 更高階的 kernel 語言：Triton、ThunderKittens、CUTLASS / CuTe
- 自動平行化：從「使用者手動切分」到編譯器自動決定切分策略（GSPMD、Alpa）

### 3.4 LLM 系統

- 推論服務：KV cache 管理、continuous batching、speculative decoding、prefill/decode 分離
- 長上下文：FlashAttention、ring attention、序列平行
- MoE（Mixture of Experts）：專家平行與 all-to-all 通訊
- 新架構：狀態空間模型（Mamba）、線性注意力——追求 $O(T)$ 的序列建模
- 強化學習訓練（RLHF、推理模型的 RL）帶來新的系統需求：生成與訓練交錯、權重同步

### 3.5 效率與普及

- 在邊緣裝置執行大模型（量化、蒸餾、MLC-LLM、llama.cpp）
- 能源效率與碳足跡
- 開源模型與開源系統生態

---

## 4. 課後學習路線

### 4.1 鞏固本課程

1. **完成所有作業**（HW0–HW4 + HW4 Extra），特別是 HW3 的 CUDA 後端
2. 把 Needle 與 PyTorch 對照：讀 PyTorch 的 `torch/autograd`、`torch/nn/modules`，找出與 Needle 對應的設計
3. 用 Needle 實作一個新模型作為期末專題（例如 ViT、DCGAN、Mamba-style 的線性 RNN）

### 4.2 往下深入（系統 / 硬體）

| 方向 | 資源 |
|---|---|
| GPU 程式設計 | *Programming Massively Parallel Processors*（Kirk & Hwu）；GPU MODE 社群講座 |
| ML 編譯 | Tianqi Chen 的 MLC 課程（mlc.ai）；TVM、Triton 教學 |
| 分散式訓練 | Hugging Face *Ultra-Scale Playbook*；Megatron-LM、DeepSpeed 原始碼 |
| LLM 推論 | vLLM、SGLang 原始碼；*Efficient LLM Serving* 相關論文 |
| 系統研究 | MLSys、OSDI、SOSP、ASPLOS 會議論文 |

### 4.3 往上延伸（模型）

| 方向 | 資源 |
|---|---|
| NLP / LLM | Stanford CS224N、CS336（Language Modeling from Scratch） |
| 電腦視覺 | Stanford CS231n |
| 生成模型 | Stanford CS236 |
| 大型模型系統 | CMU 11-868（LLM Systems）、Berkeley CS294 等相關課程 |

> 相關課程：本系列的姊妹專案 **CS224N 繁體中文共筆**，從 NLP 的角度涵蓋 Transformer、預訓練、後訓練與 LLM 推理。

---

## 5. 期末專題建議

好的期末專題應該**同時涉及機器學習與系統**：

| 類型 | 例子 |
|---|---|
| 在 Needle 中新增功能 | 實作 Adam 的 fused kernel；新增 `ConvTranspose`；支援 fp16；實作 FlashAttention 風格的融合注意力 |
| 效能最佳化 | 比較 im2col 與 Winograd 卷積；為 Needle 的 CUDA matmul 加入 Tensor Core |
| 新模型 | 在 Needle 上訓練 ViT / DCGAN / 擴散模型 / 小型 GPT |
| 分析研究 | 量測 checkpointing 的記憶體-時間取捨；比較不同 LoRA 秩的效果與成本 |
| 系統工具 | 為 Needle 加上 profiler、記憶體追蹤、計算圖視覺化 |

**評估方式**：除了模型準確率，也要報告**系統指標**——吞吐量（samples/s）、延遲、記憶體峰值、與 PyTorch 的比較。

---

## 重點整理

- 整門課的主線：硬體後端 → NDArray → 自動微分 → nn 函式庫 → 模型
- 每一層都在「方便性」與「效能」之間取捨；理解底層才能做出正確的取捨
- 趨勢：規模與系統共同演化、硬體專用化與低精度、編譯器自動化、LLM 專用系統
- 課後：完成作業 → 對照 PyTorch → 選一個方向（系統或模型）深入

## 自我檢測（綜合題）

1. 從 `loss.backward()` 被呼叫到參數被更新，Needle 內部依序發生了哪些事？（涵蓋 AD、NDArray、後端）
2. 舉出三個「用計算換記憶體」或「用記憶體換計算」的例子。
3. 為什麼說「記憶體頻寬」是現代深度學習系統最重要的瓶頸之一？舉兩個本課程中的例子。
4. 若要讓 Needle 支援訓練一個 10 億參數的 Transformer，你會依序加入哪些功能？

<details>
<summary>參考答案</summary>

1. 反拓撲排序計算圖 → 對每個節點把下游部分伴隨相加 → 呼叫每個 op 的 `gradient` 建立新的計算圖節點（eager 模式下立刻計算）→ 這些 op 的 `compute` 呼叫 NDArray 運算 → NDArray 對非緊湊輸入先 compact，再呼叫後端（CPU C++ / CUDA）kernel → 梯度存在各參數的 `.grad`；接著優化器用 `.data` 讀寫參數、更新動量等狀態，不建立計算圖。
2. 計算換記憶體：activation checkpointing（第 19 章）、FlashAttention 反向時重算注意力（第 18 章）、ZeRO-3 每層重新 allgather 參數。記憶體換計算：KV cache（第 18 章）、im2col 實體化展開矩陣（第 14 章）、保存前向中間值供反向使用。
3. 算力的成長遠快於記憶體頻寬，多數運算的算術強度不足以讓運算單元滿載。例子：分塊矩陣乘法與共享記憶體的動機（第 10、12 章）；逐元素運算的融合（第 9 章）；FlashAttention（第 18 章）；LLM 生成時的權重量化（第 22 章）。
4. （參考）高效能的 CUDA 後端與批次 matmul → 混合精度（fp16/bf16 + loss scaling）→ activation checkpointing → 融合注意力 kernel → 資料平行（allreduce）→ ZeRO/FSDP 切分優化器狀態與參數 → 視需要加入 tensor / pipeline 平行。10 億參數以 16 bytes/參數估算約 16 GB 訓練狀態，加上激活值，單卡可能勉強，所以記憶體相關功能優先。

</details>

## 延伸閱讀

- Sutton, *The Bitter Lesson*（2019）
- Hooker, *The Hardware Lottery*（2020）
- Kaplan et al., *Scaling Laws for Neural Language Models*（2020）；Hoffmann et al., *Chinchilla*（2022）
- Hennessy & Patterson, *A New Golden Age for Computer Architecture*（Turing Lecture, 2019）
