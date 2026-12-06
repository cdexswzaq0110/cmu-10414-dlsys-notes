# 中英術語對照表

依英文字母排序。括號內數字為主要出現章節。用語以台灣常見譯法為主，必要時並列中國大陸常見譯法。

| English | 中文 | 簡述 |
|---|---|---|
| Activation | 激活值 / 啟動值 | 網路中間層的輸出；反向傳播需要保留（03、19） |
| Activation Checkpointing | 激活值檢查點 / 梯度檢查點 | 只存部分層輸出，反向時重算，記憶體 $O(\sqrt N)$（19） |
| Adam | — | 結合動量與逐參數自適應學習率的優化器，含偏差修正（06） |
| Adapter | 適配器 | 插入在凍結模型中的小瓶頸模組（22） |
| Adjoint | 伴隨值 | 反向模式 AD 中 $\bar v = \partial\ell/\partial v$（04） |
| AlignedDot | — | HW3 中對齊記憶體的分塊矩陣乘法內核（10） |
| Allreduce | 全歸約 | 所有節點得到所有輸入的總和（19） |
| Arithmetic Intensity | 算術強度 | 每讀寫一個位元組的運算量，決定受算力或頻寬限制（12） |
| Autoregressive | 自迴歸 | 用過去預測下一個元素（15、17） |
| Automatic Differentiation (AD) | 自動微分 | 依計算圖機械化地計算精確導數（04） |
| Auto-tuning | 自動調校 | 搜尋最佳的張量程式排程（23） |
| Backpropagation | 反向傳播 | 反向模式自動微分在神經網路上的應用（03、04） |
| Batch Normalization | 批次正規化 | 用批次統計量正規化每個特徵；推論時用 running 統計量（08） |
| BPTT | 時間反向傳播 | 在時間展開的 RNN 上做反向傳播（15、16） |
| Broadcasting | 廣播 | 大小為 1 的維度擴展；以 stride 0 實作（05、13） |
| Bubble | 氣泡（閒置） | Pipeline 平行中裝置閒置的時間比例（19） |
| Cache Line | 快取行 | CPU 快取與記憶體交換的最小單位（通常 64 bytes）（10） |
| Causal Mask | 因果遮罩 | 遮住未來位置的注意力分數（17、18） |
| Coalesced Access | 合併存取 | 同一 warp 的執行緒存取連續位址，合併成少數交易（12） |
| Compact | 緊湊化 | 把任意 strides 的檢視複製成連續 row-major 佈局（13） |
| Computational Graph | 計算圖 | 以 DAG 表示運算與資料相依（04、05） |
| Continuous Batching | 連續批次 | LLM 服務中每步動態加入/移除請求（23） |
| Convolution | 卷積 | 深度學習中實為互相關（cross-correlation）（11、14） |
| Cooperative Fetching | 協作載入 | block 內執行緒合作把資料載入共享記憶體（12） |
| Cost Model | 成本模型 | 預測程式執行時間的模型，加速自動調校（23） |
| CUDA | — | NVIDIA 的 GPU 程式設計平台（12） |
| Data Parallelism | 資料平行 | 切分批次、每卡完整模型、梯度 allreduce（19） |
| DataLoader | 資料載入器 | 分批、打亂、套用轉換（09） |
| Detach | 分離 | 建立不追蹤梯度、共享資料的新 Tensor（05、09、16） |
| Diffusion Model | 擴散模型 | 學習逐步去噪的生成模型（20） |
| Dilate / Dilation | 擴張 | 元素間插入 0；卷積 stride 的反向需要（14） |
| Discriminator | 判別器 | GAN 中分辨真假樣本的網路（20、21） |
| Distillation | 知識蒸餾 | 用 teacher 的軟標籤訓練 student（22） |
| Dropout | 隨機失活 | 訓練時隨機歸零並縮放 $1/(1-p)$（08） |
| Eager Mode | 立即執行模式 | 建立節點時立刻計算（05） |
| ELBO | 證據下界 | VAE 最大化的對數似然下界（20） |
| Embedding | 嵌入 | 離散 id → 向量；等價於 one-hot 乘矩陣（16） |
| Exploding / Vanishing Gradient | 梯度爆炸 / 梯度消失 | 多個 Jacobian 連乘造成的梯度尺度問題（06、15） |
| Flip | 翻轉 | 沿軸反轉；以負 stride 實作（14） |
| FlashAttention | — | 分塊 + 線上 softmax + 融合的注意力 kernel（18） |
| Forward Mode AD | 前向模式自動微分 | 每次計算對一個輸入的導數（04） |
| Fused Operator | 融合運算子 | 多個運算合成一個 kernel，減少記憶體流量（09、23） |
| GAN | 生成對抗網路 | 生成器與判別器的 min-max 博弈（20、21） |
| Generator | 生成器 | 把雜訊映射成樣本的網路（20、21） |
| Gradient Clipping | 梯度裁剪 | 梯度範數超過門檻時等比例縮小（15） |
| Grid / Block / Thread | 網格 / 區塊 / 執行緒 | CUDA 的執行階層（12） |
| HBM | 高頻寬記憶體 | GPU 的主記憶體（全域記憶體）（12、18） |
| Hypothesis Class | 假設類別 | 模型能表示的函數集合（01、02） |
| im2col | — | 把卷積窗口展開成矩陣的列，轉成矩陣乘法（14） |
| Initialization | 初始化 | 決定訓練能否開始；Xavier / Kaiming（06） |
| Kaiming Initialization | Kaiming（He）初始化 | ReLU 網路用 $\sigma^2 = 2/n$（06） |
| Kernel | 核心程式 / 卷積核 | GPU 上執行的函式；或卷積的權重（11、12） |
| KV Cache | 鍵值快取 | 生成時快取過去位置的 K、V（18、23） |
| Layer Normalization | 層正規化 | 對每個樣本的特徵維正規化（08、17） |
| Lazy Mode | 延遲執行模式 | 建立計算圖，需要時才計算（05） |
| Liveness Analysis | 存活分析 | 判斷張量何時可釋放 / 重用記憶體（19） |
| LogSumExp | — | $\log\sum e^{z_i}$，需減最大值保持數值穩定（09） |
| LoRA | 低秩適配 | $W_0 + \frac{\alpha}{r}BA$，只訓練低秩矩陣（22） |
| LSTM | 長短期記憶 | 以閘門與加法 cell state 緩解梯度消失（15、16） |
| Mixed Precision | 混合精度 | 低精度計算 + fp32 主權重 + 損失縮放（19） |
| MLC (Machine Learning Compilation) | 機器學習編譯 | 把模型轉換、最佳化成特定硬體的程式（23） |
| Mode Collapse | 模式崩塌 | GAN 只產生少數幾種樣本（20） |
| Module | 模組 | 可組合的網路元件，自動收集參數（07、09） |
| Momentum | 動量 | 以梯度的指數移動平均更新（06） |
| Multi-Head Attention | 多頭注意力 | 切分維度平行做多組注意力（17、18） |
| NDArray | 多維陣列 | Needle 的底層張量：handle + shape + strides + offset（13） |
| Needle | — | 本課程打造的深度學習框架（Necessary Elements of Deep Learning）（01） |
| Nesterov Momentum | Nesterov 動量 | 在「預估的下一步位置」計算梯度（06） |
| Offset | 偏移 | NDArray 起始元素在記憶體中的位置（13） |
| Operator Fusion | 運算子融合 | 見 Fused Operator（23） |
| Optimizer | 優化器 | 依梯度更新參數（SGD、Adam）（06、09） |
| Parameter | 參數 | 需要學習的 Tensor（07、09） |
| Parameter Server | 參數伺服器 | 集中收集梯度並更新參數的架構（19） |
| Partial Adjoint | 部分伴隨 | 單一路徑的伴隨貢獻；總伴隨為其和（04） |
| PEFT | 參數高效微調 | 只訓練少量參數的適配方法（22） |
| Permute | 軸重排 | 重新排列 shape 與 strides（13） |
| Perplexity | 困惑度 | 平均交叉熵的指數（16） |
| Pipeline Parallelism | 管線平行 | 按層切分模型，micro-batch 流水線執行（19） |
| Positional Encoding | 位置編碼 | 為置換等變的注意力注入位置資訊（17） |
| Quantization | 量化 | 以低位元整數表示權重 / 激活值（22） |
| Receptive Field | 感受野 | 輸出受哪些輸入位置影響（11、17） |
| Register Tiling | 暫存器分塊 | 把小區塊放在暫存器中重用（10） |
| Reparameterization Trick | 重參數化技巧 | $z = \mu + \sigma\epsilon$ 使取樣可微（20） |
| Residual Connection | 殘差連接 | $x + F(x)$，讓梯度直通（08、11） |
| Reverse Mode AD | 反向模式自動微分 | 一次反向傳播得到純量輸出對所有輸入的梯度（04） |
| Ring Allreduce | 環狀全歸約 | 每卡通訊量約 $2\lvert g\rvert$，與卡數無關（19） |
| RNN | 循環神經網路 | 以隱藏狀態總結歷史的序列模型（15、16） |
| Roofline Model | 屋頂線模型 | 以算術強度判斷效能上限（12） |
| Schedule | 排程 | 張量程式的迴圈變換方式（23） |
| Self-Attention | 自注意力 | $\text{softmax}(QK^\top/\sqrt d)V$（17、18） |
| Shared Memory | 共享記憶體 | GPU block 內共用的高速記憶體（12） |
| SIMD | 單指令多資料 | 一條指令處理多個資料（向量化）（10） |
| Softmax Regression | Softmax 迴歸 | 多類別線性分類器（02） |
| Strides | 步幅 | 每一維前進一格在記憶體中跳過的元素數（13） |
| Tensor Core | 張量核心 | GPU 上的矩陣乘法專用單元（12、19） |
| Tensor Parallelism | 張量平行 | 把單層的矩陣切分到多張卡（19） |
| TensorTuple | — | Needle 中表示多個 Tensor 輸出的值（09） |
| Tiling | 分塊 | 把計算切成能放進快取 / 共享記憶體的區塊（10、12） |
| Topological Sort | 拓撲排序 | 依相依關係排列計算圖節點（04、05） |
| Transformer | — | 以自注意力與 FFN 組成的架構（17、18） |
| Transposed Convolution | 轉置卷積 | 乘上卷積矩陣的轉置，用於上取樣（20、21） |
| Truncated BPTT | 截斷時間反向傳播 | 分段反向傳播，隱藏狀態跨段延續但 detach（16） |
| TVM | — | 開源深度學習編譯器（23） |
| VAE | 變分自編碼器 | 以 ELBO 訓練的生成模型（20） |
| View | 檢視 | 共享記憶體、只改 metadata 的陣列（13） |
| Warp | — | GPU 上一起執行的 32 個執行緒（12） |
| Weight Decay | 權重衰減 | 每步把權重乘上 $(1-\eta\lambda)$；等價 L2 正則（06、08） |
| Xavier Initialization | Xavier（Glorot）初始化 | $\sigma^2 = 2/(n_{in} + n_{out})$（06） |
| ZeRO | 零冗餘優化器 | 切分優化器狀態 / 梯度 / 參數以消除資料平行的冗餘（19） |
