# 作業導讀：HW0–HW4、HW4 Extra 與 Final Project

> ⚠️ **學術誠信**：本頁只整理每份作業的**目標、需要的觀念、實作順序建議與常見陷阱**，**不提供可直接繳交的解答**。作業的價值在於親手實作；卡關時請回到對應章節的推導，或用 [`code/`](../code/README.md) 中**介面不同**的範例對照思路。
>
> 📌 本頁依公開的 2022 線上版與 2024 年版本作業整理；每學期的細節（函數名稱、評分項目、繳交方式）可能調整，**請以當期官方 notebook 為準**。

---

## 通用工作流程

```
1. 在 Colab 開啟作業 notebook（掛載 Google Drive，clone 作業 repo）
2. 依 notebook 指示實作 python/needle/ 或 src/ 中的函式
3. 本地測試：!python3 -m pytest -v -k "關鍵字"
4. 送出到 mugrade：!python3 -m mugrade submit <API_KEY> -k "關鍵字"
   （API key 在 mugrade 網站上，屬於個人憑證，不要寫進公開的程式碼或筆記中）
5. 後面的作業會沿用前面作業的程式碼 → 每份都要寫對
```

### 通用除錯技巧

| 技巧 | 說明 |
|---|---|
| 數值梯度檢查 | 每個新 op 的 `gradient` 都先用中央差分驗證（第 4–5 章；HW1 提供 `gradient_check`） |
| 與 NumPy / PyTorch 對照 | 同樣的輸入、同樣的權重，比較前向與梯度 |
| 印形狀 | 90% 的錯誤是形狀錯誤；Needle **沒有自動廣播** |
| 檢查 dtype | 測試常要求 `float32`；Python 純量與 NumPy 運算可能升級成 `float64` |
| 縮小問題 | 先用 batch=1、很小的維度、單一時間步除錯 |
| `-k` 篩選測試 | 一次只跑一個 op 的測試 |

---

## HW0：基礎複習（診斷作業）

**目標**：確認你具備課程所需的 Python / NumPy / C++ / 機器學習基礎。官方明確表示：若 HW0 做得非常吃力，代表先備知識可能不足。

| 任務 | 觀念 | 對應章節 |
|---|---|---|
| `add` | 熟悉 mugrade 流程 | — |
| `parse_mnist` | 讀取 gzip 壓縮的 IDX 二進位格式（`struct` 解析標頭、大端序）、正規化到 $[0, 1]$ 的 `float32` | 02 |
| `softmax_loss` | 數值穩定的平均 softmax 交叉熵 | 02 |
| `softmax_regression_epoch` | 小批次 SGD；梯度 $\frac{1}{B}X^\top(Z - I_y)$ | 02 |
| `nn_epoch` | 兩層 ReLU 網路的手推反向傳播 | 03 |
| `softmax_regression_epoch_cpp` | 用 C++ 重寫一個 epoch（pybind11），手寫矩陣乘法迴圈 | 02、10 |

**常見陷阱**：
- 影像像素是 `uint8`，要先轉 `float32` 再除以 255；標籤是 `uint8`
- 小批次的梯度要**除以批次大小**；最後一個不足的批次依題目要求處理
- 不要 shuffle（測試要求固定順序）
- C++ 版本：陣列是**一維 row-major**，索引 `X[i * n + j]`；注意 `size_t` 與 `int` 的混用、整數除法
- 原地更新參數（`theta -= ...`），測試會檢查傳入的陣列被修改

---

## HW1：自動微分

**目標**：實作 Needle 的反向模式自動微分。

**實作順序建議**：
1. **前向 `compute`**：各 op 用 NumPy 實作（`EWiseAdd`、`AddScalar`、`EWiseMul`、`MulScalar`、`PowerScalar`、`EWiseDiv`、`DivScalar`、`Transpose`、`Reshape`、`BroadcastTo`、`Summation`、`MatMul`、`Negate`、`Log`、`Exp`、`ReLU` 等）
2. **反向 `gradient`**：回傳的是 **Tensor**（用 Needle 的 op 組合），所以梯度本身也形成計算圖
3. **`find_topo_sort`**：DFS 後序走訪
4. **`compute_gradient_of_variables`**：反拓撲序、部分伴隨相加
5. 用 Needle 重寫 softmax loss 與兩層網路的訓練

| 觀念 | 對應章節 |
|---|---|
| 部分伴隨、多路徑相加 | 04 |
| 擴展計算圖（梯度也是圖） | 04、05 |
| `Value` / `Tensor` / `Op`、`cached_data`、lazy vs eager | 05 |
| `.data` / `detach` 與參數更新 | 05、09 |

**常見陷阱**：
- **`BroadcastTo` 的梯度**：要對「被廣播的軸」求和，**包括**原本大小為 1 的軸與新增的前導軸，最後 reshape 回輸入形狀
- **`Summation` 的梯度**：先把 out_grad reshape 成「被縮減的軸大小為 1」的形狀，再 broadcast 回輸入形狀；`axes=None` 要特別處理
- **`MatMul` 的梯度**：批次維度被廣播時，梯度要對多出來的前導維求和
- **`Transpose`**：預設交換**最後兩軸**（不是全部反轉）；指定 `axes` 時只交換那兩軸
- `PowerScalar` 的梯度 $n x^{n-1}$；`EWiseDiv` 對分母的梯度 $-a/b^2$
- 訓練迴圈中更新參數要用 `.data` / `.numpy()` 建立新的、與計算圖斷開的 Tensor，否則計算圖無限增長
- `float32`：`Tensor` 建立時注意 dtype

---

## HW2：神經網路函式庫

**目標**：在 Needle 上打造類似 `torch.nn` / `torch.optim` / `torch.utils.data` 的函式庫，並訓練 MLP-ResNet 分類 MNIST。

| 部分 | 內容 | 對應章節 |
|---|---|---|
| `init` | `xavier_uniform/normal`、`kaiming_uniform/normal`（含 gain） | 06 |
| `nn` | `Linear`、`ReLU`、`Sequential`、`SoftmaxLoss`（需要 `LogSumExp` op）、`LayerNorm1d`、`BatchNorm1d`、`Flatten`、`Dropout`、`Residual` | 07–09 |
| `optim` | `SGD`（momentum、weight decay）、`Adam`（bias correction、weight decay） | 06、09 |
| `data` | `RandomFlipHorizontal`、`RandomCrop`、`MNISTDataset`、`DataLoader` | 09 |
| 模型 | `ResidualBlock`、`MLPResNet`、`train_epoch` / `evaluate`、`train_mnist` | 08、09 |

**常見陷阱**：
- `LogSumExp`：前向減最大值（`keepdims` 版本），梯度 = softmax；處理 `axes=None` 與多軸
- `Linear` 的 bias：初始化為 `(out_features, 1)` 的 kaiming 再 reshape 成 `(1, out_features)`（依題目說明），前向時 `broadcast_to`
- **BatchNorm**：訓練用批次統計量並更新 running mean/var（用 `.data`，不要建立計算圖；注意 running var 用無偏或有偏估計依題目）；`eval` 模式用 running 統計量
- **Dropout**：訓練時以 $1-p$ 保留並**除以 $1-p$**；eval 時恆等
- `SGD` 的動量公式依題目： $u \leftarrow \beta u + (1-\beta)g$（與 PyTorch 的 $u\leftarrow\beta u + g$ 不同！）
- `Adam`：bias correction 用的步數 $t$ 從 1 開始；weight decay 加到梯度上
- 優化器更新要產生 `float32`；`grad` 為 `None` 的參數跳過
- `DataLoader`：每次 `__iter__` 都重新 shuffle；批次切分用索引
- `RandomCrop` 的平移方向與補零位置要和題目定義一致

---

## HW3：NDArray 後端（CPU + CUDA）⭐ 最硬的一份

**目標**：把 Needle 的底層從 NumPy 換成自己的 `NDArray`，並實作 C++ 與 CUDA 後端。

| 部分 | 內容 | 對應章節 |
|---|---|---|
| Python `ndarray.py` | `reshape`、`permute`、`broadcast_to`、`__getitem__`（全部只改 metadata） | 13 |
| CPU `ndarray_backend_cpu.cc` | `Compact`、`EwiseSetitem`、`ScalarSetitem`、逐元素與純量運算、`ReduceMax` / `ReduceSum`、`Matmul`、`MatmulTiled`（含 `AlignedDot`） | 10、13 |
| CUDA `ndarray_backend_cuda.cu` | 同上的 CUDA 版本；矩陣乘法 kernel | 12、13 |

**實作順序建議**：Python 檢視運算 → CPU compact/setitem → CPU 逐元素 → CPU 縮減 → CPU matmul（先 naive 再 tiled）→ CUDA 同樣順序。

**常見陷阱**：
- 任意維度的 compact：用「里程表」或「由線性索引反推多維索引」（第 13 章、[`code/ndarray_strides.py`](../code/ndarray_strides.py)）
- `__getitem__`：處理負數索引、省略的維度、整數索引轉成長度 1 的 slice
- `reshape` 前若不緊湊要報錯或先 compact（依題目）
- `MatmulTiled`：輸入已經是 `(m/T, n/T, T, T)` 的分塊佈局；`AlignedDot` 的 `__restrict__` 與對齊是給編譯器向量化的提示
- CUDA：thread / block 數量計算（向上取整）、邊界檢查 `if (gid < size)`、`cudaMalloc` 後別忘了錯誤檢查
- C++ 修改後要**重新編譯**（`make`），Colab 上需要 GPU runtime 才能測 CUDA
- 縮減運算：Python 端先 permute 讓縮減軸在最後，再 compact

---

## HW4：卷積網路與序列模型

**目標**：把前三份作業整合在新的 NDArray 後端上，加入卷積與循環網路，訓練 ResNet-9（CIFAR-10）與 LSTM 語言模型（Penn Treebank）。

| 部分 | 內容 | 對應章節 |
|---|---|---|
| 搬移 | 把 HW1–HW3 的實作移植到新的後端（`array_api` 換成 NDArray） | 13 |
| 新 op | `Tanh`、`Stack`、`Split`、`Flip`、`Dilate`、`UnDilate`、`Conv`（含 padding、stride） | 09、11、14 |
| nn | `Conv`（對外 NCHW）、`BatchNorm2d`、`RNNCell`、`RNN`、`LSTMCell`、`LSTM`、`Embedding` | 11、14–16 |
| 資料 | `CIFAR10Dataset`、PTB 的 `Dictionary`、`Corpus`、`batchify`、`get_batch` | 16 |
| 模型 | `ResNet9`、`LanguageModel`；訓練與評估迴圈 | 11、16 |

**常見陷阱**：
- `Conv` 的權重初始化：fan_in $= C_{in}\times K\times K$、fan_out $= C_{out}\times K\times K$
- `nn.Conv` 用 "same" padding（ $K//2$），且輸入輸出是 NCHW，內部要轉 NHWC
- `Conv.gradient`：先用一維、單通道手推，再推廣；stride > 1 要 dilate out_grad；用數值梯度與 [`code/conv_im2col.py`](../code/conv_im2col.py) 的 col2im 結果比對
- `Flip` 的梯度是 flip 自己；`Dilate` 與 `UnDilate` 互為梯度
- `Stack` / `Split` 互為梯度，依賴 `TensorTuple`（第 9 章）
- LSTM：閘門順序 i, f, g, o；`h0`、`c0` 的形狀 `(num_layers, bs, hidden)`；每層的輸出是下一層的輸入
- 語言模型訓練：每個 bptt 區塊後 **detach** 隱藏狀態（LSTM 是 tuple，兩個都要）
- `batchify` 的 reshape 方向（讓每欄是連續文字）
- BatchNorm2d：把 `(N, C, H, W)` 轉成 `(N·H·W, C)` 後套用 BatchNorm1d 的邏輯
- 訓練很慢：確認用的是 CUDA 後端、`compact` 沒有被不必要地反覆呼叫

---

## HW4 Extra：Transformer（10-714）

**目標**：在 Needle 上實作 Transformer，並在 PTB 上與 LSTM 語言模型比較。

| 元件 | 觀念 | 對應章節 |
|---|---|---|
| `MultiHeadAttention` | 縮放點積注意力、因果遮罩、softmax、dropout | 17、18 |
| `AttentionLayer` | q/k/v 投影、拆成多頭、合併、輸出投影；Pre-Norm | 17、18 |
| `TransformerLayer` | 注意力 + FFN，殘差與 LayerNorm | 17 |
| `Transformer` | 可學習的位置嵌入 + 多層 | 17 |

**常見陷阱**：
- 批次矩陣乘法的形狀與廣播（Needle 沒有自動廣播）
- `(B, T, h, d)` ↔ `(B, h, T, d)` 的 transpose 後 reshape 要 compact
- 遮罩的 $-\infty$：與 `exp`、相乘時避免 NaN
- 縮放用 $\sqrt{d_{head}}$
- 輸入形狀約定：沿用 HW4 語言模型的 `(T, B)` 時要轉換成 batch-first（或反之）

---

## Final Project

**要求**（依 Fall 2026 官方說明）：在 **Needle**（不是 PyTorch）中實作一個非平凡的模型或系統元件，2–3 人一組。評分：提案 5%、中期檢查 5%、影片 25%、報告與程式 65%。

題目構想請見 [第 24 章 §5](../notes/24-future-directions.md#5-期末專題建議)。好的專題：
- 同時有**機器學習**（模型能訓練起來、有合理的準確率）與**系統**（效能量測、與 PyTorch 比較、記憶體分析）
- 有清楚的**正確性驗證**（梯度檢查、與參考實作比對）
- 範圍可控：先做出最小可行版本，再逐步加功能

---

## 推薦的檢查清單（每份作業送出前）

- [ ] 所有本地測試通過（`pytest -v`）
- [ ] 新增的 op 都做過數值梯度檢查
- [ ] dtype 為 `float32`
- [ ] 沒有在參數更新中建立計算圖（訓練多個 epoch 記憶體不增長）
- [ ] 前面作業的程式碼也已更新到最新（後面作業會依賴）
- [ ] 沒有把個人的 mugrade API key 提交到公開的 repo
