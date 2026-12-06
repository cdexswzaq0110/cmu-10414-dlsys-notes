# 可執行範例

所有範例只需要 **Python 3.9+ 與 NumPy**，不需要 GPU、PyTorch 或課程的作業檔案。

```bash
pip install numpy
cd code
python mini_needle.py
```

> ⚠️ 這些程式是為了**理解觀念**而寫的簡化版本，介面刻意與官方作業不同，**不能直接拿來繳交作業**。建議先自己完成作業，再拿這裡的程式對照思路或當作數值參考答案。

| 檔案 | 內容 | 對應章節 |
|---|---|---|
| [`mini_needle.py`](mini_needle.py) | 約 400 行的迷你 Needle：`Tensor` / `Op` / 計算圖、反向模式自動微分（反拓撲序 + 部分伴隨相加）、16 種 op 的梯度、`Module` / `Parameter` / `Linear` / `Sequential` / `SoftmaxLoss`、`SGD`（momentum、weight decay）/ `Adam` | 04、05、06、07、09 |
| [`ndarray_strides.py`](ndarray_strides.py) | 用「一維記憶體 + shape/strides/offset」表示多維陣列：reshape、permute、broadcast（stride 0）、切片、flip（負 stride）都只改 metadata；compact 的里程表法與 gid 反推法；setitem；縮減；分塊矩陣乘法的 tile 檢視 | 10、13 |
| [`conv_im2col.py`](conv_im2col.py) | 卷積的三種實作（7 層迴圈、對 kernel 位置做矩陣乘法、`as_strided` im2col），padding / stride，執行時間比較；反向傳播：一維的「翻轉 kernel」驗證、二維多通道的 col2im 梯度與數值梯度比對 | 11、14 |
| [`gan_toy.py`](gan_toy.py) | 用 `mini_needle` 訓練 GAN 學習二維高斯分佈；示範兩個優化器、`detach` 的時機，以及把判別器封裝成 `GANLoss` 模組 | 20、21 |

## 預期輸出（節錄）

**`mini_needle.py`**

```
[1] 各 Op 的梯度檢查（解析梯度 vs 中央差分）
  ✅ EWiseAdd                     最大誤差 3.0e-10
  ✅ Batch MatMul (廣播)          最大誤差 4.1e-09
  ✅ BroadcastTo (4,)->(3,4)      最大誤差 4.0e-09
  ✅ LogSumExp(axis=1)            最大誤差 1.2e-09
  ...（共 16 項）
[2] 擴展計算圖 → 二階導數：d²(x³)/dx² 在 x=3 應為 18（dy/dx = 27）
  dy/dx = 27.0，d²y/dx² = 18.0
[3] 用迷你 Needle 訓練兩層 MLP（螺旋資料，3 類）
  epoch 100  loss 0.050  訓練準確率 99.3%
✅ 全部通過
```

**`ndarray_strides.py`**

```
  ✅ permute (2, 0, 1)        shape=(4, 2, 3) strides=(1, 12, 4) offset=0
  ✅ broadcast_to (3,1)→(3,4) shape=(3, 4) strides=(1, 0) offset=0
  ✅ flip axis=2              shape=(2, 3, 4) strides=(12, 4, -1) offset=3
  ...
總結：18/18 項通過 ✅
```

**`conv_im2col.py`**

```
  ✅ naive / matmul / im2col 輸出形狀 (2, 6, 6, 4)，最大差異 5.33e-15
  im2col 檢視 shape=(2, 6, 6, 3, 3, 3)，strides（元素）=(192, 24, 3, 24, 3, 1)
  ...
  ✅ stride=2 padding=1：dZ 相對誤差 2.66e-10，dW 相對誤差 1.85e-10
總結：10/10 項通過 ✅
```

**`gan_toy.py`**（約 10 秒）

```
真實分佈：平均 [2. 1.] 共變異數 AᵀA = [[1.04 1.9 ] [1.9  4.25]]
  step 2000  loss_D = 1.3858  loss_G = 0.7266     ← 接近理論均衡值 2·log2 ≈ 1.386、log2 ≈ 0.693
[explicit] 生成分佈平均 = [1.861 0.901]（目標 [2. 1.]）
結果： 通過 ✅（生成分佈接近真實分佈）
```

（實際數字依 NumPy 版本與平台可能略有不同；GAN 會在均衡點附近震盪，不會精確收斂。）

## 建議的使用方式

1. **讀程式前**先讀對應章節，試著自己寫出關鍵函式（例如 `compute_gradient_of_variables`、`compact`、`im2col_view`）
2. 把你的版本與這裡的版本對照，找出差異
3. **改動實驗**：
   - `mini_needle.py`：新增一個 op（例如 `Tanh`、`Sigmoid`），寫出 `gradient` 並加入梯度檢查
   - `ndarray_strides.py`：實作 `pad`，或支援負 step 的切片
   - `conv_im2col.py`：用 `as_strided` 實作 dilation（擴張卷積），或實作分組卷積（groups）
   - `gan_toy.py`：把生成器換成 MLP、目標換成兩個高斯的混合，觀察模式崩塌
