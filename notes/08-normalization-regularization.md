# 08 正規化（Normalization）、Dropout 與正則化（Regularization）

> 對應講次：Lecture 8「Normalization, Dropout, + Implementation」
> 對應作業：HW2（`LayerNorm1d`、`BatchNorm1d`、`Dropout`、`Residual`、MLPResNet）

> 📌 用詞說明：**Normalization（正規化）** 指調整激活值的尺度（LayerNorm、BatchNorm）；**Regularization（正則化）** 指限制模型複雜度以避免過擬合（L2、Dropout）。中文常混用，本章刻意區分。

## 學習目標

- 理解為何「初始化正確」還不夠，需要在訓練中持續調整激活尺度
- 掌握 LayerNorm 與 BatchNorm 的公式、差異，以及 BatchNorm 在訓練/測試時的不同行為
- 理解 L2 正則化與 weight decay 的等價關係
- 掌握 Dropout 的公式與直覺
- 體會最佳化、初始化、正規化、正則化之間的交互作用

---

## 1. 動機：初始化的效果在訓練中會消失

第 06 章：Kaiming 初始化讓各層激活的尺度一致。但**訓練開始後**權重改變，激活值的尺度可能再次漂移——尤其是深層網路。

**想法**：既然激活尺度這麼重要，為什麼不在網路中**直接正規化**每一層的激活？

---

## 2. Layer Normalization

對**每個樣本**的隱藏向量做正規化（沿特徵維度）：

$$
\hat{z}_{i+1} = \sigma_i(W_i^\top z_i + b_i), \qquad
z_{i+1} = \frac{\hat{z}_{i+1} - \mathbb{E}[\hat{z}_{i+1}]}{\sqrt{\text{Var}[\hat{z}_{i+1}] + \epsilon}}
$$

其中平均與變異數是對**同一個樣本的所有特徵**計算：

$$
\mathbb{E}[\hat{z}] = \frac{1}{n}\sum_{j=1}^{n}\hat{z}_j, \qquad \text{Var}[\hat{z}] = \frac{1}{n}\sum_{j=1}^{n}(\hat{z}_j - \mathbb{E}[\hat{z}])^2
$$

通常再加上可學習的逐特徵縮放 $w$ 與偏移 $b$：

$$
y = w\circ\frac{z - \mathbb{E}[z]}{\sqrt{\text{Var}[z] + \epsilon}} + b
$$

**特性**：
- 每一層的激活**永遠**保持平均 0、變異數 1 → 訓練中不會漂移
- 與 batch 無關，訓練與測試行為相同
- **Transformer 的標準配置**（第 17 章）

**缺點（在 MLP 上）**：Kolter 在課堂上展示，LayerNorm 用在全連接網路上有時**更難訓練到低損失**——因為不同樣本的激活範數本身可能就是有用的區分資訊，LayerNorm 把它抹掉了。

---

## 3. Batch Normalization

### 3.1 想法

把 batch 的激活矩陣 $Z\in\mathbb{R}^{m\times n}$ 看成一個整體：
- LayerNorm：沿**列**（每個樣本）正規化
- BatchNorm：沿**行**（每個特徵）正規化——對每個特徵，在 batch 中的所有樣本上計算平均與變異數

```
           特徵 →
         ┌─────────────┐
樣本  ↓   │ LayerNorm → │   每一列正規化
         │             │
         └─────────────┘
           ↑ BatchNorm：每一行正規化
```

$$
(z_{i+1})_j = \frac{(\hat{z}_{i+1})_j - (\hat{\mu}_{i+1})_j}{\sqrt{(\hat{\sigma}^2_{i+1})_j + \epsilon}}
$$

$\hat{\mu}$、 $\hat{\sigma}^2$ 是**當前 mini-batch** 中該特徵的平均與變異數。同樣有可學習的 $w$、 $b$。

### 3.2 奇怪之處：樣本間的相依性

BatchNorm 讓**一個樣本的輸出取決於同一個 batch 中的其他樣本**！
- 測試時通常一次只預測一個樣本，怎麼辦？
- Batch size 很小時，統計量很不穩定

### 3.3 測試時：使用 running average

訓練時維護各特徵平均與變異數的**指數移動平均**：

$$
\hat{\mu}_{\text{running}} \leftarrow (1-\beta)\thinspace\hat{\mu}_{\text{running}} + \beta\thinspace\hat{\mu}_{\text{batch}}
$$

$$
\hat{\sigma}^2_{\text{running}} \leftarrow (1-\beta)\thinspace\hat{\sigma}^2_{\text{running}} + \beta\thinspace\hat{\sigma}^2_{\text{batch}}
$$

（ $\beta$ 稱為 momentum，常用 0.1。）**測試時用 running 統計量**正規化，不再依賴 batch。

```python
# 概念示意
if self.training:
    mean = x.mean(axis=0); var = x.var(axis=0)
    self.running_mean = (1 - m) * self.running_mean + m * mean   # 用 .data 更新！
    self.running_var  = (1 - m) * self.running_var  + m * var
else:
    mean, var = self.running_mean, self.running_var
y = w * (x - mean) / sqrt(var + eps) + b
```

> ⚠️ 作業細節：running_var 用有偏（除以 $m$）還是無偏（除以 $m-1$）變異數、momentum 的定義方向，各框架不同（PyTorch 用無偏），**以作業規格為準**。Running 統計量**不是參數**，不應被優化器更新，也不應建立計算圖。

### 3.4 BatchNorm 為什麼有效？

- 原論文（Ioffe & Szegedy 2015）：減少「**內部共變量偏移（internal covariate shift）**」——後續研究對此有質疑
- Santurkar et al. (2018)：BatchNorm 讓**損失地形更平滑**，梯度更可預測，允許更大的學習率
- 有輕微的**正則化效果**（batch 統計量帶來雜訊）
- 一個意外發現：在 BatchNorm 網路中，**只調整測試時的 running 統計量**就能改善在分布偏移資料上的表現（測試時適應）

### 3.5 LayerNorm vs BatchNorm vs 其他

| | BatchNorm | LayerNorm | GroupNorm | RMSNorm |
|---|---|---|---|---|
| 正規化範圍 | 每個特徵，跨 batch | 每個樣本，跨特徵 | 每個樣本，跨一組通道 | 同 LayerNorm 但不減平均 |
| 依賴 batch | ✅ | ❌ | ❌ | ❌ |
| 訓練/測試行為 | 不同 | 相同 | 相同 | 相同 |
| 常用於 | CNN（影像） | Transformer、RNN | 小 batch 的 CNN（偵測、分割） | LLM（LLaMA 等） |

---

## 4. 正則化（Regularization）

### 4.1 深度網路是過參數化的

現代網路的參數數量常**遠多於**訓練樣本數，理論上可以完美記住訓練集（Zhang et al. 2017：甚至能擬合隨機標籤）。但實務上仍泛化得不錯——深度學習泛化的原因至今仍是研究主題。即便如此，正則化在很多情況下仍然有用。

正則化分兩類：
- **隱式（implicit）**：演算法或架構本身帶來的（SGD 的雜訊、初始化、提前停止、架構的歸納偏差）
- **顯式（explicit）**：刻意加入的（L2、Dropout、資料增強）

### 4.2 L2 正則化 = Weight Decay

假設權重越小 → 函數越平滑 → 泛化越好：

$$
\min_{W_{1:L}}\frac{1}{m}\sum_{i=1}^{m}\ell(h_W(x^{(i)}), y^{(i)}) + \frac{\lambda}{2}\sum_{i=1}^{L}\Vert W_i\Vert_F^2
$$

梯度下降更新：

$$
W_i \leftarrow W_i - \alpha\nabla_{W_i}\ell - \alpha\lambda W_i = \underbrace{(1 - \alpha\lambda)}_{\text{衰減}}W_i - \alpha\nabla_{W_i}\ell
$$

**每一步都把權重縮小一點**，所以叫 weight decay。

> ⚠️ 但這個「小權重 = 簡單函數」的直覺在深度網路中**不一定成立**：例如 BatchNorm/LayerNorm 之後，權重整體縮放不改變輸出（尺度不變性），此時 weight decay 的作用變成**改變有效學習率**而非限制複雜度。

### 4.3 Dropout

訓練時隨機把激活值設為 0：

$$
\hat{z}_{i+1} = \sigma_i(W_i^\top z_i + b_i), \qquad
(z_{i+1})_j = \begin{cases}(\hat{z}_{i+1})_j/(1-p) & \text{以機率 } 1-p \cr 0 & \text{以機率 } p\end{cases}
$$

- 除以 $1-p$ 讓期望值不變： $\mathbb{E}[(z_{i+1})_ j] = (\hat{z}_ {i+1})_ j$
- **測試時不做 dropout**（恆等函數）
- 常用 $p = 0.1 \sim 0.5$

**直覺 1：防止共同適應**——每個神經元不能依賴特定其他神經元的存在。

**直覺 2（Kolter 的觀點）：Dropout 是一種隨機近似**。就像 SGD 用 mini-batch 隨機近似完整的梯度，dropout 用隨機的子網路近似完整網路的激活。這種「**在網路中加入雜訊**」的作法讓模型對擾動更強健。

---

## 5. 交互作用：沒有單一正確答案

最佳化、初始化、正規化、正則化**彼此交互**：
- BatchNorm 讓網路對初始化不那麼敏感
- BatchNorm 的尺度不變性改變了 weight decay 的意義
- Dropout 與 BatchNorm 一起使用可能產生「變異數偏移（variance shift）」問題
- 學習率、batch size、正則化強度互相耦合

Kolter 的總結：**我們對這些交互作用的理論理解仍然很有限**。很多「最佳實務」來自經驗。這也是為什麼深度學習既是科學也是工藝。

---

## 6. 實作要點（HW2）

| 模組 | 要點 |
|---|---|
| `LayerNorm1d(dim, eps)` | 沿最後一維計算 mean/var（用 `summation` + `reshape` + `broadcast_to`，Needle 沒有自動廣播）；有可學習的 `weight`（初始 1）、`bias`（初始 0） |
| `BatchNorm1d(dim, eps, momentum)` | 訓練時用 batch 統計量並更新 running 統計量（`.data`）；`eval` 時用 running 統計量 |
| `Dropout(p)` | 只在 `self.training` 時套用；用 `init.randb` 產生 Bernoulli 遮罩；除以 `1-p` |
| `Residual(fn)` | `fn(x) + x` |
| `Flatten` | `(B, d1, d2, …) → (B, d1·d2·…)` |

**MLPResNet**（HW2 的總結）：

```
ResidualBlock(dim, hidden_dim):
    Residual( Linear(dim→hidden) → Norm → ReLU → Dropout → Linear(hidden→dim) → Norm )
    → ReLU

MLPResNet:
    Linear(784→hidden) → ReLU → [ResidualBlock × num_blocks] → Linear(hidden→10)
```

在 MNIST 上訓練，測試錯誤率約 2% 左右。

---

## 重點整理

- 正規化：讓激活在訓練中維持良好尺度；正則化：限制複雜度、改善泛化
- **LayerNorm**：每個樣本跨特徵正規化，與 batch 無關；Transformer 標配
- **BatchNorm**：每個特徵跨 batch 正規化；測試時用 running average；樣本間相依
- **L2 正則化 = weight decay**： $(1-\alpha\lambda)W - \alpha\nabla\ell$
- **Dropout**：訓練時以機率 $p$ 歸零並除以 $1-p$；測試時不做；可視為隨機近似
- 各技巧間交互作用複雜，理論理解仍有限

## 自我檢測

1. LayerNorm 與 BatchNorm 對一個 $m\times n$ 的激活矩陣分別沿哪個軸正規化？
2. 為什麼 BatchNorm 在測試時要用 running average？
3. 推導 L2 正則化下的梯度下降更新式，並解釋 "weight decay" 名稱的由來。
4. Dropout 為什麼要除以 $1-p$？若不除，測試時要怎麼補償？
5. 在有 BatchNorm 的層之前，權重乘以 10 會改變輸出嗎？這對 weight decay 有什麼啟示？

<details>
<summary>參考答案</summary>

1. LayerNorm：對每一列（樣本）沿特徵軸（axis=1）；BatchNorm：對每一行（特徵）沿 batch 軸（axis=0）。
2. 測試時可能只有一個樣本或 batch 分布與訓練不同；用訓練期間累積的整體統計量，讓預測只依賴該樣本本身、結果確定。
3. $\nabla(\ell + \frac{\lambda}{2}\Vert W\Vert^2) = \nabla\ell + \lambda W$； $W \leftarrow W - \alpha(\nabla\ell + \lambda W) = (1-\alpha\lambda)W - \alpha\nabla\ell$，每步權重都乘上小於 1 的係數而「衰減」。
4. 讓訓練時激活的期望值等於測試時的值。若不除，測試時要把激活乘以 $1-p$（原始 dropout 論文的作法）。
5. 不會（BatchNorm 把尺度正規化掉了）。此時 weight decay 無法真正限制函數複雜度，而是讓權重範數變小、使相同梯度造成更大的相對變化——等效於提高學習率。

</details>

## 延伸閱讀

- Ioffe & Szegedy (2015). *Batch Normalization*
- Ba, Kiros & Hinton (2016). *Layer Normalization*
- Santurkar et al. (2018). *How Does Batch Normalization Help Optimization?*
- Srivastava et al. (2014). *Dropout*
- Zhang et al. (2017). *Understanding Deep Learning Requires Rethinking Generalization*
