# 22 客製化預訓練模型：微調、PEFT 與量化

> 對應講次：近年版本的「Customize Pretrained Models」相關講次（Tianqi Chen）
> 對應作業：無（期末專題常見主題）

## 學習目標

- 理解「預訓練 → 適配」範式，以及從系統角度看不同適配方法的成本
- 比較全參數微調、線性探測、Adapter、Prompt/Prefix tuning、**LoRA**
- **推導 LoRA 的參數量與記憶體節省**，理解權重合併
- 掌握量化的基本原理（對稱/非對稱、per-tensor/per-channel/group-wise）
- 了解 QLoRA 與知識蒸餾

---

## 1. 預訓練 → 適配範式

```
大量無標註資料 ──預訓練──▶ 基礎模型（foundation model）
                                │
             ┌──────────────────┼──────────────────┐
             ▼                  ▼                  ▼
        任務 A 的少量資料   任務 B 的少量資料   部署到手機（壓縮）
          微調 / PEFT        微調 / PEFT         量化 / 蒸餾
```

預訓練成本極高（數千 GPU × 數月），但只需做一次；適配成本低，可以做很多次。

**系統角度的問題**：
- 微調 70 億參數模型需要多少記憶體？（第 19 章：全參數 + Adam 約 16 bytes/參數 → 112 GB+）
- 要服務 100 個客製化任務，要存 100 份完整模型嗎？
- 怎麼讓大模型在小裝置上跑？

---

## 2. 適配方法總覽

| 方法 | 訓練的參數 | 可訓練參數比例 | 每個任務要存 | 推論額外成本 |
|---|---|---|---|---|
| 全參數微調 | 全部 | 100% | 完整模型 | 無 |
| 線性探測（linear probing） | 只有最後的分類頭 | 極少 | 分類頭 | 無 |
| Adapter | 插入的小模組 | ~1–5% | Adapter 權重 | 有（多幾層） |
| Prompt / Prefix tuning | 輸入端的虛擬 token / 每層的前綴 KV | <1% | 前綴向量 | 序列變長 |
| **LoRA** | 低秩增量矩陣 | ~0.1–1% | $A, B$ 矩陣 | **合併後無** |

---

## 3. 全參數微調的記憶體

以 Adam、混合精度為例，每個參數：

| 項目 | bytes |
|---|---|
| 權重（fp16/bf16） | 2 |
| 梯度 | 2 |
| fp32 主權重 + $m$ + $v$ | 12 |
| **合計** | **16** |

加上激活值。所以全參數微調大模型需要多卡（ZeRO/FSDP，第 19 章）。

**關鍵觀察**：被**凍結**的參數不需要梯度、不需要優化器狀態——只要 2 bytes（甚至量化後更少）。這是 PEFT 節省記憶體的根源。

> 但注意：凍結的參數**仍然需要反向傳播「穿過」它們**（為了計算更前面可訓練參數的梯度），所以激活值記憶體不會因凍結而減少（除非可訓練參數都在最後面）。

---

## 4. Adapter 與 Prompt Tuning

### 4.1 Adapter（Houlsby et al. 2019）

在每個 Transformer 子層後插入瓶頸 MLP：

$$
h \leftarrow h + W_{up}\thinspace\sigma(W_{down}\thinspace h), \quad W_{down}\in\mathbb{R}^{r\times d},\  W_{up}\in\mathbb{R}^{d\times r},\  r\ll d
$$

缺點：推論時多了串聯的層 → 延遲增加（特別是 batch size 小時）。

### 4.2 Prompt Tuning / Prefix Tuning

- **Prompt tuning**：在輸入前面加上 $m$ 個**可學習的嵌入向量**（soft prompt），模型本身完全凍結
- **Prefix tuning**：在**每一層**的注意力 K、V 前面加上可學習的前綴

缺點：佔用上下文長度；小模型上效果較差。

---

## 5. LoRA（Low-Rank Adaptation）⭐

### 5.1 想法

假設微調造成的權重變化 $\Delta W$ 是**低秩**的：

$$
W' = W_0 + \Delta W = W_0 + \frac{\alpha}{r}BA, \qquad B\in\mathbb{R}^{d_{out}\times r},\  A\in\mathbb{R}^{r\times d_{in}},\  r\ll\min(d_{in}, d_{out})
$$

- $W_0$ **凍結**
- 只訓練 $A$、 $B$
- 初始化： $A$ 隨機（高斯/Kaiming）， $B = 0$ → 訓練開始時 $\Delta W = 0$，模型等於原模型
- $\alpha/r$ 是縮放係數，讓改變 $r$ 時不必重調學習率

### 5.2 前向傳播

$$
h = W_0x + \frac{\alpha}{r}B(Ax)
$$

先算 $Ax$（ $r$ 維），再乘 $B$——**不需要**實體化 $d_{out}\times d_{in}$ 的 $BA$。

```python
class LoRALinear(Module):
    def __init__(self, base: Linear, r, alpha):
        self.base = base                       # 凍結（requires_grad=False）
        self.A = Parameter(randn(r, d_in) * 0.01)
        self.B = Parameter(zeros(d_out, r))
        self.scale = alpha / r
    def forward(self, x):                      # x: (N, d_in)
        return self.base(x) + (x @ self.A.T @ self.B.T) * self.scale
```

### 5.3 參數量

一個 $d\times d$ 的矩陣：
- 全參數： $d^2$
- LoRA： $2rd$

$d = 4096$、 $r = 8$： $d^2\approx1678$ 萬 vs $2rd = 65536$，**約 0.39%**。

### 5.4 權重合併（推論零額外成本）

訓練完成後：

$$
W_{merged} = W_0 + \frac{\alpha}{r}BA
$$

合併後就是一個普通的線性層，推論**完全沒有額外延遲**。也可以不合併，在同一個基礎模型上**動態切換**多個 LoRA（多租戶服務：S-LoRA、Punica 等系統用批次化的 kernel 同時服務數百個 LoRA）。

### 5.5 為什麼低秩就夠？

- 實驗觀察：大模型的**內在維度**（intrinsic dimension）很低——在一個很小的隨機子空間內優化就能達到接近全參數微調的效果
- 預訓練模型已經學到通用表示，任務適配只需要「小幅調整」

---

## 6. 量化（Quantization）⭐

### 6.1 基本形式

把浮點數 $x$ 映射到 $b$ 位元整數：

**對稱量化（absmax）**：

$$
s = \frac{\max\lvert x\rvert}{2^{b-1} - 1}, \qquad q = \text{round}(x / s), \qquad \hat x = s\cdot q
$$

**非對稱量化（zero point）**：

$$
s = \frac{x_{max} - x_{min}}{2^b - 1}, \qquad z = \text{round}(-x_{min}/s), \qquad q = \text{round}(x/s) + z, \qquad \hat x = s(q - z)
$$

非對稱量化對「不以 0 為中心」的資料（例如 ReLU 之後的激活值）更有效率。

### 6.2 量化粒度

| 粒度 | 一個 scale 管多少元素 | 精度 | 額外儲存 |
|---|---|---|---|
| per-tensor | 整個張量 | 最差（一個離群值就毀掉全部） | 最少 |
| per-channel | 每個輸出通道 | 好 | 少 |
| **group-wise** | 每 $g$ 個元素（例如 64、128） | 最好 | 每組一個 scale |

**離群值（outliers）問題**：LLM 的激活值中有少數維度數值特別大（可達其他維度的 100 倍），用 absmax 量化時其他值全被擠到 0 附近。解法：LLM.int8()（離群維度用 fp16 另外算）、SmoothQuant（把激活值的難度「轉移」到權重上）。

### 6.3 什麼要量化？

| 方案 | 說明 | 用途 |
|---|---|---|
| 只量化權重（W4A16、W8A16） | 權重存成 int4/int8，計算前解量化成 fp16 | LLM 推論：**生成階段受記憶體頻寬限制**，權重變小 = 變快 |
| 權重 + 激活（W8A8） | 用整數矩陣乘法 | 計算受限的場景（大批次） |
| 量化感知訓練（QAT） | 訓練時模擬量化（直通估計器 STE） | 低位元時保持精度 |
| 訓練後量化（PTQ） | 用少量校準資料決定 scale | 最常見；GPTQ、AWQ |

**為什麼 LLM 生成受記憶體頻寬限制？** batch size 為 1 時，每生成一個 token 要讀取全部權重一次，但每個權重只做 2 次 FLOPs（一乘一加）——算術強度極低（第 12 章 roofline）。權重從 16 位元變成 4 位元，讀取量變為 1/4，速度接近提升 4 倍。

---

## 7. QLoRA

結合量化與 LoRA，讓單張 48GB GPU 能微調 650 億參數的模型：

1. 基礎模型權重量化成 **4-bit NF4**（NormalFloat：分位點依常態分佈設計，適合近似常態的權重）
2. **雙重量化**：量化常數（scale）本身也量化
3. 前向時把需要的權重即時解量化成 bf16 做計算
4. 只訓練 bf16 的 LoRA 參數，梯度穿過（凍結的）量化權重
5. **分頁優化器**：優化器狀態在 GPU 記憶體不足時移到 CPU

記憶體： $\Psi$ 個參數 × 約 0.5 byte（4-bit）+ LoRA 參數與其優化器狀態（很小）+ 激活值。

---

## 8. 知識蒸餾（Knowledge Distillation）

用大模型（teacher）的輸出訓練小模型（student）：

$$
\mathcal{L} = (1-\lambda)\thinspace\text{CE}(y, p_s) + \lambda\thinspace T^2\thinspace\text{KL}\big(p_t^{(T)}\thinspace\Vert\thinspace p_s^{(T)}\big)
$$

- $p^{(T)} = \text{softmax}(z/T)$：溫度 $T \gt  1$ 讓分佈更平滑，暴露「暗知識」（哪些錯誤答案比較接近）
- $T^2$ 補償溫度造成的梯度縮放
- LLM 時代的變體：用 teacher 產生的資料做 SFT（序列級蒸餾）

---

## 重點整理

- 凍結的參數不需要梯度與優化器狀態——PEFT 節省記憶體的根源；但激活值仍需保留
- LoRA： $W = W_0 + \frac{\alpha}{r}BA$， $B$ 初始為 0；參數量 $2rd$ vs $d^2$；訓練後可合併，推論零成本
- 量化： $q = \text{round}(x/s)$（+ zero point）；group-wise 精度最佳；離群值是 LLM 量化的難點
- LLM 生成受記憶體頻寬限制，權重量化直接帶來加速
- QLoRA：4-bit NF4 基礎模型 + bf16 LoRA；蒸餾：用 teacher 的軟標籤訓練 student

## 自我檢測

1. 為什麼凍結大部分參數不能減少激活值記憶體？
2. LoRA 中為什麼把 $B$ 初始化為 0 而不是 $A$？兩個都初始化為 0 可以嗎？
3. $d_{in} = d_{out} = 4096$、 $r = 16$，LoRA 的參數量是全參數的幾 %？
4. 對 `[-0.5, 0.1, 0.2, 2.0]` 做 int8 對稱量化（absmax），scale 是多少？量化後再解量化， $0.1$ 變成多少？
5. 為什麼 batch size 1 的 LLM 生成適合只量化權重（W4A16），而不一定需要量化激活值？

<details>
<summary>參考答案</summary>

1. 反向傳播要計算前面（較淺）層的梯度時，梯度必須穿過後面凍結的層，這需要那些層的激活值（例如矩陣乘法的輸入、非線性的遮罩）。只有當所有可訓練參數都在網路最後端時，前面的激活值才可以丟。
2. $B = 0$ 讓 $\Delta W = BA = 0$，訓練開始時模型與原模型相同。令 $g = \partial\ell/\partial h$（ $h$ 為 LoRA 分支輸出），則 $\partial\ell/\partial A = B^\top g\thinspace x^\top$、 $\partial\ell/\partial B = g\thinspace(Ax)^\top$。若 $A, B$ 都是 0，兩者都是 0——梯度永遠為 0，學不動。只要其中一個非零即可。
3. $2rd/d^2 = 2\cdot16/4096 = 0.78$%。
4. $s = 2.0/127\approx0.015748$； $0.1/s\approx6.35\to6$；解量化 $6s\approx0.0945$。
5. batch 1 時矩陣乘法退化成矩陣-向量乘法，瓶頸是**讀取權重**的記憶體頻寬；激活值只是一個向量，讀取量相對很小。量化權重就能大幅減少記憶體流量，而保持激活值為 fp16 可以避免激活值離群值造成的精度損失。

</details>

## 延伸閱讀

- Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*（2021）
- Dettmers et al., *QLoRA*（2023）；*LLM.int8()*（2022）
- Frantar et al., *GPTQ*（2022）；Lin et al., *AWQ*（2023）；Xiao et al., *SmoothQuant*（2022）
- Houlsby et al., *Parameter-Efficient Transfer Learning for NLP*（Adapter，2019）
- Li & Liang, *Prefix-Tuning*（2021）；Lester et al., *The Power of Scale for Parameter-Efficient Prompt Tuning*（2021）
- Hinton, Vinyals & Dean, *Distilling the Knowledge in a Neural Network*（2015）
- Aghajanyan et al., *Intrinsic Dimensionality Explains the Effectiveness of Language Model Fine-Tuning*（2020）
