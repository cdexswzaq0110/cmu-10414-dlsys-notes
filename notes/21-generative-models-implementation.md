# 21 生成模型實作：用 Needle 訓練 GAN

> 對應講次：Lecture 21「Generative Adversarial Networks Implementation」（notebook：GAN implementation）
> 對應作業：無（可作為期末專題的起點）

## 學習目標

- 在自己的框架（Needle / mini_needle）上實作一個完整的 GAN
- **正確處理兩組參數、兩個優化器、detach 的時機**
- 把判別器封裝成「可學習的損失函數」模組，理解模組化設計
- 知道如何診斷 GAN 是否在學習
- 了解擴展到影像（DCGAN）時框架需要哪些額外的運算子

---

## 1. 玩具問題：學一個二維高斯分佈

課堂 notebook 用一個可以完全看懂的問題示範：

$$
x = \epsilon A + \mu, \quad \epsilon\sim\mathcal{N}(0, I_2), \quad
A = \begin{bmatrix}1 & 2\cr -0.2 & 0.5\end{bmatrix}, \quad \mu = \begin{bmatrix}2 & 1\end{bmatrix}
$$

真實分佈是 $\mathcal{N}(\mu, A^\top A)$。

- **生成器**：一個線性層 $G(z) = zW + b$。 $G(z)$ 的分佈是 $\mathcal{N}(b, W^\top W)$——**有能力完全表示目標分佈**（只要 $W^\top W = A^\top A$、 $b = \mu$；注意 $W$ 不必等於 $A$，任何差一個正交旋轉的 $W$ 都可以）
- **判別器**：小型 MLP，輸出兩類 logits（假 = 0、真 = 1），用 softmax 交叉熵

這個設定的好處：**可以直接比較生成分佈的平均與共變異數**，客觀評估 GAN 有沒有學對。

---

## 2. 訓練迴圈 ⭐

```python
G = Linear(2, 2)
D = Sequential(Linear(2, 20), ReLU(), Linear(20, 10), ReLU(), Linear(10, 2))
opt_g = Adam(G.parameters(), lr=0.01)
opt_d = Adam(D.parameters(), lr=0.01)
loss_fn = SoftmaxLoss()

for step in range(steps):
    # (1) 更新生成器
    z = randn(batch, 2)
    fake = G(z)
    opt_g.reset_grad()
    loss_g = loss_fn(D(fake), ones)      # 希望 D 判為「真」
    loss_g.backward()                    # 梯度穿過 D → G
    opt_g.step()                         # 只更新 G

    # (2) 更新判別器
    real = sample_real(batch)
    opt_d.reset_grad()
    loss_d = loss_fn(D(real), ones) + loss_fn(D(fake.detach()), zeros)
    loss_d.backward()
    opt_d.step()                         # 只更新 D
```

### 2.1 逐行檢查的重點

| 位置 | 重點 | 若做錯 |
|---|---|---|
| `loss_fn(D(fake), ones)` | 非飽和損失：讓假樣本被判為真 | 用 `zeros` 並取負號（飽和版）會讓初期梯度很小 |
| `loss_g.backward()` | D 的參數也會得到梯度 | 無害，只要**不呼叫 `opt_d.step()`**，且下次更新 D 前有 `reset_grad` |
| `opt_g.step()` | 只動 G | 若用一個優化器管理全部參數，G 的更新會同時把 D 往「被騙」的方向推 |
| `fake.detach()` | D 的損失不需要 G 的梯度 | 不 detach：多一次反向傳播穿過 G（浪費），且在 G 的參數上留下錯誤方向的梯度 |
| 兩次 `reset_grad` | 各自清空 | Needle 的 `backward` 是覆寫 `.grad`；PyTorch 是**累加**，忘記清空會出錯 |

### 2.2 怎麼看 GAN 有沒有在學？

- **損失本身意義有限**：理想均衡時 $D$ 對真假都輸出 0.5，此時
  - $\text{loss}_D = 2\log2\approx1.386$（真、假兩項各 $\log 2$）
  - $\text{loss}_G = \log 2\approx0.693$
- 若 $\text{loss}_D\to0$：判別器完勝，生成器拿不到有用的梯度
- 若 $\text{loss}_G$ 持續下降而 $\text{loss}_D$ 上升：生成器在騙過判別器（可能是好事，也可能是震盪的一個階段）
- 最可靠的方法是**直接看樣本**（或有參考答案時比較統計量；影像用 FID）

[`code/gan_toy.py`](../code/gan_toy.py) 的實際輸出（3000 步）：

```
step    0  loss_D = 1.9607  loss_G = 0.5475
step 1000  loss_D = 1.4148  loss_G = 0.6571
step 2000  loss_D = 1.3858  loss_G = 0.7266     ← 接近均衡值 1.386 / 0.693
[explicit] 生成分佈平均 = [1.861 0.901]（目標 [2. 1.]）
```

生成分佈的平均與共變異數都會接近目標，但**不會精確收斂**——GAN 的兩個玩家會在均衡點附近震盪。這是 GAN 的本質（交替的梯度下降不保證收斂到鞍點）。

---

## 3. 模組化：判別器 = 可學習的損失函數

課堂的第二部分把 GAN 重新包裝：對**生成器**而言，判別器只是一個「損失函數」，只不過這個損失函數會自己學習。

```python
class GANLoss:
    def __init__(self, D, opt_d):
        self.D, self.opt_d = D, opt_d
        self.loss_fn = SoftmaxLoss()

    def _update_discriminator(self, real, fake):
        self.opt_d.reset_grad()
        loss = self.loss_fn(self.D(real), ones) + self.loss_fn(self.D(fake.detach()), zeros)
        loss.backward()
        self.opt_d.step()

    def __call__(self, real, fake):
        self._update_discriminator(real, fake)          # 副作用：損失函數自己學習一步
        return self.loss_fn(self.D(fake), ones)         # 回傳給生成器的損失
```

訓練生成器的程式就和普通的監督式學習**長得一樣**：

```python
for step in range(steps):
    fake = G(z)
    opt_g.reset_grad()
    loss = gan_loss(real, fake)
    loss.backward()
    opt_g.step()
```

**意義**：
- 任何「輸出應該像真實資料」的模型（超解析度、影像轉換、語音合成），都可以把 `GANLoss` 當成一個額外的損失項，與 L1/L2 損失相加
- pix2pix： $\mathcal{L} = \mathcal{L}_{GAN} + \lambda\thinspace\lVert y - G(x)\rVert_1$
- 這種設計讓 GAN 的複雜性被封裝在一個模組裡——**框架的模組化抽象**（第 7 章）在這裡發揮作用

---

## 4. 擴展到影像：DCGAN 需要什麼？

在 Needle 上把玩具 GAN 擴展成影像 GAN，框架需要：

| 需求 | 對應的實作 |
|---|---|
| 卷積判別器 | HW4 的 `Conv`、BatchNorm2d |
| **轉置卷積**（生成器上取樣） | 用 HW4 的 `dilate` + `conv` 組合，或實作專門的 `ConvTranspose` op |
| LeakyReLU、tanh | 新增逐元素 op 與其梯度 |
| 二元交叉熵（sigmoid 輸出） | 用 2 類 softmax 或實作數值穩定的 `BCEWithLogits`： $\max(x, 0) - xy + \log(1 + e^{-\lvert x\rvert})$ |
| GPU 加速 | HW3 的 CUDA 後端 |

**轉置卷積的實作思路**（與第 14 章的反向傳播共用程式）：
stride $s$、kernel $K$、padding $P$ 的轉置卷積 ≈
1. 對輸入 `dilate`（相鄰元素之間插入 $s-1$ 個 0）
2. 四周補 $K - 1 - P$ 個 0
3. 與**翻轉**的 kernel 做 stride 1 的一般卷積（並交換輸入/輸出通道）

---

## 5. GAN 訓練實務技巧

| 技巧 | 說明 |
|---|---|
| Adam， $\beta_1 = 0.5$ | DCGAN 的建議；較小的動量減少震盪 |
| TTUR | 判別器學習率較大（例如 4e-4 vs 1e-4） |
| 標籤平滑 | 真樣本標籤用 0.9 而非 1，避免 D 過度自信 |
| 譜正規化（spectral norm） | 限制 D 每層的 Lipschitz 常數，穩定訓練 |
| 指數移動平均（EMA）的 G 權重 | 評估時用 G 權重的 EMA，緩解震盪（StyleGAN 等常用） |
| 不要在 D 中混合真假樣本的 BatchNorm 批次 | 或分開處理，避免 D 透過批次統計量「作弊」 |

---

## 重點整理

- 玩具 GAN：線性生成器學二維高斯，可直接比較平均與共變異數
- 訓練迴圈：先 G 後 D（或相反），**兩個優化器各管各的參數**
- G 的損失用非飽和形式（標籤 1）；D 的損失中假樣本要 **detach**
- 均衡時 $\text{loss}_D\approx2\log2$、 $\text{loss}_G\approx\log2$；GAN 會在均衡附近震盪
- `GANLoss` 模組：判別器 = 會自己學習的損失函數，讓 GAN 可以像普通損失一樣組合使用
- 影像 GAN 需要卷積、轉置卷積（dilate + pad + flip kernel）等運算子

## 自我檢測

1. 線性生成器 $G(z) = zW + b$ 的輸出分佈是什麼？為什麼學到的 $W$ 不一定等於 $A$？
2. 若只用一個優化器同時管理 G 和 D 的參數，然後對 `loss_g` 做反向傳播再 step，會發生什麼？
3. 在 PyTorch 中，若更新 D 前忘記 `zero_grad()`，會發生什麼？（提示：生成器那一步也對 D 的參數產生了梯度）
4. 為什麼理想均衡時 $\text{loss}_D = 2\log 2$？
5. 用 `GANLoss` 模組時，每呼叫一次損失函數，判別器更新了幾次？這種「有副作用的損失函數」有什麼需要注意的地方？

<details>
<summary>參考答案</summary>

1. $z\sim\mathcal{N}(0, I)$， $zW + b\sim\mathcal{N}(b, W^\top W)$。只要 $W^\top W = A^\top A$ 分佈就相同；對任何正交矩陣 $Q$， $W = QA$ 都滿足 $(QA)^\top QA = A^\top A$，所以解不唯一。
2. D 的參數也會沿著 `loss_g` 的梯度更新——也就是往「更容易被騙」的方向走，抵消判別器的學習，GAN 會學壞。
3. PyTorch 的 `.grad` 是累加的。D 的梯度會包含生成器那一步留下的「讓 D 被騙」方向的梯度，與 D 自己的損失梯度相加，讓 D 的更新被污染。
4. 均衡時 $D(x) = 1/2$ 對所有輸入成立；真樣本的交叉熵 $-\log\frac12 = \log2$，假樣本也是 $\log2$，加總為 $2\log2\approx1.386$。
5. 一次。注意事項：評估模式（只想算損失、不想訓練）時要能關掉這個副作用；呼叫順序與次數會影響訓練動態（例如想讓 D 每步更新 $k$ 次就要調整）；可重現性與除錯也比純函數的損失更難。

</details>

## 延伸閱讀

- Goodfellow, *NIPS 2016 Tutorial: Generative Adversarial Networks*
- Isola et al., *Image-to-Image Translation with Conditional Adversarial Networks*（pix2pix，2017）
- Miyato et al., *Spectral Normalization for Generative Adversarial Networks*（2018）
- Mescheder et al., *Which Training Methods for GANs do actually Converge?*（2018）
