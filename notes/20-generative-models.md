# 20 生成模型：GAN、VAE 與擴散模型

> 對應講次：Lecture 20「Generative Adversarial Networks」（以及近年版本中的生成模型總覽）
> 對應作業：無（期末專題常見主題）

## 學習目標

- 理解判別式模型與生成式模型的差別，以及「如何評估生成分佈」的困難
- **掌握 GAN 的 min-max 目標、最佳判別器推導、非飽和損失**
- 理解 GAN 作為「深度學習模組」的設計：判別器就是一個可學習的損失函數
- 認識 DCGAN、轉置卷積、CycleGAN
- 掌握 VAE 的 ELBO 與重參數化技巧
- 理解擴散模型（DDPM）的前向加噪、雜訊預測目標與取樣

---

## 1. 從分類到生成

| | 判別式（discriminative） | 生成式（generative） |
|---|---|---|
| 學什麼 | $p(y\mid x)$ | $p(x)$ 或 $p(x\mid y)$ |
| 例子 | 分類器 | 產生影像、文字、語音 |
| 損失 | 交叉熵（每個樣本有標準答案） | **沒有「標準答案」**——要讓整個分佈像真實資料 |

生成模型的基本形式：從簡單分佈取樣雜訊 $z\sim\mathcal{N}(0, I)$，經過生成器 $G$ 得到樣本 $G(z)$，希望 $G(z)$ 的分佈 $\approx p_{data}$。

**核心困難**：如何衡量「生成分佈與真實分佈有多接近」並且能對 $G$ 的參數求梯度？三大路線給出不同答案：

| 方法 | 衡量方式 |
|---|---|
| GAN | 訓練一個判別器來「分辨真假」，把它的判斷當作損失 |
| VAE | 最大化對數似然的下界（ELBO） |
| 擴散模型 | 學習逐步去噪，最小化雜訊預測誤差（也對應一個 ELBO） |

---

## 2. GAN（生成對抗網路）⭐

### 2.1 兩個玩家

- **生成器** $G$：把雜訊 $z$ 變成假樣本 $G(z)$，目標是騙過判別器
- **判別器** $D$：輸入樣本 $x$，輸出 $D(x)\in(0,1)$ = 「是真實資料」的機率

### 2.2 目標函數

$$
\min_G\max_D\  V(D, G) = \mathbb{E}_{x\sim p_{data}}\big[\log D(x)\big] + \mathbb{E}_{z\sim p_z}\big[\log(1 - D(G(z)))\big]
$$

- $D$ 想最大化：真樣本判為真（ $D(x)\to1$）、假樣本判為假（ $D(G(z))\to0$）——這就是二元分類的（負）交叉熵
- $G$ 想最小化：讓 $D(G(z))\to1$

### 2.3 最佳判別器與 JS 散度

固定 $G$，令 $p_g$ 為 $G(z)$ 的分佈。對每個 $x$，最大化 $p_{data}(x)\log D + p_g(x)\log(1 - D)$，對 $D$ 微分令其為 0：

$$
D^\ast(x) = \frac{p_{data}(x)}{p_{data}(x) + p_g(x)}
$$

代回去：

$$
V(D^\ast, G) = -\log 4 + 2\cdot\text{JSD}(p_{data}\thinspace\Vert\thinspace p_g)
$$

所以在 $D$ 最佳時，訓練 $G$ 等於最小化 **Jensen–Shannon 散度**，全域最優解為 $p_g = p_{data}$（此時 $D^\ast = 1/2$）。

### 2.4 訓練演算法

```
for 每次迭代:
    # 1. 更新判別器（可做 k 步）
    取一批真實樣本 x，一批雜訊 z
    loss_D = BCE(D(x), 1) + BCE(D(G(z).detach()), 0)
    更新 D

    # 2. 更新生成器
    取一批雜訊 z
    loss_G = BCE(D(G(z)), 1)          # 非飽和版本（見下）
    更新 G（只更新 G 的參數）
```

**系統面的注意事項**：
- 更新 $D$ 時，對 $G(z)$ 做 **detach**（或不讓 $G$ 的優化器 step），避免梯度流進 $G$ 並浪費計算
- 更新 $G$ 時，梯度**要穿過** $D$ 回到 $G$，但只呼叫 $G$ 的優化器
- 兩個優化器、兩組參數，各自 `reset_grad`

### 2.5 非飽和損失（Non-saturating Loss）

原始目標中 $G$ 最小化 $\log(1 - D(G(z)))$。訓練初期 $G$ 很差， $D(G(z))\approx0$，此時

$$
\frac{\partial}{\partial D}\log(1 - D) = -\frac{1}{1 - D}\approx -1 \quad\text{（梯度很小、飽和）}
$$

改為**最大化** $\log D(G(z))$（等價於用標籤 1 的 BCE）： $\frac{\partial}{\partial D}\log D = \frac{1}{D}$，在 $D\approx0$ 時梯度很大。目標的不動點相同，但訓練初期梯度強得多。

### 2.6 GAN 作為「模組」

課堂強調的觀點：**判別器就是一個可學習的損失函數**。
- 傳統的生成任務（例如影像轉換）用 L2 損失，結果常常模糊（L2 最佳解是所有可能輸出的平均）
- 加上 GAN 損失：「讓輸出看起來像真的」——判別器學會懲罰不真實的細節
- 在深度學習框架中， $D$ 只是另一個 `Module`，GAN 損失 = $D$ 的輸出接 BCE

### 2.7 常見問題

| 問題 | 說明 | 對策 |
|---|---|---|
| 模式崩塌（mode collapse） | $G$ 只產生少數幾種樣本 | minibatch discrimination、WGAN、多樣性正則 |
| 訓練不穩定 | 兩者互相追逐、震盪 | 譜正規化（spectral norm）、梯度懲罰、TTUR（不同學習率） |
| $D$ 太強 | $G$ 的梯度消失 | 非飽和損失、限制 $D$ 的容量/步數 |
| 評估困難 | 沒有似然可算 | FID（Fréchet Inception Distance）、IS |

**WGAN**：改用 Wasserstein 距離，判別器（critic）輸出實數、需滿足 1-Lipschitz（權重裁剪或梯度懲罰），梯度在分佈不重疊時仍有意義。

---

## 3. GAN 的架構

### 3.1 DCGAN

- 生成器：從 $z$（例如 100 維）開始，經過一連串**轉置卷積**把空間解析度放大（4×4 → 8×8 → … → 64×64）
- 判別器：一般的 CNN（strided conv 下取樣），最後輸出一個機率
- 技巧：BatchNorm、生成器用 ReLU / 輸出層 tanh、判別器用 LeakyReLU、不用池化

### 3.2 轉置卷積（Transposed Convolution / "Deconvolution"）

一般卷積可以寫成矩陣乘法 $y = Cx$（ $C$ 是由 kernel 組成的稀疏矩陣）。**轉置卷積**就是乘上 $C^\top$：

$$
y = C^\top x
$$

- 把輸入「放大」：stride $s$ 的轉置卷積，輸出大約是輸入的 $s$ 倍
- **它正是卷積對輸入的梯度運算**（第 14 章）——所以實作上：dilate 輸入、補零、再做一般卷積
- 容易產生棋盤格偽影（checkerboard artifacts）；替代方案：先上取樣（nearest/bilinear）再做一般卷積

### 3.3 CycleGAN（無配對的影像轉換）

兩個生成器 $G: X\to Y$、 $F: Y\to X$，兩個判別器。除了 GAN 損失，加上**循環一致性損失**：

$$
\mathcal{L}_{cyc} = \mathbb{E}_x\lVert F(G(x)) - x\rVert_1 + \mathbb{E}_y\lVert G(F(y)) - y\rVert_1
$$

例如馬 ↔ 斑馬、照片 ↔ 莫內畫風，不需要成對的訓練資料。

---

## 4. 變分自編碼器（VAE）

### 4.1 模型

- **解碼器（生成器）** $p_\theta(x\mid z)$，先驗 $p(z) = \mathcal{N}(0, I)$
- **編碼器（推論網路）** $q_\phi(z\mid x) = \mathcal{N}\big(\mu_\phi(x), \text{diag}(\sigma_\phi^2(x))\big)$

### 4.2 ELBO

直接最大化 $\log p_\theta(x) = \log\int p_\theta(x\mid z)p(z)\thinspace dz$ 不可行（積分）。用 Jensen 不等式得到下界：

$$
\log p_\theta(x) \ge \underbrace{\mathbb{E}_{q_\phi(z|x)}\big[\log p_\theta(x\mid z)\big]}_{\text{重建項}} - \underbrace{\text{KL}\big(q_\phi(z\mid x)\thinspace\Vert\thinspace p(z)\big)}_{\text{正則項}} = \text{ELBO}
$$

- 重建項：從 $q$ 取樣 $z$，解碼後要像 $x$（高斯解碼器 → L2 重建損失）
- KL 項：兩個高斯之間有閉式解：

$$
\text{KL} = \frac12\sum_j\big(\mu_j^2 + \sigma_j^2 - \log\sigma_j^2 - 1\big)
$$

### 4.3 重參數化技巧（Reparameterization Trick）

$z\sim\mathcal{N}(\mu, \sigma^2)$ 的取樣無法對 $\mu, \sigma$ 求梯度。改寫為：

$$
z = \mu + \sigma\odot\epsilon, \qquad \epsilon\sim\mathcal{N}(0, I)
$$

隨機性被移到不依賴參數的 $\epsilon$， $z$ 對 $\mu, \sigma$ 是可微的確定性函數 → 自動微分可以直接處理。（實作上編碼器輸出 $\log\sigma^2$ 以保證正值與數值穩定。）

### 4.4 VAE vs GAN

| | VAE | GAN |
|---|---|---|
| 訓練 | 穩定（單一目標） | 不穩定（對抗） |
| 似然 | 有下界可算 | 無 |
| 樣本品質 | 偏模糊 | 銳利 |
| 編碼器 | 有（可得潛在表示） | 通常沒有 |

---

## 5. 擴散模型（Diffusion Models）

近年影像生成（Stable Diffusion、DALL·E 2/3、Imagen）的主流。

### 5.1 前向過程（加噪，固定、無參數）

$$
q(x_t\mid x_{t-1}) = \mathcal{N}\big(\sqrt{1-\beta_t}\thinspace x_{t-1},\  \beta_t I\big), \quad t = 1, \dots, T
$$

令 $\alpha_t = 1-\beta_t$， $\bar\alpha_t = \prod_{s=1}^t\alpha_s$，可以**一步跳到任意 $t$**：

$$
x_t = \sqrt{\bar\alpha_t}\thinspace x_0 + \sqrt{1 - \bar\alpha_t}\thinspace\epsilon, \qquad \epsilon\sim\mathcal{N}(0, I)
$$

$T$ 夠大（例如 1000）時 $x_T\approx\mathcal{N}(0, I)$。

### 5.2 反向過程（去噪，學習）

學習 $p_\theta(x_{t-1}\mid x_t)$。DDPM 的關鍵簡化：讓網路 $\epsilon_\theta(x_t, t)$ **預測加入的雜訊**，訓練目標極其簡單：

$$
\mathcal{L} = \mathbb{E}_{x_0, t, \epsilon}\Big[\big\lVert\epsilon - \epsilon_\theta\big(\sqrt{\bar\alpha_t}x_0 + \sqrt{1-\bar\alpha_t}\epsilon,\  t\big)\big\rVert^2\Big]
$$

```
訓練：
    取 x₀ ~ 資料，t ~ Uniform{1..T}，ε ~ N(0, I)
    x_t = √ᾱ_t · x₀ + √(1-ᾱ_t) · ε
    loss = ‖ε - ε_θ(x_t, t)‖²

取樣：
    x_T ~ N(0, I)
    for t = T, …, 1:
        z ~ N(0, I)（t > 1），否則 z = 0
        x_{t-1} = 1/√α_t · (x_t - β_t/√(1-ᾱ_t) · ε_θ(x_t, t)) + σ_t · z
    回傳 x₀
```

### 5.3 系統觀點

- 訓練：每步只需一次網路前向/反向（隨機抽一個 $t$），像普通的迴歸問題，**穩定**
- 取樣：需要**數十到上千次**網路前向 → 推論成本高。加速方法：DDIM（較少步數的確定性取樣）、蒸餾（consistency models）、在潛在空間做擴散（Latent Diffusion / Stable Diffusion：先用 VAE 把影像壓到小的潛在空間）
- 網路通常是 U-Net（卷積 + 注意力 + 時間步嵌入）或 Transformer（DiT）
- 條件生成：classifier-free guidance $\tilde\epsilon = (1+w)\epsilon_\theta(x_t, c) - w\thinspace\epsilon_\theta(x_t, \varnothing)$

---

## 重點整理

- 生成模型的難點：沒有逐樣本的標準答案，要讓整個分佈相似
- GAN： $\min_G\max_D$；最佳 $D^\ast = p_{data}/(p_{data} + p_g)$，對應 JSD；用非飽和損失訓練 $G$
- 判別器 = 可學習的損失函數；系統面要注意 detach 與兩組優化器
- 轉置卷積 = 乘 $C^\top$ = 卷積對輸入的梯度
- VAE：最大化 ELBO = 重建 − KL；重參數化 $z = \mu + \sigma\epsilon$ 使取樣可微
- 擴散：固定的加噪過程 + 學習預測雜訊；訓練穩定、取樣昂貴

## 自我檢測

1. 推導固定 $G$ 時的最佳判別器 $D^\ast(x)$。
2. 為什麼更新判別器時要對 $G(z)$ detach？不 detach 會出錯嗎？
3. 為什麼用 $-\log D(G(z))$ 取代 $\log(1 - D(G(z)))$ 作為生成器的損失？
4. 重參數化技巧解決了什麼問題？
5. 擴散模型中，為什麼可以直接從 $x_0$ 一步算出 $x_t$？這對訓練效率有什麼意義？

<details>
<summary>參考答案</summary>

1. 對每個 $x$ 最大化 $f(D) = a\log D + b\log(1-D)$， $a = p_{data}(x)$、 $b = p_g(x)$。 $f'(D) = a/D - b/(1-D) = 0 \Rightarrow D = a/(a+b)$。
2. 不 detach 不會讓 $D$ 的更新出錯（只呼叫 $D$ 的優化器），但會讓反向傳播多算一次穿過 $G$ 的梯度（浪費計算與記憶體），而且會在 $G$ 的參數上累積梯度，若下一步沒有清空就會污染 $G$ 的更新。
3. 訓練初期 $D(G(z))\approx0$， $\log(1-D)$ 在此處很平坦（飽和），梯度很小； $-\log D$ 在 $D\to0$ 時梯度很大， $G$ 學得動。兩者的不動點相同。
4. 取樣運算對分佈參數不可微；改寫成 $z = \mu + \sigma\epsilon$ 後，隨機性來自與參數無關的 $\epsilon$， $z$ 是 $\mu, \sigma$ 的可微函數，梯度可以正常反向傳播。
5. 高斯加噪的組合仍是高斯， $x_t\mid x_0$ 有閉式解。訓練時不需要模擬 $t$ 步的鏈，每個樣本可以隨機抽 $t$、一步產生 $x_t$，訓練成本與 $T$ 無關。

</details>

## 延伸閱讀

- Goodfellow et al., *Generative Adversarial Nets*（2014）
- Radford et al., *DCGAN*（2015）；Zhu et al., *CycleGAN*（2017）；Arjovsky et al., *Wasserstein GAN*（2017）
- Kingma & Welling, *Auto-Encoding Variational Bayes*（2013）
- Ho, Jain & Abbeel, *Denoising Diffusion Probabilistic Models*（2020）；Song et al., *DDIM*（2020）
- Rombach et al., *High-Resolution Image Synthesis with Latent Diffusion Models*（2022）
- Odena et al., *Deconvolution and Checkerboard Artifacts*（Distill, 2016）
