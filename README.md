# CMU 10-414/714：深度學習系統 — 繁體中文共筆

> **CMU 10-414/714: Deep Learning Systems: Algorithms and Implementation**
> 原課程由 Tianqi Chen（陳天奇，TVM / XGBoost / MXNet 作者）與 Zico Kolter 開設，Fall 2026 由 Tim Dettmers 與 Tianqi Chen 授課。
> 本共筆以 Fall 2026 官方講次為主軸，並對照 2022 年公開線上課程（YouTube 錄影）的內容。

這門課的核心是：**從零打造一個深度學習框架——Needle（Necessary Elements of Deep Learning）**。
你會親手實作自動微分、神經網路模組、優化器、資料載入、CPU/GPU 張量後端，最後用自己的框架訓練 CNN、LSTM、Transformer。

讀完這份共筆，你會真正理解 `loss.backward()` 背後發生了什麼、為什麼 `x.view()` 有時會報錯要你先 `.contiguous()`、GPU 矩陣乘法為什麼要分塊、以及大模型如何在有限的記憶體中訓練。

---

## 📚 目錄

### Part I：機器學習與自動微分基礎

| # | 主題 | 類型 | 對應作業 |
|:---:|---|:---:|:---:|
| 01 | [課程介紹：為什麼要學深度學習系統？](notes/01-introduction.md) | 理論 | — |
| 02 | [ML 複習與 Softmax 迴歸](notes/02-softmax-regression.md) | 理論 | HW0 |
| 03 | [「手動」神經網路與反向傳播](notes/03-manual-neural-networks.md) | 理論 | HW0 |
| 04 | [自動微分（Automatic Differentiation）](notes/04-automatic-differentiation.md) | 理論 | HW1 |
| 05 | [自動微分實作：Needle 的計算圖](notes/05-autodiff-implementation.md) | 💻 實作 | HW1 |

### Part II：神經網路函式庫

| # | 主題 | 類型 | 對應作業 |
|:---:|---|:---:|:---:|
| 06 | [全連接網路、最佳化與初始化](notes/06-optimization-initialization.md) | 理論 | HW2 |
| 07 | [神經網路函式庫的抽象設計](notes/07-nn-library-abstractions.md) | 理論 | HW2 |
| 08 | [正規化（Normalization）、Dropout 與正則化](notes/08-normalization-regularization.md) | 理論 + 實作 | HW2 |
| 09 | [神經網路函式庫實作](notes/09-nn-library-implementation.md) | 💻 實作 | HW2 |

### Part III：硬體加速

| # | 主題 | 類型 | 對應作業 |
|:---:|---|:---:|:---:|
| 10 | [線性代數的硬體加速（CPU）](notes/10-hardware-acceleration.md) | 理論 | HW3 |
| 11 | [卷積神經網路](notes/11-convolutional-networks.md) | 理論 | HW4 |
| 12 | [GPU 加速與 CUDA 程式設計](notes/12-gpu-acceleration.md) | 理論 | HW3 |
| 13 | [硬體加速實作：NDArray 與 strides](notes/13-hardware-acceleration-implementation.md) | 💻 實作 | HW3 |
| 14 | [卷積的實作（im2col）](notes/14-convolution-implementation.md) | 💻 實作 | HW4 |

### Part IV：序列模型與 Transformer

| # | 主題 | 類型 | 對應作業 |
|:---:|---|:---:|:---:|
| 15 | [序列建模與 RNN / LSTM](notes/15-sequence-modeling-rnn.md) | 理論 | HW4 |
| 16 | [序列模型實作](notes/16-rnn-implementation.md) | 💻 實作 | HW4 |
| 17 | [Transformer 與自迴歸模型](notes/17-transformers.md) | 理論 | HW4 Extra |
| 18 | [Transformer 實作](notes/18-transformer-implementation.md) | 💻 實作 | HW4 Extra |

### Part V：大規模訓練、生成模型與部署

| # | 主題 | 類型 |
|:---:|---|:---:|
| 19 | [訓練大型模型：記憶體與平行化](notes/19-training-large-models.md) | 理論 |
| 20 | [生成模型：GAN、VAE 與擴散模型](notes/20-generative-models.md) | 理論 |
| 21 | [生成模型實作](notes/21-generative-models-implementation.md) | 💻 實作 |
| 22 | [客製化預訓練模型：微調、PEFT 與量化](notes/22-customize-pretrained-models.md) | 理論 |
| 23 | [模型部署與機器學習編譯](notes/23-model-deployment-ml-compilation.md) | 理論 |
| 24 | [未來方向](notes/24-future-directions.md) | 理論 |

**其他資源**

- 📝 [作業導讀（HW0–HW4、HW4 Extra、Final Project）](homework/README.md)
- 💻 [可執行範例：迷你 Needle（自動微分 + NN + 優化器）、strided NDArray、im2col 卷積、玩具 GAN](code/README.md)
- 📖 [中英術語對照表](glossary.md)
- 🤝 [共筆貢獻指南](CONTRIBUTING.md)

---

## 🧱 Needle 架構總覽

這是整門課要打造的東西，建議先看一眼，學習時隨時回來對照：

```
┌──────────────────────────────────────────────────────────────────┐
│  python/needle/                                                  │
│  ├── autograd.py      Value / Tensor / Op / 計算圖 / 反向傳播     HW1 │
│  ├── ops/             各種運算的 compute() 與 gradient()         HW1–4 │
│  ├── init/            xavier / kaiming 初始化                    HW2 │
│  ├── nn/              Module / Parameter / Linear / BatchNorm …  HW2,4 │
│  ├── optim.py         SGD（momentum）/ Adam                      HW2 │
│  ├── data/            Dataset / DataLoader / transforms          HW2 │
│  └── backend_ndarray/                                            │
│      ├── ndarray.py   NDArray：shape / strides / offset / device HW3 │
│      ├── ndarray_backend_cpu.cc   C++ CPU 後端                   HW3 │
│      └── ndarray_backend_cuda.cu  CUDA GPU 後端                  HW3 │
└──────────────────────────────────────────────────────────────────┘
                 ↓ 用自己的框架訓練
   MLP-ResNet（MNIST）→ ResNet-9（CIFAR-10）→ LSTM 語言模型（PTB）→ Transformer
```

---

## 🗺️ 建議學習路線（約 14 週）

```
第 1 週    01 → 02（做 HW0：softmax 迴歸、兩層網路、C++ 版本）
第 2–3 週  03 → 04 → 05（做 HW1：自動微分）
第 4–5 週  06 → 07 → 08 → 09（做 HW2：nn / optim / data）
第 6–8 週  10 → 12 → 13（做 HW3：NDArray CPU/CUDA 後端）←── 最硬的一份
第 9–10 週 11 → 14 → 15 → 16（做 HW4：卷積、ResNet、RNN/LSTM）
第 11 週   17 → 18（HW4 Extra：Transformer）
第 12–14 週 19 → 20 → 21 → 22 → 23 → 24（Final Project）
```

**先備知識**：
- 系統程式設計（CMU 15-213 等級）：C/C++、記憶體、快取
- 線性代數、微積分、基本機率
- Python（NumPy）與基本機器學習概念
- HW0 是診斷測驗：如果做得很吃力，建議先補基礎

---

## 🧭 課程資訊（Fall 2026，依官方網站整理）

| 項目 | 內容 |
|---|---|
| 成績 | 作業 45%、Final Project 45%、課堂參與 10%（Ed 討論區） |
| 作業 | HW0–HW4（Jupyter notebook + GitHub repo，於 Colab 執行），以 mugrade 自動評分；HW4 Extra 僅 714 |
| 遲交 | 全學期 5 天 late days，每份最多 2 天，Final Project 不適用 |
| 協作 | 作業個人完成；Final Project 2–3 人一組 |
| 生成式 AI | 允許用於寫程式，但學生須對內容負全責；官方強烈建議 HW0 不要用 AI |
| Final Project | 在 **Needle**（而非 PyTorch）中實作非平凡的模型或元件；提案 5%、中期檢查 5%、影片 25%、報告與程式 65% |

---

## 🔗 參考資源

### 官方資源
- 課程網站：<https://dlsyscourse.org/>（講義、notebook、作業連結）
- 2022 年線上公開課錄影：YouTube 搜尋「Deep Learning Systems Lecture」（10-714 Online）
- 作業 repo：<https://github.com/dlsyscourse>（hw0、hw1、…、lecture notebooks）

### 本共筆整理時參考的社群資源
| 資源 | 語言 | 說明 |
|---|---|---|
| [csdiy.wiki — CMU 10-414/714](https://csdiy.wiki/机器学习系统/CMU10-414/) | 簡中 | 課程介紹與學習資源彙整 |
| [PKUFlyingPig/CMU10-714](https://github.com/PKUFlyingPig/CMU10-714) | 英 | 學習資料與作業實作彙整（引用最多） |
| [navalnica/dl_sys_course_notes](https://github.com/navalnica/dl_sys_course_notes) | 英 | 基於 2022 公開課的筆記（Jupyter） |
| [matrix72c/DLSysHW](https://github.com/matrix72c/DLSysHW) | 簡中 | 作業實作與中文學習筆記連結 |
| [ickma2311 的 DLSys 筆記](https://ickma2311.github.io/ML/DLSys/index.html) | 英 | 線上筆記網站 |
| [kcxain/dlsys](https://github.com/kcxain/dlsys) | — | 2022 版作業個人實作 |

> ⚠️ 上述部分 repo 含作業解答。**強烈建議先自己完成作業再參考**——這門課的價值就在於親手實作。

### 延伸閱讀
- Tianqi Chen 等人的 *Machine Learning Compilation*（MLC）線上課程：<https://mlc.ai/>
- *Dive into Deep Learning*（d2l.ai）
- PyTorch 內部機制：Edward Yang, *PyTorch internals*（部落格）
- *Programming Massively Parallel Processors*（CUDA 經典教科書）
- Stanford CS336: *Language Modeling from Scratch*、UW CSE 599W（早期 DL Systems 課程）

---

## 📄 授權

筆記內容採 [CC BY-NC-SA 4.0](LICENSE)，範例程式碼採 MIT。課程投影片、notebook 與作業之著作權屬於原作者與 Carnegie Mellon University，本 repo 不重新散布。

## ✍️ 共筆說明

歡迎發 Issue 或 Pull Request 一起改進，請參考 [CONTRIBUTING.md](CONTRIBUTING.md)。**請不要上傳可直接繳交的作業解答。**
