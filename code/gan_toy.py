"""用 mini_needle 訓練一個二維高斯分佈的 GAN（對應第 21 章）。

設定仿照課堂 notebook 的玩具問題：
  - 真實資料：x = ε A + μ，ε ~ N(0, I)，所以真實分佈是 N(μ, AᵀA)
  - 生成器 G：一個線性層 2 → 2（G(z) = z W + b），能表示任意二維高斯
  - 判別器 D：小型 MLP，輸出兩類的 logits（0 = 假、1 = 真）

示範兩種寫法：
  1. 直接寫出交替更新 D 與 G 的訓練迴圈
  2. 把判別器包成 GANLoss 模組：「判別器 = 可學習的損失函數」

執行：python gan_toy.py
"""
import numpy as np

from mini_needle import Adam, Linear, ReLUModule, Sequential, SoftmaxLoss, Tensor

A = np.array([[1.0, 2.0], [-0.2, 0.5]])
MU = np.array([2.0, 1.0])
TRUE_COV = A.T @ A


def sample_real(n, rng):
    return rng.normal(0, 1, (n, 2)) @ A + MU


def make_models(rng):
    G = Linear(2, 2, rng)
    D = Sequential(Linear(2, 20, rng), ReLUModule(), Linear(20, 10, rng), ReLUModule(), Linear(10, 2, rng))
    return G, D


def stats(G, rng, n=20000):
    fake = G(Tensor(rng.normal(0, 1, (n, 2)), requires_grad=False)).numpy()
    return fake.mean(axis=0), np.cov(fake.T)


# ---------------------------------------------------------------------
# 寫法一：明確的交替訓練迴圈
# ---------------------------------------------------------------------
def train_explicit(steps=3000, batch=128, seed=0):
    rng = np.random.default_rng(seed)
    G, D = make_models(rng)
    opt_g, opt_d = Adam(G.parameters(), lr=0.01), Adam(D.parameters(), lr=0.01)
    loss_fn = SoftmaxLoss()
    ones, zeros = np.ones(batch, dtype=int), np.zeros(batch, dtype=int)

    for step in range(steps):
        # (1) 更新 G：希望 D 把假樣本判成「真」（非飽和損失 = 標籤 1 的交叉熵）
        z = Tensor(rng.normal(0, 1, (batch, 2)), requires_grad=False)
        fake = G(z)
        opt_g.reset_grad()
        loss_g = loss_fn(D(fake), ones)
        loss_g.backward()            # 梯度穿過 D 流回 G；只呼叫 G 的優化器
        opt_g.step()

        # (2) 更新 D：真 → 1，假 → 0；假樣本要 detach，梯度不必流回 G
        real = Tensor(sample_real(batch, rng), requires_grad=False)
        opt_d.reset_grad()
        loss_d = loss_fn(D(real), ones) + loss_fn(D(fake.detach()), zeros)
        loss_d.backward()
        opt_d.step()

        if step % 1000 == 0 or step == steps - 1:
            print(f"  step {step:4d}  loss_D = {loss_d.numpy():.4f}  loss_G = {loss_g.numpy():.4f}")
    return G


# ---------------------------------------------------------------------
# 寫法二：把判別器包成一個「損失函數」模組
# ---------------------------------------------------------------------
class GANLoss:
    """呼叫時：先用 (真, 假) 更新內部的判別器一步，再回傳生成器的損失。

    對生成器而言，這就是一個普通的、會自我學習的損失函數。
    """

    def __init__(self, D, opt_d, rng):
        self.D, self.opt_d, self.rng = D, opt_d, rng
        self.loss_fn = SoftmaxLoss()

    def _update_discriminator(self, real, fake):
        n = real.shape[0]
        self.opt_d.reset_grad()
        loss = (self.loss_fn(self.D(real), np.ones(n, dtype=int))
                + self.loss_fn(self.D(fake.detach()), np.zeros(n, dtype=int)))
        loss.backward()
        self.opt_d.step()

    def __call__(self, real, fake):
        self._update_discriminator(real, fake)
        return self.loss_fn(self.D(fake), np.ones(fake.shape[0], dtype=int))


def train_modular(steps=3000, batch=128, seed=1):
    rng = np.random.default_rng(seed)
    G, D = make_models(rng)
    opt_g = Adam(G.parameters(), lr=0.01)
    gan_loss = GANLoss(D, Adam(D.parameters(), lr=0.01), rng)
    for _ in range(steps):
        z = Tensor(rng.normal(0, 1, (batch, 2)), requires_grad=False)
        real = Tensor(sample_real(batch, rng), requires_grad=False)
        fake = G(z)
        opt_g.reset_grad()
        loss = gan_loss(real, fake)          # 與一般監督式訓練的寫法相同
        loss.backward()
        opt_g.step()
    return G


def report(name, G, rng):
    mean, cov = stats(G, rng)
    err_mu = np.linalg.norm(mean - MU)
    err_cov = np.linalg.norm(cov - TRUE_COV) / np.linalg.norm(TRUE_COV)
    print(f"[{name}] 生成分佈平均 = {np.round(mean, 3)}（目標 {MU}），誤差 {err_mu:.3f}")
    print(f"[{name}] 生成分佈共變異數 =\n{np.round(cov, 3)}")
    print(f"[{name}] 共變異數相對誤差 = {err_cov:.3f}")
    return err_mu, err_cov


def main():
    rng = np.random.default_rng(123)
    print("真實分佈：平均", MU, "共變異數 AᵀA =\n", np.round(TRUE_COV, 3))

    G0, _ = make_models(np.random.default_rng(0))
    print("\n== 訓練前 ==")
    report("未訓練", G0, rng)

    print("\n== 寫法一：明確的交替訓練迴圈 ==")
    G1 = train_explicit()
    e1 = report("explicit", G1, rng)

    print("\n== 寫法二：GANLoss 模組 ==")
    G2 = train_modular()
    e2 = report("modular", G2, rng)

    # GAN 的解會在最佳點附近震盪，所以門檻設得寬鬆
    ok = all(mu < 0.3 and cov < 0.3 for mu, cov in (e1, e2))
    print("\n結果：", "通過 ✅（生成分佈接近真實分佈）" if ok else "未收斂 ❌（可調整學習率或步數）")


if __name__ == "__main__":
    main()
