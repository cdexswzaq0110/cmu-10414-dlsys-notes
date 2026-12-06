"""卷積的三種實作 + 反向傳播的驗證（對應第 11、14 章）。

佈局與 Needle 相同：輸入 Z 為 NHWC，權重 W 為 (K, K, C_in, C_out)。

  1. conv_naive      ：7 層迴圈（最直接、最慢）
  2. conv_matmul     ：對 kernel 位置 (i, j) 迴圈，每次一個批次矩陣乘法
  3. conv_im2col     ：用 as_strided 建立 6 維檢視，一次大矩陣乘法（支援 padding、stride）

反向傳播：
  - 一維單通道：驗證「對輸入的梯度 = 補零後的 out_grad 與翻轉 kernel 做互相關」
  - 二維多通道：用 im2col 的伴隨運算 col2im（scatter-add）求 dZ、用 Âᵀ G 求 dW，
    並以數值梯度驗證

⚠️ 教學用；HW4 要求用 Needle 的運算子（flip、dilate、conv…）推導並實作梯度，
   這裡刻意採用不同的方法（col2im），請自己完成作業中的推導。

執行：python conv_im2col.py
"""
import time

import numpy as np
from numpy.lib.stride_tricks import as_strided


# ======================================================================
# 前向：三種實作
# ======================================================================
def conv_naive(Z, W):
    N, H, W_, C_in = Z.shape
    K, _, _, C_out = W.shape
    Ho, Wo = H - K + 1, W_ - K + 1
    out = np.zeros((N, Ho, Wo, C_out))
    for n in range(N):
        for c_in in range(C_in):
            for c_out in range(C_out):
                for y in range(Ho):
                    for x in range(Wo):
                        for i in range(K):
                            for j in range(K):
                                out[n, y, x, c_out] += Z[n, y + i, x + j, c_in] * W[i, j, c_in, c_out]
    return out


def conv_matmul(Z, W):
    N, H, W_, C_in = Z.shape
    K, _, _, C_out = W.shape
    Ho, Wo = H - K + 1, W_ - K + 1
    out = np.zeros((N, Ho, Wo, C_out))
    for i in range(K):
        for j in range(K):
            out += Z[:, i:i + Ho, j:j + Wo, :] @ W[i, j]     # (N,Ho,Wo,C_in) @ (C_in,C_out)
    return out


def im2col_view(Z, K, stride=1):
    """回傳 6 維檢視 (N, Ho, Wo, K, K, C_in)，不複製資料。"""
    N, H, W_, C_in = Z.shape
    Ns, Hs, Ws, Cs = Z.strides                                 # NumPy 的 strides 單位是 bytes
    Ho, Wo = (H - K) // stride + 1, (W_ - K) // stride + 1
    return as_strided(Z, shape=(N, Ho, Wo, K, K, C_in),
                      strides=(Ns, Hs * stride, Ws * stride, Hs, Ws, Cs))


def conv_im2col(Z, W, stride=1, padding=0):
    if padding:
        Z = np.pad(Z, ((0, 0), (padding, padding), (padding, padding), (0, 0)))
    Z = np.ascontiguousarray(Z)
    K, _, C_in, C_out = W.shape
    view = im2col_view(Z, K, stride)
    N, Ho, Wo = view.shape[:3]
    A = view.reshape(-1, K * K * C_in)                         # ← 這一步才真的複製（compact）
    return (A @ W.reshape(-1, C_out)).reshape(N, Ho, Wo, C_out)


# ======================================================================
# 反向（二維、多通道）：im2col 的伴隨 = col2im（scatter-add）
# ======================================================================
def conv_backward_col2im(Z, W, G, stride=1, padding=0):
    """回傳 (dZ, dW)。G = ∂ℓ/∂out，形狀 (N, Ho, Wo, C_out)。"""
    Zp = np.ascontiguousarray(np.pad(Z, ((0, 0), (padding, padding), (padding, padding), (0, 0))))
    K, _, C_in, C_out = W.shape
    view = im2col_view(Zp, K, stride)
    N, Ho, Wo = view.shape[:3]
    A = view.reshape(-1, K * K * C_in)
    G2 = G.reshape(-1, C_out)

    dW = (A.T @ G2).reshape(W.shape)                           # 線性層的權重梯度：Âᵀ G
    dA = (G2 @ W.reshape(-1, C_out).T).reshape(N, Ho, Wo, K, K, C_in)

    # col2im：把每個窗口的梯度「加回」它來自的輸入位置（同一個輸入像素可能屬於多個窗口）
    dZp = np.zeros_like(Zp)
    for i in range(K):
        for j in range(K):
            dZp[:, i:i + stride * Ho:stride, j:j + stride * Wo:stride, :] += dA[:, :, :, i, j, :]
    H, W_ = Z.shape[1:3]
    return dZp[:, padding:padding + H, padding:padding + W_, :], dW


# ======================================================================
# 反向（一維、單通道）：翻轉 kernel 的直覺
# ======================================================================
def corr1d(z, w):
    K = len(w)
    return np.array([z[y:y + K] @ w for y in range(len(z) - K + 1)])


def grad_input_1d_via_flip(g, w):
    """∂ℓ/∂z = 把 g 兩側各補 K-1 個 0，再與 flip(w) 做互相關。"""
    K = len(w)
    return corr1d(np.pad(g, (K - 1, K - 1)), w[::-1])


# ======================================================================
# 測試工具
# ======================================================================
def numerical_grad(f, x, eps=1e-6):
    g = np.zeros_like(x)
    it = np.nditer(x, flags=["multi_index"])
    for _ in it:
        idx = it.multi_index
        old = x[idx]
        x[idx] = old + eps
        fp = f()
        x[idx] = old - eps
        fm = f()
        x[idx] = old
        g[idx] = (fp - fm) / (2 * eps)
    return g


def rel_err(a, b):
    return np.linalg.norm(a - b) / max(np.linalg.norm(a) + np.linalg.norm(b), 1e-12)


def timeit(fn, *args, repeat=3):
    best = float("inf")
    for _ in range(repeat):
        t = time.perf_counter()
        fn(*args)
        best = min(best, time.perf_counter() - t)
    return best


def main():
    rng = np.random.default_rng(0)
    results = []

    print("[前向：三種實作的結果一致]")
    Z = rng.normal(size=(2, 8, 8, 3))
    W = rng.normal(size=(3, 3, 3, 4))
    o1, o2, o3 = conv_naive(Z, W), conv_matmul(Z, W), conv_im2col(Z, W)
    ok = np.allclose(o1, o2) and np.allclose(o1, o3)
    print(f"  {'✅' if ok else '❌'} naive / matmul / im2col 輸出形狀 {o1.shape}，最大差異 {np.abs(o1 - o3).max():.2e}")
    results.append(ok)

    view = im2col_view(Z, 3)
    print(f"  im2col 檢視 shape={view.shape}，strides（元素）={tuple(s // 8 for s in view.strides)}")
    print(f"  展開後元素數 {view.size}，原輸入 {Z.size}，為 {view.size / Z.size:.2f} 倍（第 14 章自我檢測第 3 題）")
    results.append(view.size == 1944)

    print("\n[padding 與 stride：與 naive 版本（先 pad、再取 stride 的輸出）比對]")
    for stride, padding in [(1, 1), (2, 0), (2, 1), (3, 2)]:
        Zp = np.pad(Z, ((0, 0), (padding, padding), (padding, padding), (0, 0)))
        ref = conv_naive(Zp, W)[:, ::stride, ::stride, :]
        got = conv_im2col(Z, W, stride=stride, padding=padding)
        ok = got.shape == ref.shape and np.allclose(got, ref)
        print(f"  {'✅' if ok else '❌'} stride={stride} padding={padding} → 輸出 {got.shape}")
        results.append(ok)

    print("\n[執行時間比較]")
    Zs, Ws = rng.normal(size=(1, 10, 10, 3)), rng.normal(size=(3, 3, 3, 8))
    print(f"  小輸入 (1,10,10,3)→8 通道：naive {timeit(conv_naive, Zs, Ws, repeat=1) * 1e3:8.2f} ms")
    Zb, Wb = rng.normal(size=(32, 32, 32, 16)), rng.normal(size=(3, 3, 16, 32))
    print(f"  大輸入 (32,32,32,16)→32 通道：matmul {timeit(conv_matmul, Zb, Wb) * 1e3:8.2f} ms，"
          f"im2col {timeit(conv_im2col, Zb, Wb) * 1e3:8.2f} ms（naive 版本在這個大小要超過一分鐘）")

    print("\n[反向（一維）：對輸入的梯度 = 補零後與翻轉的 kernel 做互相關]")
    z, w = rng.normal(size=7), rng.normal(size=3)
    g = rng.normal(size=5)                                       # ℓ = Σ g · corr1d(z, w)
    num = numerical_grad(lambda: float(g @ corr1d(z, w)), z)
    ana = grad_input_1d_via_flip(g, w)
    ok = rel_err(num, ana) < 1e-7
    print(f"  {'✅' if ok else '❌'} 相對誤差 {rel_err(num, ana):.2e}")
    results.append(ok)

    print("\n[反向（二維多通道）：col2im 與數值梯度比對]")
    for stride, padding in [(1, 0), (1, 1), (2, 1)]:
        Z = rng.normal(size=(2, 6, 6, 2))
        W = rng.normal(size=(3, 3, 2, 3))
        G = rng.normal(size=conv_im2col(Z, W, stride, padding).shape)
        loss = lambda: float((conv_im2col(Z, W, stride, padding) * G).sum())
        dZ, dW = conv_backward_col2im(Z, W, G, stride, padding)
        eZ, eW = rel_err(dZ, numerical_grad(loss, Z)), rel_err(dW, numerical_grad(loss, W))
        ok = eZ < 1e-7 and eW < 1e-7
        print(f"  {'✅' if ok else '❌'} stride={stride} padding={padding}：dZ 相對誤差 {eZ:.2e}，dW 相對誤差 {eW:.2e}")
        results.append(ok)

    print(f"\n總結：{sum(results)}/{len(results)} 項通過", "✅" if all(results) else "❌")


if __name__ == "__main__":
    main()
