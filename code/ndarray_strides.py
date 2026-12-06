"""迷你 NDArray：用「一維記憶體 + shape/strides/offset」表示多維陣列（對應第 13 章）。

重點：
  - reshape / permute / broadcast_to / __getitem__ 只改 metadata，不複製資料（檢視，view）
  - compact() 把任意 strides 的檢視複製成緊湊的 row-major 佈局
    · 方法 A：里程表（odometer）迴圈 —— CPU 寫法
    · 方法 B：由線性索引反推多維索引 —— CUDA 每個 thread 的寫法
  - setitem：compact 的反向（寫入一個非緊湊檢視）
  - tile 檢視：用 as_strided 免費得到分塊矩陣乘法需要的 (m/T, n/T, T, T) 佈局

所有運算都與 NumPy 的結果比對驗證。

⚠️ 教學用簡化版，介面與官方作業（HW3 的 ndarray.py）不同，不能直接拿來繳交作業。

執行：python ndarray_strides.py
"""
import math

import numpy as np


def prod(xs):
    return math.prod(xs) if xs else 1


def compact_strides(shape):
    """row-major（C order）的緊湊 strides，單位是「元素」。"""
    stride, res = 1, []
    for dim in reversed(shape):
        res.append(stride)
        stride *= dim
    return tuple(reversed(res))


class MiniNDArray:
    def __init__(self, handle, shape, strides=None, offset=0):
        self.handle = handle                     # 一維 NumPy 陣列，模擬後端配置的記憶體
        self.shape = tuple(shape)
        self.strides = tuple(strides) if strides is not None else compact_strides(shape)
        self.offset = offset

    # ------------------------------------------------------------------
    @staticmethod
    def from_numpy(a):
        a = np.ascontiguousarray(a, dtype=np.float64)
        return MiniNDArray(a.reshape(-1).copy(), a.shape)

    @property
    def ndim(self):
        return len(self.shape)

    @property
    def size(self):
        return prod(self.shape)

    def is_compact(self):
        return (self.offset == 0 and self.strides == compact_strides(self.shape)
                and self.handle.size == self.size)

    def as_strided(self, shape, strides):
        """建立一個共享同一塊記憶體的新檢視。"""
        return MiniNDArray(self.handle, shape, strides, self.offset)

    # ------------------------------------------------------------------
    # 檢視運算（只改 metadata）
    # ------------------------------------------------------------------
    def reshape(self, new_shape):
        if prod(new_shape) != self.size:
            raise ValueError("元素個數不符")
        if not self.is_compact():
            raise ValueError("非緊湊陣列不能直接 reshape，請先 compact()")
        return MiniNDArray(self.handle, new_shape, compact_strides(new_shape), 0)

    def permute(self, axes):
        return MiniNDArray(self.handle,
                           [self.shape[a] for a in axes],
                           [self.strides[a] for a in axes],
                           self.offset)

    def broadcast_to(self, new_shape):
        if len(new_shape) != self.ndim:
            raise ValueError("本簡化版只支援維度數相同的廣播")
        strides = []
        for old, new, st in zip(self.shape, new_shape, self.strides):
            if old == new:
                strides.append(st)
            elif old == 1:
                strides.append(0)            # ⭐ 被廣播的維度 stride = 0
            else:
                raise ValueError(f"無法把大小 {old} 廣播成 {new}")
        return MiniNDArray(self.handle, new_shape, strides, self.offset)

    def _process_slices(self, idxs):
        if not isinstance(idxs, tuple):
            idxs = (idxs,)
        idxs = idxs + (slice(None),) * (self.ndim - len(idxs))
        out = []
        for idx, dim in zip(idxs, self.shape):
            if isinstance(idx, int):                     # 整數索引 → 長度 1 的 slice（維度數不變）
                idx = idx % dim
                out.append(slice(idx, idx + 1, 1))
            else:
                start, stop, step = idx.indices(dim)
                if step <= 0:
                    raise ValueError("本簡化版只支援正的 step")
                out.append(slice(start, stop, step))
        return out

    def __getitem__(self, idxs):
        sl = self._process_slices(idxs)
        new_offset = self.offset + sum(s.start * st for s, st in zip(sl, self.strides))
        new_shape = [max(0, (s.stop - s.start + s.step - 1) // s.step) for s in sl]
        new_strides = [st * s.step for s, st in zip(sl, self.strides)]
        return MiniNDArray(self.handle, new_shape, new_strides, new_offset)

    def flip(self, axis):
        """沿某軸反轉：stride 取負號、offset 移到該軸最後一個元素（第 14 章的 Flip）。"""
        strides = list(self.strides)
        offset = self.offset + (self.shape[axis] - 1) * strides[axis]
        strides[axis] = -strides[axis]
        return MiniNDArray(self.handle, self.shape, strides, offset)

    # ------------------------------------------------------------------
    # Compact：方法 A（里程表）
    # ------------------------------------------------------------------
    def compact(self):
        out = np.empty(self.size, dtype=self.handle.dtype)
        idx = [0] * self.ndim
        for cnt in range(self.size):
            pos = self.offset + sum(i * s for i, s in zip(idx, self.strides))
            out[cnt] = self.handle[pos]
            for k in range(self.ndim - 1, -1, -1):       # 最後一維 +1，溢位就進位
                idx[k] += 1
                if idx[k] < self.shape[k]:
                    break
                idx[k] = 0
        return MiniNDArray(out, self.shape)

    # Compact：方法 B（每個「thread」由 gid 反推多維索引）
    def compact_by_gid(self):
        out = np.empty(self.size, dtype=self.handle.dtype)
        for gid in range(self.size):                      # 在 CUDA 中這個迴圈由各 thread 平行完成
            rem, pos = gid, self.offset
            for k in range(self.ndim - 1, -1, -1):
                pos += (rem % self.shape[k]) * self.strides[k]
                rem //= self.shape[k]
            out[gid] = self.handle[pos]
        return MiniNDArray(out, self.shape)

    # ------------------------------------------------------------------
    # Setitem：compact 的反向
    # ------------------------------------------------------------------
    def __setitem__(self, idxs, value):
        view = self[idxs]
        if isinstance(value, MiniNDArray):
            src = value.compact().handle
            if src.size != view.size:
                raise ValueError("形狀不符")
        else:
            src = np.full(view.size, float(value))
        idx = [0] * view.ndim
        for cnt in range(view.size):
            pos = view.offset + sum(i * s for i, s in zip(idx, view.strides))
            self.handle[pos] = src[cnt]                   # 寫入方向與 compact 相反
            for k in range(view.ndim - 1, -1, -1):
                idx[k] += 1
                if idx[k] < view.shape[k]:
                    break
                idx[k] = 0

    # ------------------------------------------------------------------
    # 縮減：permute 到最後一維 → compact → 每 reduce_size 個連續元素一組
    # ------------------------------------------------------------------
    def sum(self, axis):
        order = [a for a in range(self.ndim) if a != axis] + [axis]
        view = self.permute(order).compact()
        reduce_size = self.shape[axis]
        out = view.handle.reshape(-1, reduce_size).sum(axis=1)   # 後端 kernel：一維連續縮減
        out_shape = [1 if i == axis else s for i, s in enumerate(self.shape)]
        return MiniNDArray(out, out_shape)


def tile_view(a, T):
    """緊湊的 (m, n) → (m/T, n/T, T, T) 分塊檢視（第 10、13 章）。"""
    m, n = a.shape
    assert a.is_compact() and m % T == 0 and n % T == 0
    return a.as_strided((m // T, n // T, T, T), (n * T, T, n, 1))


def matmul_tiled(a, b, T):
    """用分塊佈局做矩陣乘法：C_tile[i, j] = Σ_k A_tile[i, k] @ B_tile[k, j]。"""
    m, n = a.shape
    _, p = b.shape
    At = tile_view(a, T).compact().handle.reshape(m // T, n // T, T, T)
    Bt = tile_view(b, T).compact().handle.reshape(n // T, p // T, T, T)
    Ct = np.zeros((m // T, p // T, T, T))
    for i in range(m // T):
        for j in range(p // T):
            for k in range(n // T):
                Ct[i, j] += At[i, k] @ Bt[k, j]          # 每個 T×T 區塊都是連續記憶體
    # (m/T, p/T, T, T) → permute (0, 2, 1, 3) → compact → (m, p)
    C = MiniNDArray(Ct.reshape(-1).copy(), Ct.shape).permute((0, 2, 1, 3)).compact()
    return C.reshape((m, p))


# ======================================================================
# 驗證
# ======================================================================
def check(name, mini, ref):
    got = mini.compact().handle.reshape(mini.shape)
    ok = got.shape == ref.shape and np.allclose(got, ref)
    print(f"  {'✅' if ok else '❌'} {name:<38} shape={tuple(mini.shape)} strides={tuple(mini.strides)} offset={mini.offset}")
    return ok


def main():
    rng = np.random.default_rng(0)
    results = []
    print("compact_strides((2, 3, 4)) =", compact_strides((2, 3, 4)))

    x_np = np.arange(24, dtype=np.float64).reshape(2, 3, 4)
    x = MiniNDArray.from_numpy(x_np)

    print("\n[檢視運算：只改 metadata，與 NumPy 比對]")
    results.append(check("reshape (4, 6)", x.reshape((4, 6)), x_np.reshape(4, 6)))
    results.append(check("permute (2, 0, 1)", x.permute((2, 0, 1)), x_np.transpose(2, 0, 1)))
    results.append(check("getitem [1, 0:3:2, 1:]", x[1, 0:3:2, 1:], x_np[1:2, 0:3:2, 1:]))
    results.append(check("getitem [:, 1, ::3]", x[:, 1, ::3], x_np[:, 1:2, ::3]))
    col = MiniNDArray.from_numpy(np.arange(3.0).reshape(3, 1))
    results.append(check("broadcast_to (3,1)→(3,4)", col.broadcast_to((3, 4)), np.broadcast_to(np.arange(3.0).reshape(3, 1), (3, 4))))
    results.append(check("flip axis=2", x.flip(2), x_np[:, :, ::-1]))
    results.append(check("permute 後再切片", x.permute((1, 2, 0))[::2, 1:3], x_np.transpose(1, 2, 0)[::2, 1:3]))

    # 檢視共享記憶體：改原陣列，檢視也會變
    v = x.permute((2, 1, 0))
    x.handle[5] = 999.0
    shared = v.compact().handle.reshape(v.shape)[1, 1, 0] == 999.0     # 元素 (0,1,1) 位址 = 0*12+1*4+1 = 5
    print(f"  {'✅' if shared else '❌'} 檢視與原陣列共享記憶體（改 handle[5]，permute 檢視也看到 999）")
    results.append(shared)
    x.handle[5] = 5.0

    try:
        x.permute((1, 0, 2)).reshape((6, 4))
        print("  ❌ 非緊湊陣列 reshape 應該報錯")
        results.append(False)
    except ValueError:
        print("  ✅ 非緊湊陣列 reshape 會要求先 compact")
        results.append(True)

    print("\n[compact 的兩種寫法]")
    view = x.permute((2, 0, 1))[1:, :, ::2]
    a = view.compact().handle
    b = view.compact_by_gid().handle
    ref = x_np.transpose(2, 0, 1)[1:, :, ::2].reshape(-1)
    ok = np.array_equal(a, ref) and np.array_equal(b, ref)
    print(f"  {'✅' if ok else '❌'} 里程表法與 gid 反推法結果相同，且等於 NumPy")
    results.append(ok)

    # 第 13 章自我檢測第 4 題：shape (2,3,4) 中 gid=17 → (1, 1, 1)
    rem, idx = 17, []
    for dim in reversed((2, 3, 4)):
        idx.append(rem % dim)
        rem //= dim
    ok = tuple(reversed(idx)) == (1, 1, 1)
    print(f"  {'✅' if ok else '❌'} gid=17 在 shape (2,3,4) 中的索引 = {tuple(reversed(idx))}")
    results.append(ok)

    print("\n[setitem：寫入非緊湊檢視]")
    y_np = np.zeros((4, 5))
    y = MiniNDArray.from_numpy(y_np)
    patch = rng.normal(size=(2, 3))
    y[1:4:2, ::2] = MiniNDArray.from_numpy(patch)
    y_np[1:4:2, ::2] = patch
    results.append(check("y[1:4:2, ::2] = patch", y, y_np))
    y[0, :] = 7.0
    y_np[0, :] = 7.0
    results.append(check("y[0, :] = 7（純量）", y, y_np))

    print("\n[縮減：permute 到最後一維再 compact]")
    for axis in range(3):
        results.append(check(f"sum(axis={axis})", x.sum(axis), x_np.sum(axis=axis, keepdims=True)))

    print("\n[分塊矩陣乘法的 tile 檢視]")
    A_np = rng.normal(size=(8, 12))
    B_np = rng.normal(size=(12, 4))
    A = MiniNDArray.from_numpy(A_np)
    tv = tile_view(A, 4)
    ref_tiles = A_np.reshape(2, 4, 3, 4).transpose(0, 2, 1, 3)
    results.append(check("tile_view (8,12) T=4", tv, ref_tiles))
    C = matmul_tiled(A, MiniNDArray.from_numpy(B_np), 4)
    results.append(check("matmul_tiled vs A @ B", C, A_np @ B_np))

    print(f"\n總結：{sum(results)}/{len(results)} 項通過", "✅" if all(results) else "❌")


if __name__ == "__main__":
    main()
