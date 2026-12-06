"""迷你 Needle：用 NumPy 實作的反向模式自動微分框架（約 400 行）。

設計刻意模仿課程的 Needle（第 04、05、07、09 章）：
  - Tensor 記錄 op 與 inputs，形成計算圖；cached_data 為 NumPy 陣列
  - 每個 Op 實作 compute()（NumPy 前向）與 gradient()（回傳 Tensor → 擴展計算圖）
  - compute_gradient_of_variables：反拓撲序 + 部分伴隨相加
  - nn：Parameter / Module / Linear / ReLU / Sequential / SoftmaxLoss
  - optim：SGD（momentum、weight decay）/ Adam

⚠️ 這是教學用的簡化版本，介面與官方作業不同，不能直接拿來繳交作業。

執行：python mini_needle.py
"""
import numpy as np

DTYPE = "float64"   # 用 float64 讓數值梯度檢查更精準


# =====================================================================
# 計算圖核心
# =====================================================================
class Op:
    def __call__(self, *args):
        return Tensor.make_from_op(self, args)

    def compute(self, *args):
        raise NotImplementedError

    def gradient(self, out_grad, node):
        """回傳每個輸入的部分伴隨（Tensor 或 tuple of Tensor）。"""
        raise NotImplementedError

    def gradient_as_tuple(self, out_grad, node):
        g = self.gradient(out_grad, node)
        return g if isinstance(g, tuple) else (g,)


class Tensor:
    def __init__(self, array, requires_grad=True):
        self.op = None
        self.inputs = []
        self.cached_data = np.array(array, dtype=DTYPE)
        self.requires_grad = requires_grad
        self.grad = None

    @staticmethod
    def make_from_op(op, inputs):
        t = Tensor.__new__(Tensor)
        t.op, t.inputs, t.grad = op, list(inputs), None
        t.requires_grad = any(x.requires_grad for x in inputs)
        t.cached_data = op.compute(*[x.cached_data for x in inputs])   # eager 模式
        return t

    # ---- 常用屬性 ----
    @property
    def shape(self):
        return self.cached_data.shape

    @property
    def ndim(self):
        return self.cached_data.ndim

    def numpy(self):
        return self.cached_data.copy()

    def detach(self):
        """切斷計算圖：回傳一個不追蹤梯度的新 Tensor（共享數值）。"""
        return Tensor(self.cached_data, requires_grad=False)

    @property
    def data(self):
        return self.detach()

    @data.setter
    def data(self, value):
        self.cached_data = np.array(value.cached_data, dtype=DTYPE)

    def backward(self, out_grad=None):
        if out_grad is None:
            out_grad = Tensor(np.ones(self.shape), requires_grad=False)
        compute_gradient_of_variables(self, out_grad)

    def __repr__(self):
        return f"Tensor({self.cached_data})"

    # ---- 運算子多載 ----
    def __add__(self, o):
        return EWiseAdd()(self, o) if isinstance(o, Tensor) else AddScalar(o)(self)

    __radd__ = __add__

    def __mul__(self, o):
        return EWiseMul()(self, o) if isinstance(o, Tensor) else MulScalar(o)(self)

    __rmul__ = __mul__

    def __sub__(self, o):
        return self + (-o)

    def __rsub__(self, o):
        return (-self) + o

    def __truediv__(self, o):
        return EWiseDiv()(self, o) if isinstance(o, Tensor) else MulScalar(1.0 / o)(self)

    def __pow__(self, p):
        return PowerScalar(p)(self)

    def __neg__(self):
        return MulScalar(-1.0)(self)

    def __matmul__(self, o):
        return MatMul()(self, o)

    def sum(self, axes=None):
        return Summation(axes)(self)

    def reshape(self, shape):
        return Reshape(shape)(self)

    def broadcast_to(self, shape):
        return BroadcastTo(shape)(self)

    def transpose(self):
        return Transpose()(self)


def find_topo_sort(node_list):
    """後序 DFS 得到拓撲順序（迭代版，避免深層網路超過遞迴上限）。"""
    visited, topo = set(), []
    for root in node_list:
        stack = [(root, False)]
        while stack:
            node, expanded = stack.pop()
            if expanded:
                topo.append(node)
                continue
            if id(node) in visited:
                continue
            visited.add(id(node))
            stack.append((node, True))
            for inp in reversed(node.inputs):
                if id(inp) not in visited:
                    stack.append((inp, False))
    return topo


def compute_gradient_of_variables(output_tensor, out_grad):
    """反向模式 AD：每個節點的伴隨 = 所有下游部分伴隨的和。"""
    node_to_grads = {id(output_tensor): [out_grad]}
    for node in reversed(find_topo_sort([output_tensor])):
        grads = node_to_grads.get(id(node))
        if not grads:
            continue
        adjoint = grads[0]
        for g in grads[1:]:
            adjoint = adjoint + g
        node.grad = adjoint
        if node.op is None:
            continue
        for inp, g in zip(node.inputs, node.op.gradient_as_tuple(adjoint, node)):
            if inp.requires_grad:
                node_to_grads.setdefault(id(inp), []).append(g)


# =====================================================================
# 運算（Ops）——每個都是 compute（前向）+ gradient（VJP）
# =====================================================================
class EWiseAdd(Op):
    def compute(self, a, b):
        return a + b

    def gradient(self, out_grad, node):
        return out_grad, out_grad


class AddScalar(Op):
    def __init__(self, s):
        self.s = s

    def compute(self, a):
        return a + self.s

    def gradient(self, out_grad, node):
        return out_grad


class EWiseMul(Op):
    def compute(self, a, b):
        return a * b

    def gradient(self, out_grad, node):
        a, b = node.inputs
        return out_grad * b, out_grad * a


class MulScalar(Op):
    def __init__(self, s):
        self.s = s

    def compute(self, a):
        return a * self.s

    def gradient(self, out_grad, node):
        return out_grad * self.s


class EWiseDiv(Op):
    def compute(self, a, b):
        return a / b

    def gradient(self, out_grad, node):
        a, b = node.inputs
        return out_grad / b, -out_grad * a / (b * b)


class PowerScalar(Op):
    def __init__(self, p):
        self.p = p

    def compute(self, a):
        return a ** self.p

    def gradient(self, out_grad, node):
        a = node.inputs[0]
        return out_grad * (a ** (self.p - 1)) * self.p


class Log(Op):
    def compute(self, a):
        return np.log(a)

    def gradient(self, out_grad, node):
        return out_grad / node.inputs[0]


class Exp(Op):
    def compute(self, a):
        return np.exp(a)

    def gradient(self, out_grad, node):
        return out_grad * node          # d/da e^a = e^a = 輸出本身


class ReLU(Op):
    def compute(self, a):
        return np.maximum(a, 0)

    def gradient(self, out_grad, node):
        mask = Tensor(node.inputs[0].cached_data > 0, requires_grad=False)
        return out_grad * mask


class MatMul(Op):
    def compute(self, a, b):
        return a @ b

    def gradient(self, out_grad, node):
        a, b = node.inputs
        ga = out_grad @ b.transpose()
        gb = a.transpose() @ out_grad
        # batch matmul 時，被廣播的前導維度要加總回去
        if ga.ndim > a.ndim:
            ga = ga.sum(tuple(range(ga.ndim - a.ndim)))
        if gb.ndim > b.ndim:
            gb = gb.sum(tuple(range(gb.ndim - b.ndim)))
        return ga, gb


class Transpose(Op):
    """交換最後兩個軸。"""

    def compute(self, a):
        return np.swapaxes(a, -1, -2)

    def gradient(self, out_grad, node):
        return out_grad.transpose()


class Reshape(Op):
    def __init__(self, shape):
        self.shape = tuple(shape)

    def compute(self, a):
        return a.reshape(self.shape)

    def gradient(self, out_grad, node):
        return out_grad.reshape(node.inputs[0].shape)


class Summation(Op):
    def __init__(self, axes=None):
        if isinstance(axes, int):
            axes = (axes,)
        self.axes = axes

    def compute(self, a):
        return a.sum(axis=self.axes)

    def gradient(self, out_grad, node):
        in_shape = node.inputs[0].shape
        axes = range(len(in_shape)) if self.axes is None else self.axes
        keep = [1 if i in {ax % len(in_shape) for ax in axes} else s for i, s in enumerate(in_shape)]
        return out_grad.reshape(keep).broadcast_to(in_shape)      # 加總 ↔ 廣播


class BroadcastTo(Op):
    def __init__(self, shape):
        self.shape = tuple(shape)

    def compute(self, a):
        return np.broadcast_to(a, self.shape).copy()

    def gradient(self, out_grad, node):
        in_shape = node.inputs[0].shape
        padded = (1,) * (len(self.shape) - len(in_shape)) + in_shape
        axes = tuple(i for i, (p, s) in enumerate(zip(padded, self.shape)) if p == 1 and s != 1)
        g = out_grad.sum(axes) if axes else out_grad
        return g.reshape(in_shape)                                 # 廣播 ↔ 加總


class LogSumExp(Op):
    """數值穩定的 log(sum(exp(z)))，沿 axes 縮減。"""

    def __init__(self, axes):
        self.axes = (axes,) if isinstance(axes, int) else axes

    def compute(self, z):
        m = z.max(axis=self.axes, keepdims=True)
        return (np.log(np.exp(z - m).sum(axis=self.axes, keepdims=True)) + m).squeeze(self.axes)

    def gradient(self, out_grad, node):
        z = node.inputs[0]
        keep = [1 if i in self.axes else s for i, s in enumerate(z.shape)]
        lse = node.reshape(keep).broadcast_to(z.shape)
        softmax = Exp()(z - lse)
        return out_grad.reshape(keep).broadcast_to(z.shape) * softmax


def exp(a):
    return Exp()(a)


def log(a):
    return Log()(a)


def relu(a):
    return ReLU()(a)


def logsumexp(a, axes):
    return LogSumExp(axes)(a)


# =====================================================================
# nn 模組
# =====================================================================
class Parameter(Tensor):
    """標記為模型參數的 Tensor。"""


class Module:
    training = True

    def parameters(self):
        return _collect(self.__dict__)

    def train(self):
        for m in _modules(self.__dict__):
            m.training = True
        self.training = True

    def eval(self):
        for m in _modules(self.__dict__):
            m.training = False
        self.training = False

    def __call__(self, *args):
        return self.forward(*args)


def _collect(value):
    if isinstance(value, Parameter):
        return [value]
    if isinstance(value, Module):
        return value.parameters()
    if isinstance(value, dict):
        return [p for v in value.values() for p in _collect(v)]
    if isinstance(value, (list, tuple)):
        return [p for v in value for p in _collect(v)]
    return []


def _modules(value):
    if isinstance(value, Module):
        return [value] + _modules(value.__dict__)
    if isinstance(value, dict):
        return [m for v in value.values() for m in _modules(v)]
    if isinstance(value, (list, tuple)):
        return [m for v in value for m in _modules(v)]
    return []


def kaiming_uniform(fan_in, fan_out, rng):
    bound = np.sqrt(2.0) * np.sqrt(3.0 / fan_in)       # gain=√2（ReLU）
    return rng.uniform(-bound, bound, size=(fan_in, fan_out))


class Linear(Module):
    def __init__(self, in_features, out_features, rng):
        self.weight = Parameter(kaiming_uniform(in_features, out_features, rng))
        self.bias = Parameter(kaiming_uniform(out_features, 1, rng).reshape(1, out_features))

    def forward(self, X):
        return X @ self.weight + self.bias.broadcast_to((X.shape[0], self.weight.shape[1]))


class ReLUModule(Module):
    def forward(self, x):
        return relu(x)


class Sequential(Module):
    def __init__(self, *modules):
        self.modules = list(modules)

    def forward(self, x):
        for m in self.modules:
            x = m(x)
        return x


class SoftmaxLoss(Module):
    def forward(self, logits, y):
        n, k = logits.shape
        one_hot = Tensor(np.eye(k)[y], requires_grad=False)
        return (logsumexp(logits, axes=(1,)) - (logits * one_hot).sum((1,))).sum() / n


# =====================================================================
# 優化器
# =====================================================================
class SGD:
    def __init__(self, params, lr=0.1, momentum=0.0, weight_decay=0.0):
        self.params, self.lr, self.momentum, self.wd = params, lr, momentum, weight_decay
        self.u = {}

    def reset_grad(self):
        for p in self.params:
            p.grad = None

    def step(self):
        for p in self.params:
            if p.grad is None:
                continue
            g = p.grad.cached_data + self.wd * p.cached_data
            u = self.momentum * self.u.get(id(p), 0.0) + (1 - self.momentum) * g
            self.u[id(p)] = u
            p.cached_data = p.cached_data - self.lr * u      # 直接改數值，不建立計算圖


class Adam:
    def __init__(self, params, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.0):
        self.params, self.lr, self.b1, self.b2, self.eps, self.wd = params, lr, beta1, beta2, eps, weight_decay
        self.t, self.m, self.v = 0, {}, {}

    def reset_grad(self):
        for p in self.params:
            p.grad = None

    def step(self):
        self.t += 1
        for p in self.params:
            if p.grad is None:
                continue
            g = p.grad.cached_data + self.wd * p.cached_data
            m = self.b1 * self.m.get(id(p), 0.0) + (1 - self.b1) * g
            v = self.b2 * self.v.get(id(p), 0.0) + (1 - self.b2) * g * g
            self.m[id(p)], self.v[id(p)] = m, v
            m_hat = m / (1 - self.b1 ** self.t)
            v_hat = v / (1 - self.b2 ** self.t)
            p.cached_data = p.cached_data - self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


# =====================================================================
# 測試
# =====================================================================
def numerical_grad(f, inputs, idx, eps=1e-6):
    x = inputs[idx].cached_data
    grad = np.zeros_like(x)
    for i in np.ndindex(x.shape):
        old = x[i]
        x[i] = old + eps
        fp = f(*inputs).cached_data.sum()
        x[i] = old - eps
        fm = f(*inputs).cached_data.sum()
        x[i] = old
        grad[i] = (fp - fm) / (2 * eps)
    return grad


def check_op(name, f, *shapes, positive=False, rng=None):
    inputs = []
    for s in shapes:
        arr = rng.standard_normal(s)
        if positive:
            arr = np.abs(arr) + 0.5
        inputs.append(Tensor(arr))
    out = f(*inputs)
    out.sum().backward()
    max_err = 0.0
    for i, t in enumerate(inputs):
        num = numerical_grad(f, inputs, i)
        max_err = max(max_err, np.abs(num - t.grad.cached_data).max())
    status = "✅" if max_err < 1e-5 else "❌"
    print(f"  {status} {name:<28s} 最大誤差 {max_err:.1e}")
    return max_err < 1e-5


def make_spiral(n_per_class=100, k=3, rng=None):
    X, y = [], []
    for c in range(k):
        r = np.linspace(0.0, 1, n_per_class)
        t = np.linspace(c * 4, (c + 1) * 4, n_per_class) + rng.standard_normal(n_per_class) * 0.2
        X.append(np.c_[r * np.sin(t), r * np.cos(t)])
        y.append(np.full(n_per_class, c))
    return np.vstack(X), np.concatenate(y)


def main():
    rng = np.random.default_rng(0)
    print("[1] 各 Op 的梯度檢查（解析梯度 vs 中央差分）")
    ok = all([
        check_op("EWiseAdd", lambda a, b: a + b, (3, 4), (3, 4), rng=rng),
        check_op("EWiseMul", lambda a, b: a * b, (3, 4), (3, 4), rng=rng),
        check_op("EWiseDiv", lambda a, b: a / b, (3, 4), (3, 4), positive=True, rng=rng),
        check_op("PowerScalar(3)", lambda a: a ** 3, (3, 4), rng=rng),
        check_op("Log", lambda a: log(a), (3, 4), positive=True, rng=rng),
        check_op("Exp", lambda a: exp(a), (3, 4), rng=rng),
        check_op("ReLU", lambda a: relu(a), (3, 4), rng=rng),
        check_op("MatMul", lambda a, b: a @ b, (3, 4), (4, 5), rng=rng),
        check_op("Batch MatMul (廣播)", lambda a, b: a @ b, (2, 3, 4), (4, 5), rng=rng),
        check_op("Transpose", lambda a: a.transpose(), (3, 4), rng=rng),
        check_op("Reshape", lambda a: a.reshape((2, 6)) * Tensor(np.arange(12.0).reshape(2, 6), requires_grad=False), (3, 4), rng=rng),
        check_op("Summation(axis=1)", lambda a: a.sum((1,)) ** 2, (3, 4), rng=rng),
        check_op("BroadcastTo (1,4)->(3,4)", lambda a: a.broadcast_to((3, 4)) ** 2, (1, 4), rng=rng),
        check_op("BroadcastTo (4,)->(3,4)", lambda a: a.broadcast_to((3, 4)) ** 2, (4,), rng=rng),
        check_op("LogSumExp(axis=1)", lambda a: logsumexp(a, (1,)) ** 2, (3, 4), rng=rng),
        check_op("多路徑 x*x + exp(x)", lambda a: a * a + exp(a), (3,), rng=rng),
    ])

    print("[2] 擴展計算圖 → 二階導數：d²(x³)/dx² 在 x=3 應為 18（dy/dx = 27）")
    x = Tensor([3.0])
    y = x ** 3
    y.backward()
    dy = x.grad                       # 3x² = 27，本身是計算圖中的 Tensor
    x.grad = None
    dy.backward()
    print(f"  dy/dx = {dy.cached_data[0]:.1f}，d²y/dx² = {x.grad.cached_data[0]:.1f}")
    ok &= np.isclose(x.grad.cached_data[0], 18.0)

    print("[3] 用迷你 Needle 訓練兩層 MLP（螺旋資料，3 類）")
    X, y = make_spiral(rng=rng)
    model = Sequential(Linear(2, 64, rng), ReLUModule(), Linear(64, 3, rng))
    loss_fn = SoftmaxLoss()
    opt = Adam(model.parameters(), lr=0.01)
    for epoch in range(301):
        perm = rng.permutation(len(y))
        for i in range(0, len(y), 50):
            idx = perm[i:i + 50]
            opt.reset_grad()
            loss = loss_fn(model(Tensor(X[idx], requires_grad=False)), y[idx])
            loss.backward()
            opt.step()
        if epoch % 100 == 0:
            logits = model(Tensor(X, requires_grad=False)).cached_data
            acc = (logits.argmax(1) == y).mean()
            print(f"  epoch {epoch:3d}  loss {loss.cached_data:.3f}  訓練準確率 {acc:.1%}")
    ok &= acc > 0.9
    print("✅ 全部通過" if ok else "❌ 有測試失敗")


if __name__ == "__main__":
    main()
