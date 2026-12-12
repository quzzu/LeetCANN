"""NumPy references use wide reductions. INT8 decisions follow the FP32 scaling contract."""
from dataclasses import dataclass
import numpy as np
from .shapes import validate_shape


def reference(i, values, xp=np):
    """Called with NumPy float64 inputs for checking or Torch tensors for the optional benchmark."""
    a, b, c, d = (*values, *([None] * (4-len(values))))
    def sigmoid(x):
        # Both branches of where are evaluated, so keep the exponent nonpositive.
        z = xp.exp(-xp.abs(x))
        return xp.where(x >= 0, 1 / (1 + z), z / (1 + z))
    def gelu(x):
        return 0.5*x*(1+xp.tanh(0.7978845608028654*(x+0.044715*x**3)))
    def softmax(x):
        ex = xp.exp(x - xp.amax(x, -1, keepdims=True)) if xp is np else xp.exp(x - xp.amax(x, -1, keepdim=True))
        return ex / ex.sum(-1)[..., None]
    def relu(x):
        return xp.clip(x, 0, None)
    def softplus(x):
        return relu(x) + xp.log1p(xp.exp(-xp.abs(x)))
    def rms(x):
        return 1 / xp.sqrt((x*x).mean(-1)[..., None] + 1e-6)
    def norm(x):
        mean = x.mean(-1)[..., None]
        centered = x - mean
        inv = 1 / xp.sqrt((centered**2).mean(-1)[..., None] + 1e-5)
        return centered*inv, inv, mean

    if i == 1: return relu(a)**2
    if i == 2: return a*sigmoid(b)
    if i == 3: return a*sigmoid(a)*b
    if i == 4: return gelu(a)*b
    if i == 5: return (a-b)**2
    if i == 6: return np.take_along_axis(a, b, axis=1) if xp is np else xp.gather(a, 1, b.long())
    if i in (7, 48):
        inv = rms(a)
        return a*inv*(b if i == 7 else 1+b), inv
    if i == 8:
        h = a+b
        inv = rms(h)
        return h*inv*c, h, inv
    if i == 9:
        z, inv, mu = norm(a)
        return z*b+c, inv, mu
    if i == 10:
        bound = xp.amax(xp.abs(a), -1)[..., None]
        scale = xp.where(bound == 0, xp.ones_like(bound), bound/127)
        # Quantization is discontinuous. Round the FP32 product, not an ideal double ratio.
        # Keep the scale check in float64, and require bit-exact codes at the FP32 threshold.
        if xp is np:
            multiplier = np.float32(1) / scale.astype(np.float32)
            codes = np.rint(a.astype(np.float32) * multiplier)
        else:
            codes = xp.round(a * (1 / scale))
        return (codes.astype(np.int8) if xp is np else codes.to(xp.int8)), scale
    if i in (11, 12):
        if xp is np: return a @ b
        return (a @ b).float()
    if i == 13: return relu(a)
    if i == 14: return xp.where(a>0, a, a/8)
    if i == 15: return xp.clip(a, 0, 6)
    if i == 16: return xp.clip(a/6 + 0.5, 0, 1)
    if i == 17: return sigmoid(a)
    if i == 18: return a*sigmoid(a)
    if i in (19, 20, 21):
        neg = xp.clip(a, None, 0)
        if i == 19: return relu(a) + xp.expm1(neg)
        if i == 20: return relu(a) + 2*xp.expm1(neg/2)
        return 1.05070098735548*(relu(a) + 1.67326324235438*xp.expm1(neg))
    if i == 22: return softplus(a)
    if i == 23: return a/(1+xp.abs(a))
    if i == 24: return a*xp.tanh(softplus(a))
    if i == 25: return a*sigmoid(1.702*a)
    if i == 26: return gelu(a)
    if i == 27: return a*(1-a)*b
    if i == 28:
        s = sigmoid(a)
        return b*(s+a*s*(1-s))
    if i == 29: return 2*c*(a-b)
    if i == 30:
        x = xp.clip(a, 0.01, 0.99)
        return xp.log(x) - xp.log1p(-x)
    if i == 31: return b/(a*(1-a))
    if i == 32: return a*(1+b)+c
    if i == 33: return xp.abs(a)
    if i == 34: return xp.exp(a)
    if i == 35: return xp.log(a)
    if i == 36: return xp.sqrt(a)
    if i == 37: return a+b
    if i == 38: return a*b
    if i == 39: return a/b
    if i == 40: return xp.maximum(a,b)
    if i == 41: return xp.minimum(a,b)
    if i == 42: return a*0.75+b*0.25
    if i == 43: return a+0.5*b*c
    if i == 44: return a+0.5*b/c
    if i == 45: return xp.sqrt((a*a).sum(-1))
    if i == 46: return softmax(a)
    if i == 47: return a*(b-(a*b).sum(-1)[..., None])
    if i == 49:
        h = a+b
        z, inv, mu = norm(h)
        return z*c+d, h, inv, mu
    if i == 50: return norm(a)[0]*(1+b)+c
    if i == 51: return softmax(0.5*a+b)
    if i == 52:
        z = xp.clip(a, None, 2)
        return z*sigmoid(1.702*z)*(xp.clip(b,-2,2)+1)
    raise ValueError(i)


@dataclass
class Case:
    shape: tuple
    values: list
    packed: np.ndarray
    gold: tuple
    words: int


def shapes(op, extended=False):
    if op["layout"] == "Cube":
        batches = [1] if op["id"] == 11 else [2, 3]
        return [(b,m,k,n) for b in batches for m,k,n in
                ([(32,32,64),(64,96,128),(32,256,64)] + ([(96,64,192)] if extended else []))]
    dims = [(1,1), (2,7), (5,8), (9,63), (17,257), (19,1024)]
    if extended:
        dims += [(3,9), (11,31), (7,32), (10,65), (33,127), (21,256), (16,511), (12,1023)]
    return [(1,r,0,c) for r,c in dims]


def make_case(op, shape, seed=2026):
    validate_shape(op, shape)
    batch, rows, k, cols = shape
    i = op["id"]
    rng = np.random.default_rng([seed, i, *shape])
    def rand(*dims):
        return rng.uniform(-3,3,dims).astype(np.float32)

    if op["layout"] == "Cube":
        values = [rand(batch, rows, k).astype(np.float16), rand(batch, k, cols).astype(np.float16)]
        if batch > 1:
            values[0][0] = 0
        packed = np.concatenate([x.ravel() for x in values])
    else:
        values = [rand(rows, cols) if j < op["inputs"]-op["shared"] else rand(cols)
                  for j in range(op["inputs"])]
        a = values[0]
        edge = [-3,-1,0,0.125,0.5,1,2,3,6,7]
        ne = min(cols, len(edge))
        a[0,:ne] = edge[:ne]
        if rows>=3: a[1] = 0
        if rows>=5: a[2] = 1.25
        if i == 6:
            idx = rng.integers(0, cols, a.shape, dtype=np.int32)
            idx[0] = np.arange(cols)[::-1]
            if rows>1: idx[1] = cols-1
            values[1] = idx
        if i == 8 and rows>=3: values[1][1] = -a[1]
        if i == 10:
            # Include exact ties and zeros, plus non-power-of-two scales in the random rows.
            qedge = [127,-127,0.5,-0.5,1.5,-1.5,2.5,-2.5]
            a[0,:min(8,cols)] = qedge[:min(8,cols)]
        if i == 27: values[0] = 1/(1+np.exp(-a))
        if i == 30 and rows>1: a[-1] = np.linspace(0.01,0.99,cols)
        if i == 31: values[0] = rng.uniform(0.05,0.95,a.shape).astype(np.float32)
        if i == 35: values[0] = np.abs(a)+0.125
        if i == 36: values[0] = np.abs(a)
        if i in (39,44): values[-1] = np.abs(values[-1])+0.125
        if i in (46,51): a[0] += 100
        if i == 47:
            p = np.exp(a-a.max(-1, keepdims=True))
            values[0] = p/p.sum(-1,keepdims=True)
        if i == 51:
            mask = rng.random(a.shape) < 0.35
            mask[:,0] = False
            if cols>1: mask[:,-1] = True
            values[1] = np.where(mask,-np.inf,0.0).astype(np.float32)
        if op["layout"] == "Gate":
            packed = np.concatenate(values, axis=1).ravel()
        elif i == 6:
            offsets = (values[1].astype(np.uint32)*4).view(np.float32)
            packed = np.concatenate([a.ravel(), offsets.ravel()])
        else:
            packed = np.concatenate([x.ravel() for x in values])

    wide = [x if x.dtype.kind in "iu" else x.astype(np.float64) for x in values]
    ref = reference(i, wide)
    gold = ref if isinstance(ref,tuple) else (ref,)
    # Quant uses one byte per code but reserves N float slots before the scale plane.
    return Case(shape, values, packed, gold, sum(x.size for x in gold))
