"""Download Quick, Draw! doodles (partial range requests) and train a small MLP in numpy.
Exports weights + a few sample doodles to web/model.json."""
import json, os, struct, urllib.request, urllib.parse, base64
import numpy as np

CLASSES = ["cat", "pizza", "skull", "house", "tree", "fish", "star", "smiley face", "ice cream", "lightning"]
N_PER = 12000
H1, H2 = 96, 48
DATA = os.path.join(os.path.dirname(__file__), "data")
os.makedirs(DATA, exist_ok=True)


def fetch(name):
    path = os.path.join(DATA, name.replace(" ", "_") + ".npy.part")
    if not os.path.exists(path):
        url = "https://storage.googleapis.com/quickdraw_dataset/full/numpy_bitmap/" + urllib.parse.quote(name) + ".npy"
        want = 256 + N_PER * 784
        req = urllib.request.Request(url, headers={"Range": f"bytes=0-{want-1}"})
        with urllib.request.urlopen(req) as r:
            open(path, "wb").write(r.read())
    raw = open(path, "rb").read()
    assert raw[:6] == b"\x93NUMPY"
    hlen = struct.unpack("<H", raw[8:10])[0]
    off = 10 + hlen
    n = (len(raw) - off) // 784
    return np.frombuffer(raw[off:off + n * 784], dtype=np.uint8).reshape(n, 784)[:N_PER]


X, Y = [], []
for i, c in enumerate(CLASSES):
    a = fetch(c); print(c, a.shape, flush=True)
    X.append(a); Y.append(np.full(len(a), i))
X = np.concatenate(X).astype(np.float32) / 255.0
Y = np.concatenate(Y)
rng = np.random.default_rng(0)
p = rng.permutation(len(X)); X, Y = X[p], Y[p]
nt = len(X) - 3000
Xtr, Ytr, Xte, Yte = X[:nt], Y[:nt], X[nt:], Y[nt:]


def shift_aug(xb):
    imgs = xb.reshape(-1, 28, 28)
    out = np.zeros_like(imgs)
    for k in range(len(imgs)):
        dx, dy = rng.integers(-2, 3, 2)
        out[k] = np.roll(np.roll(imgs[k], dy, 0), dx, 1)
    return out.reshape(-1, 784)


def init(i, o):
    return (rng.standard_normal((i, o)) * np.sqrt(2 / i)).astype(np.float32), np.zeros(o, np.float32)

W1, b1 = init(784, H1); W2, b2 = init(H1, H2); W3, b3 = init(H2, len(CLASSES))
params = [W1, b1, W2, b2, W3, b3]
m = [np.zeros_like(q) for q in params]; v = [np.zeros_like(q) for q in params]
lr, t = 1e-3, 0


def forward(x):
    z1 = x @ W1 + b1; a1 = np.maximum(z1, 0)
    z2 = a1 @ W2 + b2; a2 = np.maximum(z2, 0)
    z3 = a2 @ W3 + b3
    return a1, a2, z3

for ep in range(8):
    p = rng.permutation(nt)
    for s in range(0, nt, 128):
        idx = p[s:s + 128]; x = shift_aug(Xtr[idx]); y = Ytr[idx]
        a1, a2, z3 = forward(x)
        e = np.exp(z3 - z3.max(1, keepdims=True)); pr = e / e.sum(1, keepdims=True)
        d3 = pr; d3[np.arange(len(y)), y] -= 1; d3 /= len(y)
        g = [None] * 6
        g[4] = a2.T @ d3; g[5] = d3.sum(0)
        d2 = (d3 @ W3.T) * (a2 > 0)
        g[2] = a1.T @ d2; g[3] = d2.sum(0)
        d1 = (d2 @ W2.T) * (a1 > 0)
        g[0] = x.T @ d1; g[1] = d1.sum(0)
        t += 1
        for k in range(6):
            g[k] += 1e-5 * params[k]
            m[k] = 0.9 * m[k] + 0.1 * g[k]; v[k] = 0.999 * v[k] + 0.001 * g[k] ** 2
            params[k] -= lr * (m[k] / (1 - 0.9 ** t)) / (np.sqrt(v[k] / (1 - 0.999 ** t)) + 1e-8)
    acc = (forward(Xte)[2].argmax(1) == Yte).mean()
    print(f"epoch {ep+1} test acc {acc:.3f}", flush=True)
    if ep == 5: lr = 3e-4

# sample doodles for learning mode (from test set)
samples = []
for c in range(len(CLASSES)):
    ids = np.where(Yte == c)[0][:60]
    for i in ids:
        samples.append((int(c), base64.b64encode((Xte[i] * 255).astype(np.uint8).tobytes()).decode()))

# bbox stats so the browser preprocessing matches
ink = (Xtr[:2000].reshape(-1, 28, 28) > 0.2)
rows = [np.where(im.any(1))[0] for im in ink]; cols = [np.where(im.any(0))[0] for im in ink]
print("avg bbox h", np.mean([r[-1] - r[0] for r in rows if len(r)]), "w", np.mean([c[-1] - c[0] for c in cols if len(c)]),
      "min row", np.mean([r[0] for r in rows if len(r)]), "min col", np.mean([c[0] for c in cols if len(c)]))
print("mean ink", Xtr.mean())

r = lambda a: np.round(a, 4).tolist()
json.dump({"classes": CLASSES, "acc": float(acc), "W1": r(W1), "b1": r(b1), "W2": r(W2), "b2": r(b2), "W3": r(W3), "b3": r(b3),
           "samples": samples}, open(os.path.join(os.path.dirname(__file__), "web", "model.json"), "w"))
print("saved")
