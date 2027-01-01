# Trains a feedforward network on handwritten digits and puts it into digits.html.   python train.py
# Needs mnist/mnist.npz: 70,000 digits, 28 x 28 pixels, from https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz
import json, os, re
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SIDE, HIDDEN = 28, 256


def forward(w, X):
    h = np.maximum(0, X @ w[0] + w[1])                      # hidden layer: 784 pixels in, 256 neurons
    z = h @ w[2] + w[3]                                     # one score for each digit
    p = np.exp(z - z.max(1, keepdims=True))
    return h, p / p.sum(1, keepdims=True)                   # scores turned into chances that add up to 1


def gradients(w, X, y, decay):
    h, p = forward(w, X)
    e = p.copy()
    e[np.arange(len(y)), y] -= 1                            # how wrong each chance was
    e /= len(y)
    back = (e @ w[2].T) * (h > 0)                           # the error handed back to the hidden layer
    return [X.T @ back + decay * w[0], back.sum(0), h.T @ e + decay * w[2], e.sum(0)]


def wobble(X, rng):  # a batch of digits, all turned, stretched, slanted and shifted a little
    a, mid = rng.normal(0, .15), (SIDE - 1) / 2
    m = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) @ np.array([[rng.uniform(.9, 1.15), 0], [rng.normal(0, .15), rng.uniform(.85, 1.25)]])
    at = m @ (np.indices((SIDE, SIDE)).reshape(2, -1) - mid + rng.normal(0, 1, (2, 1))) + mid   # where each new pixel comes from
    low, out = np.floor(at).astype(int), np.zeros_like(X)
    for corner in ((0, 0), (0, 1), (1, 0), (1, 1)):         # mix the four pixels around that spot
        k = low + np.array(corner)[:, None]
        share = (1 - np.abs(at - k)).prod(0) * ((k >= 0) & (k < SIDE)).all(0)
        k = np.clip(k, 0, SIDE - 1)
        out += X[:, k[0] * SIDE + k[1]] * share.astype(np.float32)
    return out


def train(X, y, rng, vary=True, rounds=20, batch=100, rate=.004, decay=1e-5):
    w = [rng.normal(0, (2 / X.shape[1]) ** .5, (X.shape[1], HIDDEN)), np.zeros(HIDDEN), rng.normal(0, HIDDEN ** -.5, (HIDDEN, 10)), np.zeros(10)]
    w = [x.astype(np.float32) for x in w]
    m, v, t, end = [0 * x for x in w], [0 * x for x in w], 0, rounds * (len(X) // batch)
    for _ in range(rounds):
        order = rng.permutation(len(X))
        for a in range(0, len(X) - batch + 1, batch):
            b, now = order[a:a + batch], rate * (1 - t / end)
            t += 1
            for i, g in enumerate(gradients(w, wobble(X[b], rng) if vary else X[b], y[b], decay)):  # Adam: gradient steps with a memory
                m[i] = .9 * m[i] + .1 * g
                v[i] = .999 * v[i] + .001 * g ** 2
                w[i] = w[i] - now * (m[i] / (1 - .9 ** t)) / (np.sqrt(v[i] / (1 - .999 ** t)) + 1e-8)
    return w


def load():
    d = np.load(os.path.join(HERE, "mnist", "mnist.npz"))
    flat = lambda x: (x.reshape(len(x), -1) / 255).astype(np.float32)
    return flat(d["x_train"]), d["y_train"].astype(int), flat(d["x_test"]), d["y_test"].astype(int)


if __name__ == "__main__":
    X, y, Xt, yt = load()                                   # 60,000 to learn from, 10,000 that are never trained on
    w = [np.round(x.astype(float), 3) for x in train(X, y, np.random.default_rng(0))]
    print(f"right on {(forward(w, Xt)[1].argmax(1) == yt).mean():.1%} of {len(yt)} digits it has never seen")
    page = os.path.join(HERE, "digits.html")
    html, found = re.subn(r"(?m)^const W = .*$", "const W = " + json.dumps([x.tolist() for x in w], separators=(",", ":")), open(page, encoding="utf8").read())
    assert found == 1, "digits.html has lost its 'const W = ' line"
    open(page, "w", encoding="utf8", newline="\n").write(html)
