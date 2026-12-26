"""Python side of the v2 engine: turns ordinary float32 weights into the storage forms of engine2.c. No retraining, no change to the network."""
import ctypes as C, numpy as np, subprocess, os, mmap
from scipy.fft import dct
HERE = os.path.dirname(os.path.abspath(__file__)); SO = "/home/user/.cache/eng2.so"
F, I32, I8, I16 = C.POINTER(C.c_float), C.POINTER(C.c_int32), C.POINTER(C.c_int8), C.POINTER(C.c_int16)
class Layer(C.Structure):
    _fields_ = [(k, C.c_int) for k in "kind d n G c0 S ch r".split()]+[("ed", C.c_int*12), ("b", F), ("Wc", F), ("Q", I8), ("R", I16)]+[(k, F) for k in "s E F bu H Tl cm wn sl mu D mix".split()]+[("perm", I32)]+[(k, F) for k in "Pt Pm m A be".split()]+[("mm", C.c_double), ("W", F)]
class CNet(C.Structure): _fields_ = [("K", C.c_int), ("L", Layer*8)]
def build():
    if not os.path.exists(SO) or os.path.getmtime(SO) < os.path.getmtime(f"{HERE}/engine2.c"): subprocess.check_call(["gcc", "-O3", "-march=native", "-shared", "-fPIC", f"{HERE}/engine2.c", "-o", SO, "-lm"])
    L = C.CDLL(SO); L.run.restype = L.run_dense.restype = C.c_double; assert L.layer_size() == C.sizeof(Layer); return L
def al(a, t):                                                        # aligned copy on large memory pages (used for the baseline too)
    a = np.ascontiguousarray(a, t); n = a.nbytes+128
    if n < 2**20: b = np.zeros(n, np.uint8)
    else: m = mmap.mmap(-1, n+2**21); m.madvise(14); b = np.frombuffer(m, np.uint8); b = b[-b.ctypes.data % 2**21:]
    o = -b.ctypes.data % 64; v = b[o:o+a.nbytes].view(t).reshape(a.shape); v[...] = a; return v
U = 2.0**-24
class Net:
    """spec: one letter per hidden layer: Z, P, D, D16 (with a 16-direction pre-check), C. Weights are float32 arrays [(W, b), ...], the last one being the output layer."""
    def __init__(s, Ws, spec, refs=None, img=None, c0=64, dense=False):
        s.keep = []; s.c = CNet(); s.c.K = len(Ws); s.bytes = 0; s.lib = build(); s.spec = spec
        for l, (W, b) in enumerate(Ws):
            q = s.c.L[l]; q.n, q.d = W.shape; k = "O" if dense or l == len(Ws)-1 else spec[l]; q.kind = ord(k[0]); W64 = W.astype(np.float64); s.put(q, "b", b, np.float32)
            if k == "O" or dense: s.put(q, "W", W, np.float32)
            if dense or k == "O": continue
            n, d = W.shape; assert n % 64 == 0 and max(n, d) <= 4096, 'hidden widths must be multiples of 64 and at most 4096'
            if k == "Z": s.put(q, "Wc", W.T, np.float32)
            elif k[0] in "PD":
                sc = np.abs(W64).max(1)/127; sc = np.where(sc > 0, sc, 1).astype(np.float32); t = W64/sc[:, None].astype(np.float64); Q = np.clip(np.rint(t), -127, 127); R = np.clip(np.rint((t-Q)*65536), -32768, 32767)
                w = np.linalg.norm(Q+R/65536, axis=1)*sc; E = sc*np.linalg.norm(R, axis=1)/65536; s.w_used = (Q+R/65536)*sc[:, None].astype(np.float64)
                s.put(q, "E", (E+16*U*w)*(1+1e-6), np.float32); s.put(q, "bu", b+np.abs(b)*16*U, np.float32); s.put(q, "R", np.concatenate([R.ravel(), np.zeros(64)]), np.int16)
                if k == "P": assert d % 4 == 0; s.put(q, "s", sc/np.float32(255), np.float32); s.put(q, "Q", Q.reshape(n//16, 16, d//4, 4).transpose(0, 2, 1, 3), np.int8)
                else:
                    s.put(q, "s", sc, np.float32); s.put(q, "Q", np.concatenate([Q.ravel(), np.zeros(64)]), np.int8); s.put(q, "F", sc*np.linalg.norm(Q, axis=1)*(1+1e-6), np.float32); r = int(k[1:] or 0); q.r = r
                    if r:
                        X = refs[l].astype(np.float64); m = X.mean(0); P = np.linalg.eigh((X-m).T@(X-m)/len(X)+1e-9*np.eye(d))[1][:, -r:][:, ::-1].T; A = W64@P.T; nw = np.linalg.norm(W64, axis=1); rw = np.sqrt(np.maximum(nw**2-(A**2).sum(1), 0)); nv = (r+15)//16*16; Pt = np.zeros((d, nv)); Pt[:, :r] = P.T; eps = 3e-6*nw+1e-6*np.abs(b)
                        s.put(q, "Pt", Pt, np.float32); s.put(q, "Pm", P@m, np.float32); s.put(q, "m", m, np.float32); s.put(q, "A", np.concatenate([A, (rw*(1+1e-6)+eps)[:, None]], 1).T, np.float32); s.put(q, "be", W64@m+b+eps, np.float32); q.mm = float(m@m)
            elif k == "C":
                S, ch = img; D1 = dct(np.eye(S), norm="ortho", axis=0); M = np.eye(1) if ch == 1 else np.array([[1, 1, 1], [1, 0, -1], [.5, -1, .5]])/np.sqrt(np.array([[3], [2], [1.5]])); T = np.kron(M, np.kron(D1, D1))
                Y = refs[l].astype(np.float64)@T.T; mu = Y.mean(0); o = np.argsort(-((Y-mu)**2).mean(0)); A = (W64@T.T)[:, o]; mu = mu[o]; ed = [0, c0]
                while ed[-1] < d: ed.append(min(d, 2*ed[-1]) if d-2*ed[-1] >= ed[-1] else d)
                G = len(ed)-1; q.G, q.c0, q.S, q.ch = G, c0, S, ch; q.ed[:len(ed)] = ed; nw = np.linalg.norm(A, axis=1)
                s.put(q, "H", A[:, :c0].reshape(n//64, 64, c0).transpose(0, 2, 1), np.float32); s.put(q, "Tl", A[:, c0:], np.float32); s.put(q, "wn", np.stack([np.linalg.norm(A[:, ed[g]:ed[g+1]], axis=1)*(1+1e-5) for g in range(G)]), np.float32)
                s.put(q, "cm", np.stack([A[:, ed[g+1]:]@mu[ed[g+1]:] for g in range(G)]), np.float32); s.put(q, "sl", nw*2e-4, np.float32); s.put(q, "mu", mu, np.float32); assert (S, ch) == (32, 3); s.put(q, "D", np.concatenate([D1[0::2, :16].T, D1[1::2, :16].T]), np.float32); s.put(q, "mix", M, np.float32)
                pos = np.empty(32, int); pos[0::2] = np.arange(16); pos[1::2] = 16+np.arange(16); s.put(q, "perm", (o//1024)*1024+pos[o//32 % 32]*32+pos[o % 32], np.int32)
    def put(s, q, name, a, t): a = al(a, t); s.keep.append(a); s.bytes += a.nbytes; setattr(q, name, a.ctypes.data_as(dict(Layer._fields_)[name]))
    def run(s, X, B=None, bs=1, reps=5, dense=False):
        X = np.ascontiguousarray(X, np.float32); O = np.zeros((len(X), s.c.L[s.c.K-1].n), np.float32); p = lambda a: a.ctypes.data_as(C.c_void_p); st = (C.c_longlong*2)()
        t = s.lib.run_dense(C.byref(s.c), p(X), len(X), p(O), reps) if dense else s.lib.run(C.byref(s.c), p(X), None if B is None else p(B), len(X), p(O), bs, reps, st); s.lib.layer_time.restype = C.c_double; s.stat = list(st); s.pt = round(s.lib.layer_time(-1)/len(X), 1); s.lt = [round(s.lib.layer_time(l)/len(X), 1) for l in range(s.c.K-1)]; return t, O
def truth(Ws, X64):
    x = X64
    for i, (W, b) in enumerate(Ws): h = x@W.astype(np.float64).T+b.astype(np.float64); x = np.maximum(h, 0) if i < len(Ws)-1 else h
    return x
