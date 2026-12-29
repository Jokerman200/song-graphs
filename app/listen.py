"""python listen.py song.mp3 out.json [start second or -1] [bars]: finds the speed, picks the strongest bars, splits the song into voice, bass, drums and the rest, and writes down the notes. Runs in its own Python (songgraphs-listen), on the processor, with 4 threads."""
import sys, os, json, subprocess, time
os.environ.setdefault("OMP_NUM_THREADS", "4"); os.environ["CUDA_VISIBLE_DEVICES"] = "-1"; os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"; os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
import numpy as np
from scipy.signal import butter, sosfiltfilt, resample_poly, stft
SR = 44100; say = lambda f, t: print(f"@{f:.2f} {t}", flush=True); path, out = sys.argv[1:3]; START = float(sys.argv[3]) if len(sys.argv) > 3 else -1; BARS = int(sys.argv[4]) if len(sys.argv) > 4 else 0; WANT = float(sys.argv[5]) if len(sys.argv) > 5 else 0; WHOLE = "whole" in sys.argv[6:]
hide = dict(creationflags=0x08000000) if os.name == "nt" else {}
say(.02, "Opening the song"); raw = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-i", path, "-vn", "-t", "600", "-f", "f32le", "-ac", "2", "-ar", str(SR), "-"], capture_output=True, **hide)
x = np.frombuffer(raw.stdout, np.float32).reshape(-1, 2)
if len(x) < SR*4: sys.exit("This file has less than 4 seconds of sound in it, or it can't be read.")

HOP = 256; FPS = 22050/HOP
def flux(y, lo, hi):
    """how suddenly the sound between lo and hi Hz starts, 86 times a second"""
    f, t, Z = stft(y, 22050, nperseg=1024, noverlap=1024-HOP, boundary="zeros"); M = np.log1p(200*np.abs(Z[(f >= lo) & (f < hi)])); d = np.maximum(0, M[:, 1:]-M[:, :-1]).mean(0); d = np.concatenate([[0], d]); return np.maximum(0, d-np.convolve(d, np.ones(43)/43, "same"))
say(.08, "Finding the speed"); m = resample_poly(x.mean(1), 1, 2).astype(np.float32); E = flux(m, 30, 10000); K = flux(m, 30, 130); T = np.arange(len(E))/FPS
def find_speed():
    a, b = (0, len(E)) if len(E) < 100*FPS else (int(len(E)/2-50*FPS), int(len(E)/2+50*FPS)); e = E[a:b]/(E[a:b].max()+1e-9)+.7*K[a:b]/(K[a:b].max()+1e-9); t = T[a:b]; F = lambda bpm: abs((e*np.exp(-2j*np.pi*t*bpm/60)).sum())
    score = lambda bpm: (F(bpm)+.6*F(2*bpm)+.35*F(4*bpm))*np.exp(-.5*(np.log2(bpm/122)/.55)**2)
    g = np.arange(68, 182, .1); v = [score(q) for q in g]; c = g[int(np.argmax(v))]; fine = np.arange(c-.12, c+.12, .005); c = fine[int(np.argmax([F(q)+F(2*q)+F(4*q) for q in fine]))]
    return round(c) if abs(c-round(c)) < .06 else c
bpm = float(find_speed()); beat = 60/bpm; e = E/E.max()+K/(K.max()+1e-9); ph = np.linspace(0, beat, 96, endpoint=False); nb = int((T[-1]-beat)/beat); at = lambda s, k: np.interp(k, T, s)
off = ph[int(np.argmax([at(e, p+np.arange(nb)*beat).sum() for p in ph]))]
# which beat is the first of the bar: chords usually change there, and the bass is strongest
f, t, Z = stft(m, 22050, nperseg=4096, noverlap=4096-1024); f = f[1:]; C = np.zeros((12, Z.shape[1])); z = (f > 60) & (f < 2000); np.add.at(C, np.round(12*np.log2(f[z]/440)).astype(int) % 12, np.abs(Z[1:][z])**.7); beats = off+np.arange(nb)*beat
cb = np.stack([C[:, max(0, int((q)*22050/1024)):int((q+beat)*22050/1024)+1].mean(1) for q in beats]); cb /= np.linalg.norm(cb, axis=1, keepdims=True)+1e-9; nov = np.r_[0, 1-(cb[1:]*cb[:-1]).sum(1)]
d = [np.mean(nov[k::4])/(nov.mean()+1e-9)+.35*np.mean(at(K, beats[k::4]))/(np.mean(at(K, beats))+1e-9) for k in range(4)]; first = int(np.argmax(d)); bars = beats[first::4]; bar = 4*beat
# how long is the loop? the shortest stretch after which the song's notes come round again
z = cb-cb.mean(0); z /= np.linalg.norm(z, axis=1, keepdims=True)+1e-9; again = {b: float((z[:-4*b]*z[4*b:]).sum(1).mean()) for b in (2, 4, 8, 16) if len(z) > 8*b}
if not BARS and WANT: BARS = min((2, 4, 8, 16), key=lambda b: abs(np.log((5+(2 if b*bar < 9 else 1))*b*bar/WANT)))
if not BARS: fit = {b: v for b, v in again.items() if 5 < b*bar < 33}; BARS = next((b for b in sorted(fit) if fit[b] >= .88*max(fit.values())), 4 if 4*bar < 10.8 else 2)
dur = len(x)/SR; ok = [b for b in bars if b+BARS*bar <= dur+.3] or [bars[0] if len(bars) else 0.]
if len(ok) == 1 and dur < BARS*bar: BARS = max(1, int(dur/bar))
if START >= 0: a = min(ok, key=lambda b: abs(b-START))
else: lev = [np.sqrt((x[int(b*SR):int((b+BARS*bar)*SR)]**2).mean()) for b in ok]; top = max(lev); a = next(b for b, l in zip(ok, lev) if l >= top*.93)
say(.15, "Splitting it into voice, bass, drums and the rest"); import subprocess
pad = bar+.4; i0 = max(0, int((a-pad)*SR)); i0 = 0 if WHOLE else i0; x = x[:480*SR] if WHOLE else x; w = x[i0:len(x) if WHOLE else int((a+BARS*bar+pad)*SR)].T.astype(np.float32).copy(); mu, sd = float(w.mean()), float(w.std())+1e-8; w = (w-mu)/sd; SOURCES = ["drums", "bass", "other", "vocals"]
def on_card():
    """on the graphics card, about ten times faster, if there is one and it is free soon"""
    P = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "runtime", "gpu", "Scripts", "python.exe")
    if os.environ.get("SONGGRAPHS_CARD") == "off" or not all(map(os.path.exists, (P,))): return None
    fi, fo = out+".in.npy", out+".st.npy"; np.save(fi, w)
    try:
        p = subprocess.Popen([P, os.path.join(os.path.dirname(os.path.abspath(__file__)), "split.py"), fi, fo], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL, text=True, creationflags=0x08000000, env={k: v for k, v in os.environ.items() if k != "CUDA_VISIBLE_DEVICES"})      # this program hides the card from itself; the splitter must see it
        for l in p.stdout:
            if l.startswith("waiting"): say(.15, "Waiting for the graphics card")
            elif l.startswith("go"): say(.2, "Splitting it into voice, bass, drums and the rest, on the graphics card")
            elif l.startswith("card seconds"): print(l.strip(), flush=True)
        return np.load(fo) if p.wait() == 0 else None
    except (OSError, ValueError): return None
    finally: [os.path.exists(f) and os.remove(f) for f in (fi, fo)]
st = on_card()
if st is None:                                                                       # the same thing on the processor: slower, same result
    say(.2, "Splitting it into voice, bass, drums and the rest"); import torch, logging; torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"])); logging.disable(logging.WARNING)
    from demucs.pretrained import get_model; from demucs.apply import apply_model
    if os.path.isdir(os.path.expanduser("~/.cache/huggingface/hub/models--adefossez--HTDemucs")): os.environ["HF_HUB_OFFLINE"] = "1"       # the first run downloads the model
    model = get_model("htdemucs"); model.eval(); SOURCES = list(model.sources)
    with torch.no_grad(): st = apply_model(model, torch.from_numpy(w)[None], shifts=0, split=True, overlap=.2, device="cpu")[0].numpy()
st = st*sd+mu
stem = {n: st[i].mean(0) for i, n in enumerate(SOURCES)}; t0 = i0/SR; lvl = {n: float(np.sqrt((v**2).mean())) for n, v in stem.items()}

# the beat again, now from the drums alone (the kick), and the first beat of the bar from the claps and from where the chords change
low = lambda y: resample_poly(y, 1, 2).astype(np.float32); D = low(stem["drums"]); kd = flux(D, 30, 120); sd_ = flux(D, 1200, 5000); tn = low(stem["other"]+stem["bass"]); TT = np.arange(len(kd))/FPS; end = TT[-1]
if lvl["drums"] > .06*max(lvl.values()):
    P = np.linspace(0, beat, 96, endpoint=False); g = lambda s, p: np.interp(np.arange(p, end-.05, beat), TT, s/(np.percentile(s, 99.5)+1e-9)).mean(); off2 = P[int(np.argmax([g(kd, p)+.5*g(sd_, p) for p in P]))]
else: off2 = (a-t0) % beat
f, t, Z = stft(tn, 22050, nperseg=4096, noverlap=3072); f = f[1:]; C = np.zeros((12, Z.shape[1])); z = (f > 60) & (f < 2000); np.add.at(C, np.round(12*np.log2(f[z]/440)).astype(int) % 12, np.abs(Z[1:][z])**.7); q = np.arange(off2, end-beat*.9, beat)
cb = np.stack([C[:, int(b*22050/1024):int((b+beat)*22050/1024)+1].mean(1) for b in q]); cb /= np.linalg.norm(cb, axis=1, keepdims=True)+1e-9; nov = np.r_[0, 1-(cb[1:]*cb[:-1]).sum(1)]; back = np.interp(q, TT, sd_/(np.percentile(sd_, 99.5)+1e-9))
d = [nov[k::4].mean()/(nov.mean()+1e-9)+(.8*(back[(k+1) % 2::2].mean()-back[k % 2::2].mean()) if lvl["drums"] > .06*max(lvl.values()) else 0) for k in range(4)]; k = int(np.argmax(d)); cand = [b for b in q[k::4] if b+BARS*bar <= end+.35] or [off2]; a = t0+min(cand, key=lambda b: abs(b+t0-a))
say(.7, "Writing down the notes"); import onnxruntime as ort, importlib.util
so = ort.SessionOptions(); so.intra_op_num_threads = min(8, int(os.environ.get("OMP_NUM_THREADS", 4))); net = ort.InferenceSession(os.path.join(os.path.dirname(importlib.util.find_spec("basic_pitch").origin), "saved_models", "icassp_2022", "nmp.onnx"), so, providers=["CPUExecutionProvider"]); names = [o.name for o in net.get_outputs()]; inp = net.get_inputs()[0].name
def notes(y, on=.5, hold=.3, lo=21, hi=108, shortest=.06):
    """notes as (start second, length, MIDI number, strength)"""
    y = resample_poly(y, 1, 2).astype(np.float32); y = y/(np.abs(y).max()+1e-9)*.9; W, step = 43844, 43844-7680; y = np.r_[np.zeros(3840, np.float32), y, np.zeros(W, np.float32)]; n = (len(y)-W)//step+1; NF = int(len(y)/HOP)+200; N = np.zeros((NF, 88)); O = np.zeros((NF, 88))
    for k in range(n):
        r = dict(zip(names, net.run(None, {inp: y[k*step:k*step+W][None, :, None]}))); g = lambda s: next(v for q, v in r.items() if q.endswith(s))[0]; A, B = g(":1"), g(":2"); j = np.arange(15, 157); fr = np.round((k*step+j*HOP-3840)/HOP).astype(int); q = fr >= 0; N[fr[q]] = np.maximum(N[fr[q]], A[j[q]]); O[fr[q]] = np.maximum(O[fr[q]], B[j[q]])
    res = []
    for p in range(lo-21, hi-20):
        o = O[:, p]; pk = [i for i in range(1, NF-1) if o[i] >= on and o[i] >= o[i-1] and o[i] > o[i+1]]
        for u, i in enumerate(pk):
            e = i+1; miss = 0; lim = pk[u+1] if u+1 < len(pk) else NF-1
            while e < lim and miss < 8: miss = miss+1 if N[e, p] < hold else 0; e += 1
            e -= miss
            if (e-i)/FPS >= shortest: res.append((i/FPS, (e-i)/FPS, p+21, float(N[i:e, p].mean()*.5+o[i]*.5)))
    return sorted(res)
def grid(v, a=None, B=None, whole=False):
    """notes in sixteenths from the start of a stretch. In a whole song a note that began just before the stretch still counts"""
    a = globals()["a"] if a is None else a; B = BARS if B is None else B; o = []
    for s, l, p, q in v:
        s = s+t0-a
        if whole and s < 0 and s+l > .15: l += s; s = 0.
        if -.3*beat <= s < B*bar-.12*beat: o.append([round(s/beat*4, 2), round(l/beat*4, 2), int(p), round(q, 2)])
    return o
def hits(lo, hi, th, a=None, B=None):
    a = globals()["a"] if a is None else a; B = BARS if B is None else B
    y = stem["drums"]; y = resample_poly(y, 1, 2); s = flux(y, lo, hi); s = s/(np.percentile(s, 99.7)+1e-9); return [[round((i/FPS+t0-a)/beat*4, 2), round(float(min(1, s[i])), 2)] for i in range(2, len(s)-2) if s[i] > th and s[i] == s[i-2:i+3].max() and -.3*beat <= i/FPS+t0-a < B*bar-.12*beat]
nv, no, nb_ = notes(stem["vocals"], .45, .3, 40, 96), notes(stem["other"], .5, .3, 36, 100), notes(stem["bass"], .4, .3, 24, 64)
R = dict(bpm=bpm, bars=BARS, start=round(float(a), 2), length=round(dur, 1), level=lvl, voice=grid(nv), other=grid(no), bass=grid(nb_), kick=hits(30, 110, .35), snare=hits(1200, 5000, .45), hat=hits(7500, 11000, .3))
if WHOLE:                                                                        # the same for every stretch of eight bars, from the first second to the last
    say(.85, "Writing down the whole song"); PB = 8 if 8*bar < 20 else 4; q = a % (PB*bar); q = q-PB*bar if q > .3 else q; full_end = len(x)/SR; P_ = []
    while q < full_end-1: P_.append(dict(start=round(float(q), 4), bpm=bpm, bars=PB, level=lvl, voice=grid(nv, q, PB, True), other=grid(no, q, PB, True), bass=grid(nb_, q, PB, True), **{n: hits(*z, q, PB) for n, z in (("kick", (30, 110, .35)), ("snare", (1200, 5000, .45)), ("hat", (7500, 11000, .3)))})); q += PB*bar
    R["whole"] = dict(page=PB*bar, pages=P_, length=round(full_end, 2)); np.savez(out+".whole.npz", **{n: np.clip(st[i].T*16000, -32767, 32767).astype(np.int16) for i, n in enumerate(SOURCES)})
# the recording itself, cut from just before the first beat. The loop length is tuned so that its end runs into its start
o1 = x[int(a*SR):].mean(1); L0 = int(round(BARS*bar*SR)); w1 = int(min(beat, 1.)*SR); r1 = o1[:w1]; best = (-9, L0)
if len(o1) > L0+w1+1500:
    for k in range(-1200, 1201, 2): z = o1[L0+k:L0+k+w1]; best = max(best, (float((r1*z).sum()/np.sqrt((r1**2).sum()*(z**2).sum()+1e-12)), L0+k))
page = (best[1] if best[0] > .6 else L0)/SR; c0 = max(0, int((a-.010)*SR)); n1 = int((page+1.6)*SR); cut = lambda y, o: np.pad(y[o:o+n1], ((0, max(0, n1-len(y[o:o+n1]))), (0, 0))).astype(np.float32)
full = {n: st[i].T for i, n in enumerate(SOURCES)}; j0 = c0-i0; np.savez(out+".npz", page=page, orig=cut(x, c0), **{n: cut(v, max(0, j0)) for n, v in full.items()}); R["loop_match"] = round(best[0], 3); R["again"] = {k: round(v, 2) for k, v in again.items()}
json.dump(R, open(out, "w")); say(1, "Done")
