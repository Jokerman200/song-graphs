"""Song in, video out. Every part is one equation: P = the pitch it moves along, W = the wave itself. The sound plays W at full speed; the picture draws P + W slowed down SLOW times.
song = dict(title, bpm, bars, hook=[a, b], layers=[dict(role, name, notes=[(sixteenth, length, MIDI number, loudness 0..1)])])"""
import os, io, math, time, subprocess, threading, power
import numpy as np, cv2, soundfile as sf
from scipy.signal import butter, sosfilt
import sound as S
SR = S.SR; W, H, FPS = 1080, 1920, 60; TAU = 2*np.pi
ORDER = ["pluck", "arp", "pad", "bass", "hat", "kick", "lead"]
NAME = dict(arp="second tune", pluck="melody", pad="chords", bass="bass", hat="hats and claps", kick="kick", lead="lead")
COL = dict(arp="#ff8ad8", pluck="#ffd166", pad="#b79bff", bass="#4cc9f0", hat="#7ee6a1", kick="#ff5f6d", lead="#ff9f43")
EQ = dict(
 arp=r"y = p + 2.2\,e^{-4u}\,\sin\left(\omega u + 3\,e^{-6u}\,\sin\left(\frac{7}{2}\,\omega u\right) + e^{-9u}\,\sin 11\omega u\right)",
 pluck=r"y = p + 1.6\,\sum_{n=1}^{14}n^{-1.2}\,e^{-(2.5+0.9n)u}\,\sin\left(n\,\omega u\,\sqrt{1+\frac{n^2}{2500}}\right)",
 pad=r"y = q+(p-q)(1-e^{-9u}) + \frac{1}{6}\,\sum_{k=-3}^{3}\,\sum_{n=1}^{30}\dfrac{\sin(n\,\omega\,2^{k/300}u)}{n\,(1+(n/N)^4)},\;\; N=9+4\sin\pi u",
 bass=r"y = b + 12\,e^{-45u} + 2.4\,e^{-1.5u}\,\tanh\left(4\,\sin(\omega u + (1+2e^{-9u})\sin 2\omega u)\right)",
 hat=r"y = 97 + 2.2\,e^{-42u}\,\sum_{k=1}^{6}\mathrm{sgn}\,\sin(\omega\sqrt{k^2+k}\,u),\;\;\; 90+9\,\xi(u)\,e^{-15u}\,|\cos 95\pi u|",
 kick=r"y = 69+12\,\log_2\frac{46+190\,e^{-32u}+700\,e^{-190u}}{440} + 3\,\tanh(5\,e^{-9u}\sin\varphi)",
 lead=r"y = q+(p-q)(1-e^{-40u}) + \frac{\sin 11\pi u}{5} + \frac{1}{5}\,\sum_{k=-4}^{4}\,\sum_{n=1}^{24}\dfrac{\sin(n\,\omega\,2^{k/240}u)}{n}")
WHEEL = r"r = 70+\frac{7}{2}(y-20),\;\;\; \theta = 2\pi x-\frac{\pi}{2}+\frac{\pi}{2}\left(\lfloor\beta\rfloor+1-(1-\{\beta\})^3\right)"
SLOW = dict(arp=22, pluck=22, pad=14, bass=4, hat=60, kick=3, lead=26)
CLAP = 39
_rng = np.random.default_rng(5); _pk = _rng.uniform(0, TAU, 32)

def pitch(role, u, p, q):
    if role in ("pluck", "arp"): return np.full_like(u, float(p))
    if role == "pad": return q+(p-q)*(1-np.exp(-9*u))
    if role == "bass": return p+12*np.exp(-45*u)
    if role == "kick": return 69+12*np.log2((46+190*np.exp(-32*u)+700*np.exp(-190*u))/440)
    if role == "lead": return q+(p-q)*(1-np.exp(-40*u))+.2*np.sin(11*np.pi*u)
    return np.full_like(u, 90. if p == CLAP else 97.)

def wave(role, u, ph, p, fmax=0., side=0):
    """the wave of one part; ph = how far the note's cycle has turned. fmax = the note's frequency, so that no harmonic goes past what can be played. side = -1/1: the left/right copy of a stereo part"""
    top = lambda n: n if not fmax else max(1, min(n, int(17000/fmax)))
    if role == "pluck":
        return sum(np.exp(-(2.5+.9*n)*u)/n**1.2*np.sin(n*ph*(1+side*.0007)*math.sqrt(1+n*n/2500)) for n in range(1, top(14)+1))
    if role in ("pad", "lead"):
        ks, N, d = (range(-3, 4), 30, 300) if role == "pad" else (range(-4, 5), 24, 240); x = np.zeros_like(u); cut = 9+4*np.sin(np.pi*u)
        for k in ks:
            g = 1 if not side else 1+.8*side*k/max(ks); a = ph*2**(k/d)+(_pk[k+8] if fmax else 0)
            for n in range(1, top(N)+1): x = x+g*np.sin(n*a)/n/(1+(n/cut)**4 if role == "pad" else 1)
        return x
    if role == "arp": v = ph*(1+side*.0006); return np.exp(-4*u)*np.sin(v+3*np.exp(-6*u)*np.sin(3.5*v)+(np.exp(-9*u)*np.sin(11*v) if fmax*12 < 17000 else 0))
    if role == "bass": return np.exp(-1.5*u)*np.tanh(4*np.sin(ph+(1+2*np.exp(-9*u))*np.sin(2*ph)))
    if role == "kick": return np.tanh(5*np.exp(-9*u)*np.sin(ph))
    if p == CLAP: return np.random.default_rng(11+side).standard_normal(len(u))*np.exp(-15*u)*np.abs(np.cos(95*np.pi*u))
    return np.exp(-42*u)*sum(np.sign(np.sin(ph*math.sqrt(k*k+k)+k)) for k in range(1, 7))
DRAW = dict(arp=2.2, pluck=1.6, pad=1/6, bass=2.4, kick=3., lead=1/5)

def voices(notes):
    out = []; by = {}
    for n in sorted(notes, key=lambda x: (x[0], x[2])): by.setdefault(n[0], []).append(n)
    last = None
    for s in sorted(by):
        c = by[s]
        for k, (s_, l, p, v) in enumerate(c): out.append((s, l, p, last[min(k, len(last)-1)] if last else p, v))
        last = [x[2] for x in c]
    return out

# ---------- sound ----------
def one(role, dur, p, q):
    """one note in stereo"""
    tail = dict(arp=.7, pluck=.9, pad=.45, bass=.05, kick=.2, lead=.18, hat=.3)[role]; dur = .3 if role in ("hat", "kick") else dur; n = int(SR*(dur+tail)); u = np.arange(n)/SR; P = pitch(role, u, p, q)
    f = np.full(n, 1450.) if role == "hat" else 440*2**((P-69)/12); ph = TAU*np.cumsum(f)/SR; fm = float(np.median(f))
    if role in ("bass", "kick"): x = wave(role, u, ph, p, fm); x = np.stack([x, x], 1)
    else: x = np.stack([wave(role, u, ph, p, fm, s) for s in (-1, 1)], 1)
    if role == "kick": x += (_rng.standard_normal(n)*np.exp(-u*260)*.6)[:, None]
    if role == "hat": x = sosfilt(butter(3, 7000, "highpass", fs=SR, output="sos") if p != CLAP else butter(2, [900, 7500], "bandpass", fs=SR, output="sos"), x, axis=0)*(.35 if p != CLAP else 1.1)
    if role == "bass": x += (np.sin(ph)*.25)[:, None]
    a = dict(arp=.001, pluck=.0015, pad=.025, bass=.004, kick=.0008, lead=.004, hat=.0005)[role]; e = np.minimum(1, u/a)
    rel = dict(arp=.14, pluck=.16, pad=.13, bass=.018, lead=.05).get(role); hold = dur*(1 if role in ("pluck", "pad", "arp") else .93)
    if rel: k = u > hold; e[k] *= np.exp(-(u[k]-hold)/rel)
    e[-240:] *= np.linspace(1, 0, 240); return x*e[:, None]

def loop(L, step, length):
    """one part, playing its loop once, with a tail"""
    b = np.zeros((int((length+2)*SR), 2)); seen = {}
    for s, l, p, q, v in L["v"]:
        for o, g in ((0, 1.), (12, .42), (-12, .42)) if L["role"] == "lead" else ((0, 1.),):
            k = (L["role"], round(l*step, 3), p+o, q+o)
            if k not in seen: seen[k] = one(k[0], k[1], k[2], k[3])
            a = int(round(s*step*SR)); x = seen[k]*(g*(.45+.55*v)); x = x[:len(b)-a]; b[a:a+len(x)] += x
    return b
LEVEL = dict(arp=-22., pluck=-19., pad=-22.5, bass=-19., hat=-27., kick=-17.5, lead=-18.5)
rms = lambda x: 20*np.log10(np.sqrt((x**2).mean())+1e-9)
hp = lambda x, f: sosfilt(butter(2, f, "highpass", fs=SR, output="sos"), x, axis=0)

def echo(x, d, g=.3, n=4):
    """an echo that jumps from ear to ear"""
    y = x.copy(); a = int(d*SR); src = hp(x, 400)
    for k in range(1, n+1):
        if k*a < len(x): z = src[:len(x)-k*a].mean(1)*g**k*1.6; y[k*a:, k % 2] += z; y[k*a:, 1-k % 2] += z*.25
    return y

def plan(n, page, bars, want="auto"):
    """each part completely alone, one after the other, then everything together: once, or twice if the loop is short. want = how many seconds the video should last"""
    twice = page < 9; bar = page/bars; parts = [b for b in (bars, bars//2, bars//4) if b >= 1 and (b >= 2 or b == bars)]
    try: want = float(want)
    except ValueError: want = 0.
    if want > 0: b, r = min(((b, r) for b in parts for r in (1, 2)), key=lambda c: abs((n*c[0]+c[1]*bars)*bar-want)/want+.10*(c[0] < bars)+.06*((c[1] == 2) != twice)+9*((n*c[0]+c[1]*bars)*bar > 177))
    else: r = 1+twice; b = next((b for b in parts if (n*b+r*bars)*bar <= 175), parts[-1])
    each = min(5., 34./max(1, n)); unit = next((u for u in (bar, bar/2, bar/4) if u <= each*1.25), bar/4); d = unit*max(1, round(each/unit))   # parts are quick: get to the good bit
    while n*d > 40 and d > unit*1.5: d -= unit
    d = min(d, b*bar); return [(k*d, d, k) for k in range(n)]+[(n*d+k*page, page, -1) for k in range(r)]

def main_part(song):
    """the part a listener knows the song by: the loudest, busiest voice, tune or chords; drums or bass only if there is nothing else"""
    L = song["layers"]; step = 60/song["bpm"]/4; page = song.get("page") or song["bars"]*16*step
    def much(l):
        x = l.get("syn", l.get("snd"))
        if x is not None: return float(np.sqrt((np.asarray(x[:int(page*SR)], float)**2).mean()))
        return sum((n[1]*step)*(n[3] if len(n) > 3 else .8) for n in l["notes"])
    some = [l for l in L if l["role"] in ("lead", "pluck", "arp", "pad") and l["notes"]] or [l for l in L if l["notes"]]
    return max(some, key=much)["role"]

def hook_start(notes, step, d, page, bar):
    """where the first thing you hear begins: on a beat, straight onto a note, at the busiest stretch"""
    T = [(s*step, l*step, v) for s, l, p, q, v in notes]; beat = bar/4; at = sorted({int(x/beat+.1)*beat for x, _, _ in T if int(x/beat+.1)*beat+d <= page+1e-6})
    if not at: return 0.
    quick = [a for a in at if any(-.05 <= x-a <= .2 for x, _, _ in T)] or at
    score = lambda a: sum(v*min(l, a+d-x) for x, l, v in T if a-.05 <= x < a+d-.05)*(1.1 if abs(a/bar-round(a/bar)) < .01 else 1.)
    return max(quick, key=score)

def starts(song, SEG):
    """where in the loop each part's short turn begins, so it isn't silent while it waits to come in. Parts that stack all start together"""
    L = song["layers"]; step = 60/song["bpm"]/4; page = song["bars"]*16*step; unit = page/song["bars"]; d = SEG[0][1]; o = []
    for l in L:
        T = [s*step for s, *_ in l["v"]]; at = [j*unit for j in range(song["bars"]) if j*unit+d <= page+1e-6] or [0.]; c = [sum(a-.01 <= x < a+d-.05 for x in T) for a in at]
        o.append(0. if song.get("stack") else next(a for a, v in zip(at, c) if v >= .6*max(c)))
    if not song.get("stack"): o[0] = hook_start(L[0]["v"], step, d, page, unit)
    return o

def make_sound(song, wav, solo, stems=None, say=lambda f, t: None):
    LAY = song["layers"]; step = 60/song["bpm"]/4; page = song["bars"]*16*step; n = len(LAY); SEG = plan(n, page, song["bars"], solo); all0 = SEG[n][0]; end = SEG[-1][0]+page; total = end+1.8; N = int(total*SR); beat = 4*step
    lp = []
    for L in LAY:
        x = loop(L, step, page); x *= 10**((LEVEL[L["role"]]-rms(x[:int(page*SR)]))/20)
        if L["role"] in ("pluck", "lead", "arp"): x = echo(x, 3*step, .30 if L["role"] == "pluck" else .24)
        if L["role"] in ("pad", "lead"): x = hp(x, 130)
        lp.append(x)
    if stems:                                                                      # every part as its own sound file, for the play buttons
        for L, x in zip(LAY, lp): y = x+(S.reverb(x, wet=.16) if L["role"] not in ("kick", "bass") else 0); sf.write(f"{stems}_{L['role']}.wav", y/max(1e-6, np.abs(y).max())*.8, SR, subtype="PCM_16")
        say(.1, "PARTS")
    dry = np.zeros((N, 2)); duck = np.zeros((N, 2)); send = np.zeros((N, 2)); fade = int(.03*SR); off = song["off"] = starts(song, SEG)
    for t0, d, k in SEG:
        a = int(t0*SR)
        for i, L in enumerate(LAY):
            if not (k in (-1, i) or song.get("stack") and i < k): continue
            o = int(round(off[i]*SR)) if k >= 0 else 0; x = lp[i][o:].copy(); cut = int(d*SR)
            if o: x[:240] *= np.linspace(0, 1, 240)[:, None]
            if k >= 0:
                m = min(len(x), cut+int(.10*SR)); x = x[:m]; x[cut:] *= np.linspace(1, 0, m-cut)[:, None]**2
            x = x[:N-a]; r = L["role"]; (dry if r in ("hat", "kick") or k >= 0 else duck)[a:a+len(x)] += x
            if r not in ("kick", "bass"): send[a:a+len(x)] += x*(.35 if r == "hat" else 1)
    g = np.ones(N); kicks = [L for L in LAY if L["role"] == "kick"]
    for t0, d, k in SEG[n:]:
        for L in kicks:
            for s, *_ in L["v"]:
                a = int((t0+s*step)*SR); u = np.arange(int(.38*SR))/SR; c = (1-.72*np.exp(-(u/.12)**2))[:max(0, N-a)]; g[a:a+len(c)] = np.minimum(g[a:a+len(c)], c)
    t = np.arange(N)/SR; hole = np.where((t > all0-beat*.5) & (t < all0-.004), 0., 1.); hole = np.convolve(hole, np.ones(192)/192, "same")
    x = (dry+duck*g[:, None])*hole[:, None]; x = x+S.reverb(send*hole[:, None], sec=2.6, wet=.20)*(.5+.5*g)[:, None]
    m = min(4*beat, SEG[n-1][1]); rise = S.riser(total, all0-m, all0-beat*.5); x += rise*.55
    marks = [(a, a+d) for a, d, _ in SEG]; q = []
    for (a, b), (_, _, k) in zip(marks, SEG): y = x[int(a*SR):int(b*SR)]; q.append((rms(y)+rms(hp(y, 200)))/2-1.5 if k >= 0 and LAY[k]["role"] in ("bass", "kick") else rms(hp(y, 200)))
    want = [-18.5 if k >= 0 and LAY[k]["role"] in ("bass", "kick") else -25 if k >= 0 and LAY[k]["role"] == "hat" else -20.5 if k >= 0 else -15.5 for _, _, k in SEG]
    if song.get("stack"): want = [-21+5*k/max(1, n-1) if k >= 0 else w for (_, _, k), w in zip(SEG, want)]
    px, py = [], []
    for (a, b), l, w in zip(marks, q, want): v = 10**((w-l)/20); px += [a, b-.01]; py += [v, v]
    x *= np.interp(t, px, py)[:, None]; mid = x.mean(1, keepdims=True); side = x-mid; x = mid+hp(side, 180)*1.15                                 # deep bass stays in the middle, the rest gets wider
    k = int(1.8*SR); x[-k:] *= np.linspace(1, 0, k)[:, None]**1.5; loud = S.master(x, wav); return SEG, page, step, total, loud

# ---------- picture ----------
GX, GW, GY, GH, LO, HI = 90, 900, 330, 720, 20, 108; CX, CY = 540, 700
rgb = lambda h: np.array([int(h[i:i+2], 16) for i in (5, 3, 1)], float)
_plt = threading.Lock()
def words(t, size, color="#f4efe2", family="cmr10", maxw=900, maxh=999):
    math_ = len(t) > 2 and t[0] == t[-1] == "$"; family = family if t.isascii() or family != "cmr10" else "DejaVu Serif"
    with _plt:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; matplotlib.rcParams["mathtext.fontset"] = "cm"
        fig = plt.figure(figsize=(.1, .1), dpi=200); fig.text(0, 0, t, fontsize=size*.5, color="white", family=family, parse_math=math_); b = io.BytesIO(); fig.savefig(b, format="png", transparent=True, bbox_inches="tight", pad_inches=.02); plt.close(fig)
    a = cv2.imdecode(np.frombuffer(b.getvalue(), np.uint8), cv2.IMREAD_UNCHANGED)[..., 3].astype(np.float32)/255; z = min(1, maxw/a.shape[1], maxh/a.shape[0])
    if z < 1: a = cv2.resize(a, None, fx=z, fy=z, interpolation=cv2.INTER_AREA)
    return a, rgb(color)
def put(im, w, x, y, al=1., wipe=1., anchor="l"):
    a, c = w; h, k = a.shape; x = int(x-(k/2 if anchor == "c" else k if anchor == "r" else 0)); y = int(y-h/2); k2 = max(1, int(k*wipe)); R = im[y:y+h, x:x+k2]
    if k2 < 1 or R.shape[:2] != (h, k2): return
    m = a[:, :k2]*np.float32(al); inv = 1-m; b = [cv2.multiply(q, inv, dtype=cv2.CV_32F) for q in cv2.split(R)]; R[:] = cv2.merge([cv2.add(q, m*np.float32(v)) for q, v in zip(b, c)]).astype(np.uint8)
def shine(glow, big):
    """the soft light round what is playing. The wide blur is made small first: it looks the same and costs a fraction"""
    h, w = glow.shape[:2]; s = cv2.resize(glow, (w//4, h//4), interpolation=cv2.INTER_AREA); s = cv2.resize(cv2.GaussianBlur(s, (0, 0), big/4), (w, h), interpolation=cv2.INTER_LINEAR); return cv2.add(cv2.GaussianBlur(glow, (0, 0), 4), s)
def line(im, pts, c, th): cv2.polylines(im, [np.round(pts*16).astype(np.int32)], False, tuple(float(v) for v in c), th, cv2.LINE_AA, 4)
def dot(im, p, r, c): cv2.circle(im, tuple(int(v*16) for v in p), int(r*16), tuple(float(v) for v in c), -1, cv2.LINE_AA, 4)
def xy(x, y, m=0., rot=0., pulse=0.):
    a = np.stack([GX+x*GW, GY+GH-(y-LO)/(HI-LO)*GH], 1)
    if m == 0: return a
    r = (70+(np.clip(y, LO, HI)-LO)*3.5)*(1+pulse); th = TAU*x-np.pi/2+rot; b = np.stack([CX+r*np.cos(th), CY+r*np.sin(th)], 1); return a*(1-m)+b*m

class Film:
    def __init__(self, song, SEG, page, step, total):
        self.L = song["layers"]; self.SEG, self.page, self.step, self.total = SEG, page, step, total; self.n = n = len(self.L); self.all0 = SEG[n][0]; self.off = song.get("off") or [0.]*n; self.end = SEG[-1][0]+page; self.part = SEG[0][1]
        self.C = [rgb(COL[l["role"]]) for l in self.L]; self.TH = [dict(pad=2, hat=2, lead=2).get(l["role"], 3) for l in self.L]; self.CUR = [self.curve(l) for l in self.L]
        self.act = [[(s, d) for _, _, s, d, _ in c] for c in self.CUR]; self.kick = [s*step for l in self.L if l["role"] == "kick" for s, *_ in l["v"]]
        hook = song.get("hook") or [song["title"], f"in {n} equations"]; self.T1, self.T2 = words(hook[0], 46, "#cfc8b8"), words(hook[1], 70, "#ffffff"); self.speed = words(f"{song['bpm']:g} beats a minute", 21, "#8f97a8", family="DejaVu Sans")
        self.row = [(words("$"+EQ[l["role"]]+"$", 44, maxw=850, maxh=86), words(l["name"], 23, COL[l["role"]], family="DejaVu Sans")) for l in self.L];
        self.stack = song.get("stack"); self.reveal = None; self.R = None
        if song.get("answer"): self.reveal = self.all0+(page if len(SEG)-n > 1 else page*.5); self.R = (words("It was", 46, "#cfc8b8"), words(song["answer"], 70, "#ffd166"))
        self.pitch = min(106, 640/n); self.credit = words(song["credit"], 21, "#cfc8b8", family="DejaVu Sans") if song.get("credit") else None
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32); v = np.clip(1-np.hypot((xx-540)/900, (yy-700)/1200), 0, 1)[..., None]; glow_, edge_ = song.get("look") or ((30, 18, 11), (26, 17, 13)); self.BG = (np.array(edge_)+v*np.array(glow_)).astype(np.uint8)
        self.G0 = self.grid(0.); self.full = []; self.CAP = self.captions(song); ask = song.get("ask") or ("What should I", "make next?"); self.ask = [words(ask[0], 84, "#ffffff", "Cambria"), words(ask[1], 84, "#ffd166", "Cambria"), words("Full breakdown on the channel", 38, "#cfc8b8", "Segoe UI") if song.get("more") else None]
        for k in range(n+1):
            im = np.zeros_like(self.BG)
            for i in range(k):
                for x, y, *_ in self.CUR[i]: line(im, xy(x, y), self.C[i]*.34, max(1, self.TH[i]-1))
            self.full.append(im)
        self.lit = np.zeros_like(self.BG)                                          # everything that has been played, drawn once and uncovered from the left
        for i in range(n):
            for x, y, *_ in self.CUR[i]: line(self.lit, xy(x, y), self.C[i]*.66, self.TH[i])
    def captions(self, song):
        """one short line at a time, above the graph. The numbers come from the song"""
        n = self.n; o = []; add = lambda a, b, t, c="#ffffff": o.append((a, b, words(t, 50, c, "Segoe UI", maxw=960)))
        for k, l in enumerate(self.L):
            r = l["role"]; N = len(l["v"]); a = k*self.part; b = a+self.part; lead = "First" if k == 0 else "Last" if k == n-1 else "Next"; name = {"pluck": "the tune", "pad": "the chords", "lead": "the voice" if song.get("real") else "the lead", "bass": "the bass", "hat": "the claps and hats", "kick": "the kick"}[r]; hz = lambda p: 440*2**((p-69)/12); fact = None
            if song.get("stack"): lead = f"Clue {k+1}"
            if r == "pad": q = max(sum(1 for y in l["v"] if y[0] <= x[0]+.01 < y[0]+y[1]) for x in l["v"]); fact = f"Up to {q} notes at once" if q > 1 else None
            elif r == "bass": fact = f"Lowest note: {hz(min(x[2] for x in l['v'])):.0f} waves a second"
            elif r == "hat": fact = "Just random numbers, fading fast"
            elif r == "kick": f = l.get("sweep"); fact = f"One wave, falling from {int(f[0]+f[1])} to {f[0]}" if f and f[1] else "One wave, falling over"
            elif l.get("M"): q = max(int((m[1].max(0) > m[1].max()*.004).sum()) for m in l["M"]); fact = f"Each note is up to {q} waves added up" if q > 1 else None
            t = f"{lead}, {name}: {N} {('hits' if r in ('hat', 'kick') else 'notes') if N != 1 else 'note'}"; c = COL[r]
            if fact and self.part >= 3.6: add(a, a+self.part/2, t, c); add(a+self.part/2, b, fact, c)
            else: add(a, b, t, c)
        if song.get("answer"):
            R = self.all0+(self.page if len(self.SEG)-n > 1 else self.page*.5); add(self.all0, R, "All of it. Name the song!", "#ffd166"); add(R, 1e9, "Did you get it?"); return o
        q = self.end-min(3., self.page*.4); mid = self.all0+(self.page if len(self.SEG)-n > 1 else self.page*.35); add(self.all0, mid, (song.get("all") or "Now all {count} together").format(count=n) if n > 2 else "Now both together" if n == 2 else "One more time")
        if q-mid > .8: add(mid, q, "Not one second of this is the recording" if song.get("build") else "Every line is one sound")
        add(max(q, mid), 1e9, " ".join(song.get("ask") or ("What should I", "make next?")), "#ffd166"); return o
    def curve(self, l):
        out = []; r = l["role"]
        for s, d, p, q, v in l["v"]:
            d = {"hat": .10 if p != CLAP else .2, "kick": .21}.get(r, d*self.step*.97); u = np.linspace(0, d, max(24, int(d*1000))); P = pitch(r, u, p, q)
            f = 1450. if r == "hat" else 440*2**((P-69)/12); ph = TAU*np.cumsum(np.broadcast_to(f, u.shape))*(u[1])/SLOW[r]
            if r == "hat": y = P+(2.2*wave(r, u, ph, p) if p != CLAP else 9*np.interp(u, u[::4], wave(r, u, ph, p)[::4])*.6)
            else: y = P+DRAW[r]*wave(r, u, ph, p)
            out.append(((s*self.step+u)/self.page, y, s*self.step, d, v))
        return out
    def grid(self, m):
        im = np.zeros_like(self.BG); c = (62, 46, 38); bars = round(self.page/self.step/16)
        if m < 1:
            for k in range(bars*4+1): x = int(GX+GW*k/(bars*4)); cv2.line(im, (x, GY), (x, GY+GH), c, 2 if k % 4 == 0 else 1)
            for y in range(24, 109, 12): p = int(GY+GH-(y-LO)/(HI-LO)*GH); cv2.line(im, (GX, p), (GX+GW, p), c, 1)
        if m == 0: return im
        o = np.zeros_like(self.BG)
        for y in range(24, 109, 12): cv2.circle(o, (CX, CY), int(70+(y-LO)*3.5), c, 1, cv2.LINE_AA)
        for k in range(16): th = TAU*k/16; cv2.line(o, (int(CX+70*np.cos(th)), int(CY+70*np.sin(th))), (int(CX+378*np.cos(th)), int(CY+378*np.sin(th))), c, 1, cv2.LINE_AA)
        return cv2.addWeighted(im, 1-m, o, m, 0)
    def frame(self, t, under=None):
        n = self.n; k = min(n, int(t/self.part+1e-9)); drop = k == n; over = t >= self.end; T = t-self.all0; a0 = 0. if drop else self.off[k]; tp = (T % self.page if drop else t-k*self.part+a0); tp = self.page if over else tp; x0 = tp/self.page
        sharp = cv2.add(self.G0, self.full[k]); glow = np.zeros((H//4, W//4, 3), np.uint8)
        if drop: a = int(GX+GW*x0); cv2.max(sharp[:, :a], self.lit[:, :a], sharp[:, :a]) if a > 0 else None
        for i in range(n) if drop else range(k+1) if self.stack else [k]:
            C, TH = self.C[i], self.TH[i]
            for x, y, s, d, v in self.CUR[i]:
                if s > tp or drop and tp-s-d > .5 or not drop and s+d <= a0+1e-6: continue
                j = max(2, int(np.searchsorted(x, x0))); P = xy(x[:j], y[:j]); live = tp <= s+d; f = 1. if live else max(0, 1-(tp-s-d)/.5)
                line(sharp, P, C*(max(.85, f) if not drop else .66+.34*f), TH+(1 if live else 0))
                if f > 0: line(glow, P/4, C*f*.8, 2)
                if live and not over: dot(sharp, P[-1], 9, (255, 255, 255)); dot(glow, P[-1]/4, 7, C)
        if not over: a, c = xy(np.array([x0, x0]), np.array([LO, HI], float)); cv2.line(sharp, tuple(int(v) for v in a), tuple(int(v) for v in c), (150, 140, 130), 2, cv2.LINE_AA)
        im = cv2.add(self.BG if under is None else under, sharp); y0, y1 = 200, 1200; top = cv2.resize(shine(glow, 13)[y0//4:y1//4], (W, y1-y0), interpolation=cv2.INTER_LINEAR); cv2.add(im[y0:y1], top, im[y0:y1])
        if drop and T < .35: im = cv2.addWeighted(im, 1, np.full_like(im, 255), .5*(1-T/.35)**2, 0)
        out_ = self.reveal is not None and t >= self.reveal; T1, T2 = self.R if out_ else (self.T1, self.T2); put(im, T1, 540, 104, 1, 1, "c"); put(im, T2, 540, 174, 1, 1, "c"); [put(im, w, 540, 284, min(1, (t-a)/.12+.2), 1, "c") for a, b, w in self.CAP if a <= t < b and not over]
        if over:                                                                       # the last moment: one question over the finished picture
            e = min(1, (t-self.end)/.25); y0, y1 = 540, 860+(60 if self.ask[2] else 0); im[y0:y1] = (im[y0:y1]*(1-.86*e)+np.array([22, 14, 10])*.86*e).astype(np.uint8); put(im, self.ask[0], 540, 640, e, 1, "c"); put(im, self.ask[1], 540, 750, e, 1, "c"); self.ask[2] and put(im, self.ask[2], 540, 850, e, 1, "c")
        for i in range(n if drop else k+1):
            y = 1142+i*self.pitch; e = min(1, (t-i*self.part)/.7); w = 1-(1-e)**3; on = drop or i == k or self.stack and i < k; act = 0.
            if on and not over: act = max([math.exp(-(tp-s)*7) for s, d in self.act[i] if s <= tp] or [0])
            al = (.72+.28*act) if on else .55; cv2.rectangle(im, (78, int(y-30)), (85+int(8*act), int(y+48)), tuple(self.C[i]*(al)), -1); put(im, self.row[i][1], 112, y-30, .95 if on else .7); put(im, self.row[i][0], 112, y+getattr(self, "eqy", 20), al, w)
        put(im, self.speed, 988, 1072, .9, 1, "r")
        if self.credit and (self.reveal is None or out_): put(im, self.credit, 540, 1862, .85, 1, "c")
        return im

def prepare(song):
    song["layers"] = [l for r in song.get("order") or ORDER for l in song["layers"] if l["role"] == r and l["notes"]]
    for l in song["layers"]: l["name"] = l.get("name") or NAME[l["role"]]; l["v"] = voices([(*x, .8)[:4] for x in l["notes"]])
    return song

def make(song, out, solo="auto", say=lambda f, t: None, stop=lambda: False, back=None):
    """writes out.mp4, out.wav and one sound file per part"""
    if not song.get("real"): prepare(song)
    t0 = time.time(); say(.02, "Making the sound"); import real, rebuild; SEG, page, step, total, loud = (rebuild.make_sound if song.get("build") else real.make_sound if song.get("real") else make_sound)(song, out+".wav", solo, out, say); say(.12, "Drawing the video")
    F = (real.Film if song.get("real") else Film)(song, SEG, page, step, total); N = int(total*FPS); cv2.setNumThreads(1); from multiprocessing.pool import ThreadPool
    hide = dict(creationflags=0x08000000) if os.name == "nt" else {}
    vid = None
    if back:
        import backdrop; say(.12, "Lining up your video"); vid = backdrop.Backdrop(back, W, H, FPS, backdrop.line_up(song["source"], back) if song.get("source") else None)
    ff = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-i", out+".wav", "-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-threads", "3", "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-vf", "scale=out_color_matrix=bt709:out_range=tv", "-c:a", "aac", "-b:a", "320k", "-shortest", "-movflags", "+faststart", out+".mp4"], stdin=subprocess.PIPE, **hide)
    try:
        with ThreadPool(power.hands()) as pool:
            for a in range(0, N, 32):
                if stop(): raise InterruptedError
                ks = range(a, min(N, a+32)); under = [None]*len(ks)
                if vid:
                    for j, k in enumerate(ks):
                        T = k/FPS-F.all0                                             # only once every part is playing together
                        shown = F.reveal if F.reveal is not None else F.all0
                        if k/FPS >= shown:
                            tv = T if vid.shift is None else song.get("at", 0)+(T % page)+vid.shift; under[j] = backdrop.behind(F.BG, vid.get(tv), min(1, (k/FPS-shown)/(1.5 if F.reveal is not None else 3)))
                for im in pool.map(lambda j: F.frame(ks[j]/FPS) if under[j] is None else F.frame(ks[j]/FPS, under[j]), range(len(ks))): ff.stdin.write(im)
                say(.12+.86*a/N, "Drawing the video")
        ff.stdin.close(); assert ff.wait() == 0
    except BaseException: ff.kill(); raise
    finally: vid and vid.close()
    return dict(video=None if not vid else "matched" if vid.shift is not None else "unmatched", seconds=round(total, 1), took=round(time.time()-t0), loud=loud, parts=[[l["role"], l["name"], COL[l["role"]]] for l in song["layers"]], solo=SEG[0][1], together=round(SEG[len(song["layers"])][0], 2))
