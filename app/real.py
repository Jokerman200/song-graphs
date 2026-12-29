"""The real sound: the recording is split into its parts, the parts are played as they are, and every line is measured from them. Nothing is snapped to a grid, so nothing can drift."""
import numpy as np, soundfile as sf, engine as E
from scipy.signal import butter, sosfiltfilt, resample_poly
SR = E.SR; TAU = 2*np.pi
LOOK = dict(other=("pluck", "tune and chords"), voice=("lead", "voice"), bass=("bass", "bass"), hat=("hat", "claps and hats"), kick=("kick", "kick"))
def up(x): return resample_poly(x.astype(np.float32), 160, 147, axis=0)
def num(v): return f"{v:.2f}".lstrip("0") if v < .995 else "1"

def harmonics(m, s, l, p, K=8):
    """how strong each overtone of one note is, from its start to its end, measured in the recording"""
    f = 440*2**((p-69)/12); n = int(max(.045, 3/f)*SR); T = np.arange(0, max(l, .03), .02)+s; A = np.zeros((len(T), K)); w = np.hanning(n); u = np.arange(n)/SR; k = np.arange(1, K+1); base = w[None]*np.exp(-2j*np.pi*f*k[:, None]*u[None])
    for i, t in enumerate(T):
        a = int(t*SR); y = m[a:a+n]
        if len(y) == n: A[i] = np.abs(base@y)/w.sum()*2*(f*k < 16000)
    return T-s, A
def fade_rate(m, starts, top=.25):
    """how fast the hits of a drum die away"""
    e = []; h = int(.008*SR)
    for s in starts:
        a = int(s*SR); y = m[a:a+int(top*SR)]
        if len(y) == int(top*SR): r = np.sqrt((y[:len(y)//h*h].reshape(-1, h)**2).mean(1))+1e-7; e.append(np.log(r/r.max()))
    if not e: return 12.
    e = np.median(e, 0); i = int(np.argmax(e)); y = e[i:]; y = y[:max(4, int(np.argmax(y < -3)) or len(y))]
    if len(y) < 3: return 12.
    return float(np.clip(-np.polyfit(np.arange(len(y))*.008, y, 1)[0], 1, 90))

def settle(m, notes, step, reach=.06):
    """moves each start onto the moment that part begins to get louder in the recording: finds the rise, then walks back to its foot. Stays put if there is no clear rise"""
    h = 48; e = np.sqrt((m[:len(m)//h*h].reshape(-1, h)**2).mean(1)); e = np.convolve(e, np.ones(4)/4, "same"); j = np.maximum(0, np.r_[e[6:]-e[:-6], np.zeros(6)]); top = np.percentile(j, 99.5); r = int(reach*1000); o = []; w = np.exp(-.5*(np.arange(-r, r+1)/(r*.7))**2)
    for s, l, p, c in notes:
        k = int(round((s*step+PRE)*1000)); a = np.pad(j, (r, r))[k:k+2*r+1]
        if len(a) == 2*r+1 and a.max() > .15*top:
            q = k+int((a*w).argmax())-r; b = min(len(e)-1, q+8); lo = e[max(0, q-45):q+1].min() if q > 0 else 0; f = lo+.18*(e[max(0, q):b+1].max()-lo); z = b
            while z > max(0, q-45) and e[z-1] > f: z -= 1
            s = max(0., (z/1000-PRE)/step)
        o.append((s, l, p, c))
    return o
def song_from(R, npz, title):
    """R = what listen.py heard, npz = the separated recording from the first beat of the loop on"""
    d = npz if isinstance(npz, dict) else np.load(npz); page = float(d["page"]); step = page/(16*R["bars"]); orig = up(d["orig"]); S = {k: up(d[k]) for k in ("vocals", "bass", "other", "drums")}
    lo = sosfiltfilt(butter(3, 170, "lowpass", fs=SR, output="sos"), S["drums"], axis=0); stem = dict(other=S["other"], voice=S["vocals"], bass=S["bass"], kick=lo, hat=S["drums"]-lo)
    n = int(page*SR); lev = {k: float(np.sqrt((v[:n]**2).mean())) for k, v in stem.items()}; top = max(lev.values()); q = lambda v: [(s, l, p, c) for s, l, p, c in v if 0 <= s+.12 < 16*R["bars"]-.2]; L = []
    for k, (role, name) in LOOK.items():
        if lev[k] < top*(.10 if k in ("voice", "hat") else .05): continue
        m = stem[k].mean(1); extra = {}
        if k in ("other", "voice", "bass"):
            N = sorted(q(R[k]), key=lambda x: -x[3]*x[1]**.3)[:{"other": 130, "voice": 60, "bass": 64}[k]*max(1, R["bars"]//4)]
            if not N: continue
            notes = []; H = []; D = []
            for s, l, p, c in sorted(settle(m, N, step)):
                s = max(0., s); l = min(l, 16*R["bars"]-s); t, A = harmonics(m, s*step, l*step, p); notes.append((s, l, p, c)); H.append((t, A)); e = A.sum(1)
                if len(e) > 6 and e.max() > 0: i = int(e.argmax()); y = np.log(e[i:]/e[i]+1e-3); D.append(-np.polyfit(np.arange(len(y))*.02, y, 1)[0] if len(y) > 4 else 0)
            a = np.sum([A.sum(0) for _, A in H], 0); a = a/a.max(); scale = np.percentile([A.sum(1).max() for _, A in H], 85)+1e-9; o = [i for i in range(8) if a[i] >= .02][:5]; dec = float(np.clip(np.median(D) if D else 0, 0, 30))
            T_ = [(num(a[i])+r"\," if a[i] < .995 else "")+r"\sin "+(str(i+1) if i else "")+r"\omega u" for i in o]; eq = r"$y = p + "+(rf"e^{{-{dec:.1f}u}}\," if dec >= .1 else "")+"["+r"\, + \,".join(T_[:3])+("$\n$"+r"\qquad\quad + \,"+r"\, + \,".join(T_[3:]) if T_[3:] else "")+r" + \cdots]$"; extra = dict(H=H, scale=scale, dec=dec)
        else:
            if k == "kick": hits = [(s, 1, 36, v) for s, v in R["kick"]]
            else: sn = [s for s, _ in R["snare"]]; hits = [(s, 1, 39, v) for s, v in R["snare"]]+[(s, 1, 42, v) for s, v in R["hat"] if min([abs(s-z) for z in sn] or [9]) > .4]
            notes = [(max(0., s), l, p, v) for s, l, p, v in q(hits)]
            if not notes: continue
            notes = settle(S["drums"].mean(1), notes, step, .045); r = fade_rate(m, [x[0]*step for x in notes if x[2] != 42] or [x[0]*step for x in notes])
            if k == "kick":
                y = np.zeros(int(.2*SR))
                for x in notes: a = int(x[0]*step*SR); z = m[a:a+len(y)]; y[:len(z)] += z*np.sign(z[np.argmax(np.abs(z))] if len(z) else 1)
                F = np.abs(np.fft.rfft(y*np.hanning(2*len(y))[len(y):], 1 << 17)); f = np.fft.rfftfreq(1 << 17, 1/SR); pk = []
                for _ in range(3): z = (f > 28) & (f < 170) & np.all([np.abs(f-g) > 14 for g, _ in pk] or [f > 0], 0); i = int(np.argmax(F*z)); pk.append((f[i], F[i]))
                eq = rf"$y = 32+e^{{-{r:.1f}u}}\,\left("+"+".join((num(v/pk[0][1])+r"\," if i else "")+rf"\sin {2*g:.0f}\pi u" for i, (g, v) in enumerate(pk))+r"\right)$"
            else: r2 = fade_rate(m, [x[0]*step for x in notes if x[2] == 42] or [0], .12); eq = rf"$y = 97+e^{{-{r2:.1f}u}}\,\xi(u),\;\;\; 88+e^{{-{r:.1f}u}}\,\xi(u)$"
        if k in ("kick", "hat"): extra = dict(rate=r)
        L.append(dict(role=role, name=name, notes=notes, v=[(s, l, p, p, c) for s, l, p, c in notes], eq=eq, snd=stem[k], real=k, **extra))
    if not L: raise ValueError("This file has less than 4 seconds of sound in it, or it can't be read.")
    order = ["pluck", "lead", "bass", "hat", "kick"]; L.sort(key=lambda l: order.index(l["role"])); return dict(title=title, bpm=round(R["bpm"], 1), bars=R["bars"], layers=L, orig=orig, page=page, real=True, where=f"{int(R['start']//60)}:{int(R['start']%60):02d} in", heard="the real recording")

def make_sound(song, wav, solo, stems, say):
    """solo parts back to back, then the untouched recording. The beat runs straight through every join"""
    L = song["layers"]; page = song["page"]; step = page/(16*song["bars"]); SEG = E.plan(len(L), page, song["bars"], solo); total = SEG[-1][0]+page+1.2; N = int(total*SR); out = np.zeros((N, 2)); f = int(.006*SR); pre = int(float(PRE)*SR); up_, dn = np.sin(np.linspace(0, np.pi/2, f))[:, None], np.cos(np.linspace(0, np.pi/2, f))[:, None]
    off = song["off"] = E.starts(song, SEG)
    def lay(x, t0, d, g, last=False, skip=0.):
        a = int(round(t0*SR)); n = int(round((t0+d)*SR))-a; p0 = pre+int(round(skip*SR)); y = x[p0:p0+n+(int(1.2*SR) if last else f)].astype(float)*g
        if last: y[n:] *= np.linspace(1, 0, len(y)-n)[:, None]**2
        else: y[-f:] *= dn
        y[:f] *= up_; y = y[:N-a]; out[a:a+len(y)] += y
    rms = lambda x: 20*np.log10(np.sqrt((x**2).mean())+1e-9); n = int(page*SR); o = song["orig"]; g0 = 10**((-13.5-rms(E.hp(o[:n].astype(float), 120)))/20); g0 = min(g0, .89/np.abs(o).max())
    for t0, d, k in SEG:
        if k < 0: lay(o, t0, d, g0, t0 == SEG[-1][0]); continue
        x = L[k]["snd"]; w = {"kick": -17, "bass": -17, "hat": -23}.get(L[k]["role"], -17.5); g = min(10**((w-rms(x[:n].astype(float)))/20), .80/np.abs(x[:n+pre]).max()); lay(x, t0, d, g, skip=off[k])
        if stems: y = x[pre:pre+int(page*SR)].astype(float); sf.write(f"{stems}_{L[k]['role']}.wav", y/max(1e-6, np.abs(y).max())*.8, SR, subtype="PCM_16")
    a = np.abs(out).max(); out *= min(1, .89/a); say(.1, "PARTS"); sf.write(wav, out, SR, subtype="PCM_16"); return SEG, page, step, total, (round(rms(out), 1), round(20*np.log10(np.abs(out).max()), 1))
PRE = .010                                                                       # the cut starts 10 ms before the beat, so no attack is lost

class Film(E.Film):
    def __init__(self, song, *a):
        super().__init__(song, *a); n = len(self.L); self.pitch = min(140, 640/n); self.eqy = 32; self.TH = [2 if l["role"] in ("kick", "hat") else 3 for l in self.L]
        self.row = [(E.words(l["eq"], 38, maxw=850, maxh=self.pitch-42), E.words(l["name"], 23, E.COL[l["role"]], family="DejaVu Sans")) for l in self.L]
    def curve(self, l):
        self.fine = float(np.clip(5000/self.page, 260, getattr(self, "fine_cap", 1000))); out = []; k = l["real"]; r = l["role"]; m = l["snd"].mean(1); pk = np.percentile(np.abs(m), 99.7)+1e-9
        for i, (s, d, p, q, v) in enumerate(l["v"]):
            t0 = s*self.step
            if k in ("kick", "hat"):
                d = min(.24 if k == "kick" else .2 if p == E.CLAP else .1, self.page-t0); u = np.linspace(0, d, max(24, int(d*self.fine))); T = np.arange(len(m))/SR; a = int((t0+PRE)*SR)
                if k == "kick": w = m[a:a+int((d+.03)*SR)]; h = int(.02*SR); e = np.sqrt(np.convolve(w**2, np.ones(h)/h, "same")); z = np.arange(len(w))/SR; y = 32+7*np.interp(u/4, z, w)/(np.interp(u/4, z, e)+pk*.05)*np.interp(u, z, e)/pk
                else: h = 240; w = np.pad(m[a:a+int((d+.02)*SR)], (0, h)); e = np.sqrt(np.convolve(w**2, np.ones(h)/h, "same")); w1 = np.interp(u/40, np.arange(len(w))/SR, w)/(np.interp(u/40, np.arange(len(w))/SR, e)+pk*.05); y = (88. if p == E.CLAP else 97.)+(4 if p == E.CLAP else 2.6)*w1*np.interp(u, np.arange(len(w))/SR, e)/pk*3
            else:
                d = max(.03, d*self.step*.98); u = np.linspace(0, d, max(24, int(d*self.fine))); t, A = l["H"][i]; f = 440*2**((p-69)/12)/E.SLOW[{"voice": "lead", "bass": "bass", "other": "pluck"}[k]]; y = (np.interp(u, *l["path"][i]) if l.get("path") else p)+(2.6 if k == "bass" else 1.9)*sum(np.interp(u, t, A[:, h])*np.sin(TAU*f*(h+1)*u) for h in range(A.shape[1]))/l["scale"]
            out.append(((t0+u)/self.page, np.clip(y, E.LO, E.HI), t0, d, v))
        return out
