"""The middle way: every sound is made by an equation, but its notes, timing, loudness and tone are measured from the recording. Parts join one by one."""
import numpy as np, soundfile as sf, engine as E, real, sound as S
from follow_pitch import track
from scipy.fft import next_fast_len
from scipy.signal import butter, sosfiltfilt, sosfilt, hilbert
SR = E.SR; TAU = 2*np.pi; PRE = real.PRE; num = real.num
rms = lambda x: 20*np.log10(np.sqrt((x**2).mean())+1e-9)
def strength(f, Y, K, u):
    """how strong the first K overtones of f are in every row of Y"""
    e = np.exp(-2j*np.pi*f*u); E_ = powers(e, K); return np.hypot(Y@E_.real, Y@E_.imag).astype(float)
def powers(e, K):
    """e, e², e³ ... by doubling: far fewer steps than one at a time, and just as exact"""
    E_ = np.empty((len(e), K), np.complex64); E_[:, 0] = e; p = e; k = 1
    while k < K: q = min(k, K-k); np.multiply(E_[:, :q], p.astype(np.complex64)[:, None], out=E_[:, k:k+q]); p = p*p; k *= 2
    return E_
def measure(m, s, l, p, glide, line=None):
    """the true pitch of a note, and the strength of every overtone every 10 ms"""
    f0 = 440*2**((p-69)/12); K = int(np.clip(11000/f0, 3, 150)); n = int(max(.040, 2.5/f0)*SR); T = np.arange(0, max(l, .03)+.02, .01); w = np.hanning(n); u = np.arange(n)/SR; k = np.arange(1, K+1); a0 = int((s+PRE)*SR); Y = np.zeros((len(T), n))
    for i, t in enumerate(T): a = a0+int(t*SR); y = m[a:a+n]; Y[i, :len(y)] = y
    Yw = (Y*w).astype(np.float32); amp = lambda f, Y, k: strength(f, Y, len(k), u)/w.sum()*2
    c = np.linspace(-.6, .6, 13); kk = k[:min(K, 6)]; sc = np.stack([amp(f0*2**(x/12), Yw, kk).sum(1) for x in c], 1)
    if line is not None: b = np.interp(T, *line)-p; glide = True
    elif glide: b = c[np.argmax(sc*(1-.15*np.abs(c)), 1)]; b = np.convolve(np.pad(b, 3, "edge"), np.ones(7)/7, "valid")          # a voice slides
    else:
        b0 = c[int(np.argmax((sc*(1-.1*np.abs(c))).sum(0)))]; Z = Yw[::max(1, len(Yw)//5)]                             # then finer, with more overtones each time
        for wide, q in ((.05, 12), (.02, 30)): t_ = b0+np.linspace(-wide, wide, 7); b0 = t_[int(np.argmax([(amp(f0*2**(x/12), Z, k[:min(K, q)])**2).sum() for x in t_]))]
        b = np.full(len(T), b0)
    if glide: A = np.stack([amp(f0*2**(b[i]/12), Yw[i:i+1], k)[0] for i in range(len(T))])
    else: A = amp(f0*2**(b[0]/12), Yw, k)
    return T, A, p+b
def share(notes):
    """two notes an octave apart have overtones in the same place: count that sound once, not twice"""
    F = [(s, s+M[0][-1], 440*2**((M[2].mean()-69)/12)*np.arange(1, M[1].shape[1]+1)) for s, M in notes]; out = []
    for i, (a, b, f) in enumerate(F):
        c = np.ones(len(f))
        for j, (a2, b2, g) in enumerate(F):
            o = min(b, b2)-max(a, a2)
            if i != j and o > .3*(b-a): d = np.abs(f[:, None]/g[None]-1).min(1); c += d < .018
        out.append(1/c)
    return out
def tone(M, l, side):
    """y = sum of A_n(u) sin(n w u): the equation that is played and drawn"""
    T, A, P = M; n = int((l+.09)*SR); u = np.arange(n)/SR; f = 440*2**((np.interp(u, T, P)-69)/12)*(1+side*.0012); ph = TAU*np.cumsum(f)/SR; x = np.zeros(n); r = np.random.default_rng(4).uniform(0, TAU, A.shape[1])
    big = A.max()
    for k in range(A.shape[1]):
        if A[:, k].max() > big*.0015: x += np.interp(u, T, A[:, k])*np.sin(((k+1)*ph+r[k]*(1+.35*side)).astype(np.float32))
    e = np.minimum(1, u/.003); z = u > l; e[z] *= np.exp(-(u[z]-l)/.030); e[-200:] *= np.linspace(1, 0, 200); return x*e
BANDS = [(170, 400), (400, 900), (900, 1800), (1800, 3500), (3500, 6500), (6500, 10000), (10000, 16000)]
def drum(m, starts, dur):
    """a hit as noise in seven bands, each with the fade it has in the recording (the middle one of all hits)"""
    n = int(dur*SR); h = 96; g = np.random.default_rng(9); out = np.zeros((n, 2)); at = np.arange(n//h)*h+h/2
    for lo, hi in BANDS:
        q = butter(3, [lo, hi], "bandpass", fs=SR, output="sos"); b = sosfiltfilt(q, m); e = [np.sqrt((b[a:a+n//h*h].reshape(-1, h)**2).mean(1)) for a in [int((s+PRE)*SR) for s in starts] if a+n <= len(b)]
        if not e: continue
        e = np.interp(np.arange(n), at, np.median(e, 0)); z = sosfilt(q, g.standard_normal((n+2400, 2)), axis=0)[2400:]; out += z/np.sqrt((z**2).mean())*e[:, None]
    out[-600:] *= np.linspace(1, 0, 600)[:, None]; out[:24] *= np.linspace(0, 1, 24)[:, None]; return out
def boom(m, starts):
    """the kick: a sine whose pitch falls. Finds the fall and the fade that match the recording best"""
    n = int(.30*SR); y = []
    for s in starts: a = int((s+PRE)*SR); z = m[a:a+n]; len(z) == n and y.append(z)
    if not y: y = [np.zeros(n)]
    u = np.arange(n)/SR; Y = np.array(y); e = np.median([np.sqrt(np.convolve(z**2, np.ones(720)/720, "same")) for z in Y], 0)*1.414; z = np.median(Y, 0); z = z if np.abs(z).max() > .3*e.max() else Y[len(Y)//2]; best = (-1, 50, 100, 30)
    for f1 in range(38, 76, 3):
        for d in (0, 30, 70, 130, 220):
            for c in (18, 35, 70):
                ph = TAU*(f1*u+d*(1-np.exp(-c*u))/c); q = np.abs((z*np.exp(-1j*ph))[:int(.2*SR)].sum())
                if q > best[0]: best = (q, f1, d, c)
    _, f1, d, c = best; ph = TAU*(f1*u+d*(1-np.exp(-c*u))/c); w = np.angle((z*np.exp(-1j*ph))[:int(.2*SR)].sum()); x = e*np.cos(ph+w); x[:48] *= np.linspace(0, 1, 48); x[-2400:] *= np.linspace(1, 0, 2400); return np.stack([x, x], 1), (f1, d, c)
def split(N, bars):
    """tune = the top line; chords = everything under it"""
    top, low = [], []
    for i, (s, l, p, c) in enumerate(N):
        over = sum(max(0, min(s+l, a+b)-max(s, a)) for a, b, q, v in N if q > p and v > .55*c)
        (top if over < .4*l and p >= 57 else low).append(i)
    return (top, low) if len(top) >= 3*bars and len(low) >= 2*bars else (list(range(len(N))), [])

EDGES = [180, 350, 700, 1400, 2800, 5600]; GRIT = .5
def envelope(y, h=240):
    n = len(y); N = next_fast_len(n+h); return (np.abs(hilbert(y.astype(np.float32), N)[:n])**2/2)
def follow(x, m):
    """A(t): makes a part swell, stop and hit as it does in the recording, in seven ranges from low to high. Where the recording is rougher than the pure tones, a little noise with the same loudness is added"""
    n = len(x); m = np.pad(m, (0, max(0, n-len(m))))[:n]; h = 240; g = lambda y: np.sqrt(np.convolve((np.pad(envelope(y), (0, -len(y) % h))).reshape(-1, h).mean(1), [.25, .5, .25], "same")+1e-14); cut = lambda y, f: sosfiltfilt(butter(2, f, "lowpass", fs=SR, output="sos"), y, axis=0); out = np.zeros_like(x); at = np.arange(int(np.ceil(n/h)))*h+h/2; w = np.random.default_rng(12).standard_normal((n, 2)); top = g(m).max(); px = pm = pw = 0
    for f in EDGES+[0]:
        cx, cm, cw = (cut(x, f), cut(m, f), cut(w, f)) if f else (x, m, w); a, b, z = cx-px, cm-pm, cw-pw; px, pm, pw = cx, cm, cw; ea, eb = g(a.mean(1)), g(b); sm = np.sqrt(np.convolve(ea**2, np.ones(5)/5, "same")); q = np.clip(eb/(sm+.03*sm.max()+1e-9), .06, 3.5); a = a*np.interp(np.arange(n), at, q)[:, None]; out += a
        if f == 0 or f > 1000: miss = np.sqrt(np.maximum(0, eb**2-g(a.mean(1))**2)); miss = np.where(eb > .004*top, miss, 0); out += z/np.sqrt((z**2).mean())*np.interp(np.arange(n), at, miss)[:, None]*GRIT
    return out
def follow_like(x, tot, fol):
    """gives one of two layers the same rises and falls as both together got"""
    h = 240; n = len(x)//h*h; f = lambda y: np.sqrt((y[:n].mean(1).reshape(-1, h)**2).mean(1)+1e-12); k = np.ones(3)/3; q = np.clip(np.convolve(f(fol), k, "same")/(np.convolve(f(tot), k, "same")+1e-5), .06, 3.5); return x*np.interp(np.arange(len(x)), np.arange(n//h)*h+h/2, q)[:, None]
def song_from(R, npz, title):
    s0 = real.song_from(R, npz, title); page = s0["page"]; step = page/(16*R["bars"]); L = []; n = int(page*SR)
    for l in s0["layers"]:
        m = l["snd"].mean(1).astype(float); k = l["real"]
        if k in ("other", "voice", "bass"):
            if k in ("voice", "bass"):                                              # one note at a time: follow the pitch itself
                Q = track(m[int(PRE*SR):], SR, *((40, 84) if k == "voice" else (21, 62)), page); l = dict(l, notes=[(s/step, d/step, int(round(np.median(P))), c) for s, d, T, P, c in Q])
                if not Q: continue
                M = [measure(m, s, d, int(round(np.median(P))), True, (T, P)) for s, d, T, P, c in Q]
            else: M = [measure(m, s*step, d*step, p, False) for s, d, p, c in l["notes"]]
            W = share([(x[0]*step, q) for x, q in zip(l["notes"], M)]); M = [(T, A*w, P) for (T, A, P), w in zip(M, W)]; buf = [None]*len(M)
            groups = [("pluck", "tune", 0), ("pad", "chords", 1)] if k == "other" else [(l["role"], l["name"], 0)]; idx = split(l["notes"], R["bars"]) if k == "other" else (list(range(len(M))),)
            if k == "other" and not idx[1]: groups = [("pluck", "tune and chords", 0)]
            x_all = []
            for role, name, g in groups:
                x = np.zeros((n+SR, 2))
                for i in idx[g]:
                    s, d, p, c = l["notes"][i]; a = int(s*step*SR)
                    for ch, side in ((0, -1), (1, 1)) if k != "bass" else ((0, 0), (1, 0)): y = tone(M[i], d*step, side)[:len(x)-a]; x[a:a+len(y), ch] += y
                x_all.append(x)
            tot = sum(x_all); fol = follow(tot, m[int(PRE*SR):])
            if len(x_all) == 1: x_all = [fol]
            else: x_all = [follow_like(x, tot, fol) for x in x_all]
            g = 10**((rms(l["snd"][:n].astype(float))-rms(sum(x_all)[:n]))/20)
            for (role, name, j), x in zip(groups, x_all):
                nt = [l["notes"][i] for i in idx[j]]; H = [(M[i][0], M[i][1][:, :8] if M[i][1].shape[1] >= 8 else np.pad(M[i][1], ((0, 0), (0, 8-M[i][1].shape[1])))) for i in idx[j]]; a = np.sum([A.mean(0)*len(A) for _, A in H], 0); a = a/a.max(); o = [i for i in range(8) if a[i] >= .02][:5]; dec = l["dec"]
                T_ = [(num(a[i])+r"\," if a[i] < .995 else "")+r"\sin "+(str(i+1) if i else "")+r"\omega u" for i in o]; eq = r"$y = p + "+(rf"e^{{-{dec:.1f}u}}\," if dec >= .1 else "")+"["+r"\, + \,".join(T_[:3])+("$\n$"+r"\qquad\quad + \,"+r"\, + \,".join(T_[3:]) if T_[3:] else "")+r" + \cdots]$"
                L.append(dict(l, role=role, name=name, notes=nt, v=[(s, d, p, p, c) for s, d, p, c in nt], H=H, path=[(M[i][0], M[i][2]) for i in idx[j]], scale=np.percentile([A.sum(1).max() for _, A in H], 85)+1e-9, eq=eq, syn=x*g, M=[M[i] for i in idx[j]]))
        else:
            x = np.zeros((n+SR, 2)); note = ""
            for kind in ((36,) if k == "kick" else (39, 42)):
                q = [z for z in l["notes"] if z[2] == kind]
                if not q: continue
                if k == "kick": T, (f1, d, c) = boom(m, [z[0]*step for z in q]); note = rf"$y = 32+e^{{-{l['rate']:.1f}u}}\,\sin\,2\pi\left({f1}u"+(rf"+\frac{{{d}}}{{{c}}}(1-e^{{-{c}u}})" if d else "")+r"\right)$"
                else: T = drum(m, [z[0]*step for z in q], .30 if kind == 39 else .13)
                pk = lambda a: np.sqrt((m[a:a+int(.05*SR)]**2).mean()); lv = np.array([pk(int((z[0]*step+PRE)*SR)) for z in q]); lv = np.clip(lv/(np.median(lv)+1e-9), .25, 1.8)
                for z, v in zip(q, lv): a = int(z[0]*step*SR); y = T[:len(x)-a]*v; x[a:a+len(y)] += y
            g = 10**(np.clip(rms(l["snd"][:n].astype(float))-rms(x[:n]), -9, 9)/20); L.append(dict(l, syn=x*g, eq=note or l["eq"], sweep=(f1, d, c) if k == "kick" else None))
    order = ["pluck", "pad", "lead", "bass", "hat", "kick"]; L.sort(key=lambda l: order.index(l["role"])); return dict(s0, layers=L, build=True, heard="equations measured from the recording")

def make_sound(song, wav, solo, stems, say):
    """each part completely alone, then everything together"""
    L = song["layers"]; n = len(L); page = song["page"]; step = page/(16*song["bars"]); SEG = E.plan(n, page, song["bars"], solo); total = SEG[-1][0]+page+1.6; N = int(total*SR); t = np.arange(N)/SR; out = np.zeros((N, 2)); send = np.zeros((N, 2)); marks = [(a, a+d) for a, d, _ in SEG]; tail = int(.05*SR); off = song["off"] = E.starts(song, SEG)
    for i, l in enumerate(L):
        x = np.zeros((N, 2))
        for t0, d, k in SEG:
            if not (k in (-1, i) or song.get("stack") and i < k): continue
            a = int(round(t0*SR)); z = int(d*SR); o = int(round(off[i]*SR)) if k >= 0 else 0; y = l["syn"][o:o+z+(int(.9*SR) if t0 == SEG[-1][0] else tail)].copy();
            if o: y[:240] *= np.linspace(0, 1, 240)[:len(y), None]
            y[z:] *= np.linspace(1, 0, len(y)-z)[:, None]; y = y[:N-a]; x[a:a+len(y)] += y
        out += x
        if l["role"] not in ("kick", "bass"): send += x
    out += S.reverb(send, sec=1.1, wet=.08); q = [(rms(out[int(a*SR):int(b*SR)])+rms(E.hp(out[int(a*SR):int(b*SR)], 200)))/2 for a, b in marks]; full = q[-1]; px, py = [], []
    for (a, b), v in zip(marks, q): w = np.clip(full-2.5-v if a < SEG[n][0]-.01 else 0, -4, 15); px += [a, b-.012]; py += [10**(w/20)]*2
    out *= np.interp(t, px, py)[:, None]; out[-int(1.4*SR):] *= np.linspace(1, 0, int(1.4*SR))[:, None]**1.5
    if stems:
        for l in L: y = l["syn"][:int(page*SR)]; sf.write(f"{stems}_{l['role']}.wav", y/max(1e-6, np.abs(y).max())*.8, SR, subtype="PCM_16")
        say(.1, "PARTS")
    out *= .5/max(1e-6, np.abs(out).max()); return SEG, page, step, total, S.master(out, wav)
