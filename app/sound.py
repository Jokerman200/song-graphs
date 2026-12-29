"""Every sound is computed from the same pitch equations that are drawn. y is pitch in semitones (69 = A, 440 Hz); u = seconds since the note began."""
import numpy as np
from scipy.signal import fftconvolve, butter, sosfilt
SR = 48000
RNG = np.random.default_rng(7)

# ---------- the equations: used by the sound AND by the picture ----------
def y_pluck(u, p, q): return p + 5*np.exp(-60*u)                                  # a fast fall onto the note
def y_pad(u, p, q):   return q + (p-q)*(1-np.exp(-9*u))                            # each voice slides from the last chord
def y_bass(u, p, q):  return p + 12*np.exp(-45*u)
def y_kick(u, p, q):  return 69 + 12*np.log2((46 + 190*np.exp(-32*u))/440)
def y_lead(u, p, q):  return q + (p-q)*(1-np.exp(-40*u)) + .22*np.sin(2*np.pi*5.5*u)*np.minimum(1, u/.18)
def y_hat(u, p, q):   return (98 if p == 42 else 92) + (7 if p == 42 else 11)*np.exp(-(34 if p == 42 else 16)*u)   # drums without a pitch: the height is the loudness
Y = dict(pluck=y_pluck, pad=y_pad, bass=y_bass, kick=y_kick, lead=y_lead, hat=y_hat)
EQ = dict(pluck=r"y = p + 5\,e^{-60u}", pad=r"y = q + (p-q)\,(1-e^{-9u})", bass=r"y = b + 12\,e^{-45u}",
          hat=r"y = 98 + 7\,e^{-34u},\;\; 92 + 11\,e^{-16u}", kick=r"y = 69 + 12\,\log_2\frac{46+190\,e^{-32u}}{440}",
          lead=r"y = q + (p-q)(1-e^{-40u}) + 0.22\,\sin(11\pi u)")

def voices(notes):
    """adds the pitch each note slides from: the note of the same voice before it"""
    out = []; by = {}
    for s, l, p in sorted(notes): by.setdefault(s, []).append((l, p))
    last = None
    for s in sorted(by):
        c = sorted(by[s], key=lambda x: x[1])
        for k, (l, p) in enumerate(c): out.append((s, l, p, last[min(k, len(last)-1)] if last else p))
        last = [p for _, p in c]
    return out

def saw(ph, f, bright):
    """a saw wave as a sum of sines, so nothing folds back; bright(t) = how many harmonics are open"""
    x = np.zeros_like(ph); K = int(min(60, 16000/max(30, np.median(f))))
    for k in range(1, K+1):
        a = 1/(1+(k/bright)**4); x += np.sin(k*ph)/k*a
    return x*.6

def env(n, a, d, s, r, hold):
    t = np.arange(n)/SR; e = np.minimum(1, t/a)*(s+(1-s)*np.exp(-t/d)); k = t > hold; e[k] *= np.exp(-(t[k]-hold)/r); return e

def add(buf, x, t, pan=0.):
    a = int(round(t*SR)); x = x[:max(0, len(buf)-a)]
    buf[a:a+len(x), 0] += x*np.cos((pan+1)*np.pi/4)*1.414; buf[a:a+len(x), 1] += x*np.sin((pan+1)*np.pi/4)*1.414

def note(buf, role, t, dur, p, q, vel=1., octave=0):
    f_of = lambda u: 440*2**((Y[role](u, p, q)+octave-69)/12)
    if role == "hat":
        n = int(SR*(.09 if p == 42 else .28)); u = np.arange(n)/SR; x = RNG.standard_normal(n)
        if p == 42: x = sosfilt(butter(4, 7500, "highpass", fs=SR, output="sos"), x)*np.exp(-u*55)*.26
        else: x = sosfilt(butter(2, [900, 6500], "bandpass", fs=SR, output="sos"), x)*(np.exp(-u*17)+.8*np.exp(-np.abs(u-.012)*300))*.40
        return add(buf, x*vel, t, .22 if p == 42 else 0)
    tail = dict(pluck=.35, pad=.5, bass=.06, kick=.25, lead=.16)[role]; n = int(SR*(dur+tail)); u = np.arange(n)/SR; f = f_of(u); ph = 2*np.pi*np.cumsum(f)/SR
    if role == "kick":
        x = np.tanh(1.7*np.sin(ph))*env(n, .001, .16, .0, .05,   .30)*.62; x[:int(.004*SR)] += RNG.standard_normal(int(.004*SR))*.25; return add(buf, x*vel, t)
    if role == "bass":
        x = (saw(ph, f, 9+24*np.exp(-u*12))*.95+np.sin(ph)*.35)*env(n, .004, .25, .6, .03, dur*.92); return add(buf, np.tanh(1.9*x)*.21*vel, t)
    if role == "pluck":
        for d, pan in ((-.05, -.5), (.05, .5)): add(buf, saw(ph*2**(d/12)+RNG.uniform(0, 6), f, 2+22*np.exp(-u*9))*env(n, .002, .22, .12, .12, dur)*.40*vel, t, pan)
        return
    spread, g = (np.linspace(-.13, .13, 5), .080) if role == "pad" else (np.linspace(-.19, .19, 7), .135)
    for k, d in enumerate(spread):
        br = 9+3*np.sin(2*np.pi*.5*u) if role == "pad" else 20
        add(buf, saw(ph*2**(d/12)+RNG.uniform(0, 6), f, br)*env(n, .03 if role == "pad" else .004, .5, .8, .12, dur)*g*vel, t, (k/(len(spread)-1)*2-1)*.85)

def reverb(x, sec=2.2, wet=.2):
    n = int(sec*SR); t = np.arange(n)/SR; ir = RNG.standard_normal((n, 2))*np.exp(-t*3.2)[:, None]; ir[:int(.018*SR)] = 0
    ir = sosfilt(butter(2, [250, 6500], "bandpass", fs=SR, output="sos"), ir, axis=0); ir /= np.sqrt((ir**2).sum(0)); return np.stack([fftconvolve(x[:, c], ir[:, c])[:len(x)] for c in (0, 1)], 1)*wet

def make(plan, layers, step, total):
    """plan = [(start second, [layers playing], drop?)]"""
    N = int(total*SR); bus = {k: np.zeros((N, 2)) for k in ("dry", "wet", "duck", "drum")}; kicks = []
    dest = dict(pluck="wet", lead="duck", pad="duck", bass="duck", hat="drum", kick="drum")
    jobs = []
    for t0, on, drop in plan:
        for i in on:
            L = layers[i]
            for s, l, p, q in L["v"]:
                if L["role"] == "kick": kicks.append(t0+s*step)
                jobs.append((dest[L["role"]], L["role"], t0+s*step, l*step, p, q, drop))
    done = {}                                                                      # a note that comes back is not computed twice
    def play(b, r, t, l, p, q, vel=1., octave=0):
        k = (r, round(l, 4), p, q, vel, octave)
        if k not in done: c = np.zeros((int((l+.75)*SR), 2)); note(c, r, 0, l, p, q, vel, octave); done[k] = c
        a = int(round(t*SR)); c = done[k][:max(0, N-a)]; b[a:a+len(c)] += c
    for d, r, t, l, p, q, drop in jobs:
        play(bus[d], r, t, l, p, q)
        if drop and r == "lead": play(bus[d], r, t, l, p, q, .5, 12); play(bus[d], r, t, l, p, q, .5, -12)
    g = np.ones(N)                                                                # the music ducks on every kick: the pumping sound
    for k in kicks:
        a = int(k*SR); u = np.arange(int(.40*SR))/SR; c = 1-.78*np.exp(-(u/.13)**2); c = c[:max(0, N-a)]; g[a:a+len(c)] = np.minimum(g[a:a+len(c)], c)
    return bus, g

def riser(total, a, b):
    """noise that opens up and a snare roll that speeds up, into the drop"""
    N = int(total*SR); out = np.zeros((N, 2)); n = int((b-a)*SR); u = np.arange(n)/n; x = RNG.standard_normal((n, 2)); y = np.zeros_like(x)
    for lo, w in ((400, 1-u), (1500, 1-np.abs(2*u-1)), (5000, u)): y += sosfilt(butter(2, [lo, lo*2.6], "bandpass", fs=SR, output="sos"), x, axis=0)*w[:, None]
    out[int(a*SR):int(a*SR)+n] += y*(u**2)[:, None]*.32; return out

def ride(x, marks, want):
    """brings each part of the song to its own level (heard level: the deep bass counts little), so it opens clearly and the drop is the loudest"""
    h = sosfilt(butter(2, 200, "highpass", fs=SR, output="sos"), x, axis=0); G = []
    for (a, b), w in zip(marks, want): G.append(10**((w-20*np.log10(np.sqrt((h[int(a*SR):int(b*SR)]**2).mean())+1e-9))/20))
    t = np.arange(len(x))/SR; px, py = [0], [G[0]]
    for (a, b), g0, g1 in zip(marks, G, G[1:]+[G[-1]]): px += [b-.02, b]; py += [g0, g1]
    return x*np.interp(t, px, py)[:, None]

def master(x, path):
    import subprocess, re, soundfile as sf
    x = sosfilt(butter(2, 28, "highpass", fs=SR, output="sos"), x, axis=0); x = np.tanh(x*.9)/.9; tmp = path[:-4]+"_pre.wav"; sf.write(tmp, x, SR, subtype="FLOAT")
    def loud(p):
        e = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", p, "-af", "ebur128=peak=true", "-f", "null", "-"], capture_output=True, text=True).stderr
        return float(re.findall(r"I:\s+(-?[\d.]+) LUFS", e)[-1]), float(re.findall(r"Peak:\s+(-?[\d.]+)", e)[-1])
    g = -13.5-loud(tmp)[0]
    for _ in range(3):
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", tmp, "-af", f"volume={g:.2f}dB,aresample=192000,alimiter=limit=0.84:attack=3:release=80:level=0,aresample=48000", "-c:a", "pcm_s16le", path], check=True); l = loud(path); g += -13.5-l[0]
        if abs(l[0]+13.5) < .2: break
    import os; os.remove(tmp); return l
