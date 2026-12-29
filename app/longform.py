"""Long videos, widescreen. First preset: "How I made X": one wave, then every part from a single wave up, then all parts together, then the whole song."""
import os, sys, json, math, time, subprocess, re, tempfile, shutil
import numpy as np, cv2, jokes as J, backdrop, variety, power, soundfile as sf, engine as E, real, rebuild, sound as S
from scipy.signal import resample_poly
SR = E.SR; TAU = 2*np.pi; W, H, FPS = 1920, 1080, 30; PRE = real.PRE; put, words, rgb = E.put, E.words, E.rgb; rms = rebuild.rms; NOWIN = 0x08000000 if os.name == "nt" else 0
VOICE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "runtime", "voice", "Scripts", "python.exe"); HERE = os.path.dirname(os.path.abspath(__file__))
NOTE = lambda p: ["C", "C sharp", "D", "E flat", "E", "F", "F sharp", "G", "A flat", "A", "B flat", "B"][int(round(p)) % 12]; HZ = lambda p: 440*2**((p-69)/12); num = real.num
THE = dict(pluck="the tune", pad="the chords", lead="the voice", bass="the bass", hat="the claps and hats", kick="the kick"); COL = {k: rgb(v) for k, v in E.COL.items()}
level = lambda x, w: x*10**((w-rms(x))/20) if len(x) and np.abs(x).max() > 1e-6 else x
def edge(x, a=.01, b=.03):
    x = x.copy(); p, q = min(len(x), int(a*SR)), min(len(x), int(b*SR)); x[:p] *= np.linspace(0, 1, p)[:, None]; x[len(x)-q:] *= np.linspace(1, 0, q)[:, None]; return x

# ---------- the whole song ----------
def whole(R, f, say, stop):
    """rebuilds the song eight bars at a time. Gives the sound of every part, and every note with its time in the song"""
    from multiprocessing.pool import ThreadPool
    z = np.load(f); st = {k: z[k] for k in ("vocals", "bass", "other", "drums")}; w = R["whole"]; P = w["pages"]; pg = w["page"]; n1 = int((pg+1.6)*44100); N = int((w["length"]+2)*SR); bus = {}; notes = []; done = [0]
    def cut(x, t): a = int((t-PRE)*44100); y = np.zeros((n1, 2), np.float32); b = x[max(0, a):max(0, a+n1)]; o = max(0, -a); y[o:o+len(b)] = b[:n1-o]/16000.; return y
    def one(p):
        if stop(): raise InterruptedError
        d = {k: cut(v, p["start"]) for k, v in st.items()}; d["page"] = pg; d["orig"] = sum(d[k] for k in st)
        try: s = None if np.abs(d["orig"]).max() < .004 else rebuild.song_from(dict(p, length=0), d, "")
        except (ValueError, IndexError) as e: s = None; print("a piece of the song couldn't be rebuilt at", p["start"], repr(e), file=sys.stderr)
        done[0] += 1; say(done[0]/len(P), f"Rebuilding the whole song, piece {done[0]} of {len(P)}"); return s
    with ThreadPool(min(8, power.hands())) as pool: res = pool.map(one, P, 1)
    for p, s in zip(P, res):
        if not s: continue
        step = pg/(16*p["bars"]); sh = object.__new__(real.Film); sh.step, sh.page = step, pg
        for l in s["layers"]:
            r = l["role"]; x = l["syn"][:int(pg*SR)+int(.05*SR)].astype(np.float32).copy(); t = int(.05*SR); x[-t:] *= np.linspace(1, 0, t)[:, None]; a = int(p["start"]*SR); x = x[max(0, -a):]; a = max(0, a); b = bus.setdefault(r, np.zeros((N, 2), np.float32)); x = x[:N-a]; b[a:a+len(x)] += x
            sh.fine_cap = 220
            for (xx, y, t0, d, v), m in zip(sh.curve(l), l.get("M") or [None]*len(l["v"])): notes.append((p["start"]+t0, d, r, p["start"]+xx[::4]*pg, y[::4], int((m[1].max(0) > m[1].max()*.0015).sum()) if m else 1))
    return bus, sorted((n for n in notes if n[0] > -.05), key=lambda n: n[0])

# ---------- small sounds ----------
def sine(f, d, g=None):
    n = int(d*SR); f = np.broadcast_to(np.asarray(f, float), (n,)); x = np.sin(TAU*np.cumsum(f)/SR)*np.sqrt(120/np.maximum(f, 120))**.6; return edge(np.stack([x, x], 1), .03, .08)
def some_waves(l, idx, K, step, t0, d):
    """a part with only its first K waves"""
    x = np.zeros((int((d+.3)*SR), 2))
    for i in idx:
        s, q, *_ = l["notes"][i]; T, A, P = l["M"][i]; a = int((s*step-t0)*SR); y = rebuild.tone((T, A[:, :K], P), q*step, 0)
        if a >= 0: y = y[:len(x)-a]; x[a:a+len(y)] += y[:, None]
    return edge(x[:int(d*SR)], .003, .05)

class Story:
    """a list of moments: what is said, what is heard and what is drawn"""
    def __init__(self): self.M = []; self.chap = []; self.now = ("", "#ffd166")
    def chapter(self, name, col="#ffd166"): self.chap.append((len(self.M), name)); self.now = (name, col)
    def add(self, text, draw, demo=None, hold=.35, speed=1.05, over=None, cap=None): self.M.append(dict(over=over, text=text, draw=draw, demo=demo, hold=hold, speed=speed, cap=cap, chap=self.now, first=bool(self.chap) and self.chap[-1][0] == len(self.M)))

def how_i_made(song, W_, R, title, wave="short", jokes=None, V=None):
    """the preset. Every number in the script is measured from this song"""
    jokes = jokes or {k: v[0] for k, v in J.SPARE.items()}; V = V or variety.Choice(); bus, notes = W_; st = Story(); L = song["layers"]; page = song["page"]; step = page/(16*song["bars"]); n = len(L); bar = page/song["bars"]; mix = sum(l["syn"][:int(page*SR)] for l in L); mix = mix+S.reverb(mix*.6, sec=1.1, wet=.08); D = page if page > 6 else 2*page; loop = lambda x, d: np.concatenate([x[:int(page*SR)]]*int(np.ceil(d/page)+1))[:int(d*SR)]; num_words = {1: "One", 2: "Two", 3: "Three", 4: "Four", 5: "Five", 6: "Six"}
    cut = min(song["bars"], 4 if bar*4 <= 9 else 2); allset = list(range(n)); tot = len(notes); waves = sum(x[5] for x in notes)
    have = {l["role"]: i for i, l in enumerate(L)}; kinds = dict(all=allset, voice=[have["lead"]] if "lead" in have else [], beat=[have[r] for r in ("kick", "hat") if r in have], bass=[have["bass"]] if "bass" in have else [])
    heard, said = V.pick("opening", [o for o in variety.OPENINGS if kinds[o[0]]] or variety.OPENINGS[:1]); first = kinds[heard] or allset
    snd = loop(mix, min(D, 8)) if heard == "all" else level(loop(sum(L[i]["syn"][:int(page*SR)] for i in first), min(D, 8)), -18)
    st.chapter("How it sounds"); st.add(None, dict(k="roll", on=first, title=[title, V.pick("card", ["made with maths", "built from waves", "in equations", "rebuilt with algebra"])]), edge(snd, .005, .3), hold=0.)
    for line in said: st.add(line.format(t=title, notes=f"{tot:,}"), dict(k="roll", on=[], ghost=allset))
    t = next((l for l in L if l.get("M")), None); fav = int(np.bincount([x[2] for x in t["notes"]]).argmax()) if t else 69; f0 = HZ(fav); f0 = f0*2 if f0 < 180 else f0; fp = 69+12*np.log2(f0/440)
    if wave == "full":
        st.chapter("One wave"); st.add("Start with the simplest sound there is. One wave, going up and down.", dict(k="wave", f=(f0, f0)), sine(f0, 2.4)*.8)
        m = int(3.4*SR); g = f0*2**(np.interp(np.linspace(0, 1, m), [0, .15, .45, .6, .9, 1], [0, 0, 1, 1, -.7, -.7])); st.add("Make it wiggle faster, and the note goes up. Slower, and it goes down.", dict(k="wave", f=(f0, f0), glide=g), sine(g, 3.4)*.8)
        st.add(f"{int(round(f0))} wiggles a second is the note {NOTE(fp)}."+(f" And {title} uses that note a lot." if t else ""), dict(k="wave", f=(f0, f0), label=f"{f0:.0f} waves a second = {NOTE(fp).replace(' sharp', '♯').replace(' flat', '♭')}"), sine(f0, 1.6)*.8)
    elif wave == "short": st.chapter("One wave"); st.add(V.line("one_wave"), dict(k="wave", f=(f0, f0)), sine(f0, 2.6)*.8)
    order = ["First, ", "Next, ", "Now, ", "Then, ", "Then, ", "Last, "]; sung = next((j for j, l in enumerate(L) if l["role"] == "lead"), None)
    seen = 0
    for i, l in enumerate(L):
        r = l["role"]; name = THE[r]; st.chapter(name[4:].capitalize(), E.COL[r]); lead = order[-1] if i == n-1 and n > 2 else order[i]; full = l["syn"][:int(page*SR)]; whole_ = dict(k="roll", on=[i])
        if l.get("M"):
            c = [sum(1 for x in l["notes"] if b*16-.3 <= x[0] < (b+cut/2)*16-.3) for b in range(0, max(1, song["bars"]-cut//2+1))]; b0 = int(np.argmax(c)); d = max(1, cut//2)*bar; t0 = b0*bar; idx = [k for k, x in enumerate(l["notes"]) if t0-.05 <= x[0]*step < t0+d-.05] or [0]; t0 = min(t0, l["notes"][idx[0]][0]*step)
            K = max(l["M"][k][1].shape[1] for k in idx); a = np.zeros(max(K, 12)); [a.__setitem__(slice(0, l["M"][k][1].shape[1]), a[:l["M"][k][1].shape[1]]+l["M"][k][1].sum(0)) for k in idx]; a = a/a.max(); K = int((a > .004).sum()); a1 = a/max(a[0], 1e-6); ov = lambda q, **z: dict(k="tone", i=i, K=q, a=a, idx=idx, t0=t0, d=d, **z); demo = lambda q: level(some_waves(l, idx, q, step, t0, d), -20)
            many = len(l["notes"]); low = min(x[2] for x in l["notes"]); together = max(sum(1 for y in l["notes"] if y[0] <= x[0]+.01 < y[0]+y[1]) for x in l["notes"])
            if r == "pluck": st.add(V.line("tune", lead=lead, name=name, many=many), ov(1), demo(1)); st.add(jokes["tune"], ov(1), hold=.6)
            elif r == "pad": st.add(V.line("pad", lead=lead, name=name, together=together), ov(1), demo(1)); st.add(jokes["chords"], ov(1), hold=.6)
            elif r == "bass": st.add(V.line("bass", lead=lead, name=name, hz=f"{HZ(low):.0f}")+" "+jokes["bass"], ov(1), demo(1))
            else: st.add(f"{lead}{name}. {jokes['lead']} "+V.line("lead_end"), ov(1), demo(1))
            if K >= 2:
                pc = int(round(a1[1]*100)); how = f"{pc} percent as loud as the first" if pc < 97 else "just as loud as the first" if pc < 104 else "even louder than the first"; st.add(V.line("second", how=how), ov(2), demo(2))
            if K >= 5: st.add(V.pick(f"five{seen}", variety.LINES["five"][seen % 4:]+variety.LINES["five"][:seen % 4]), ov(5), demo(5))
            seen += 1; fall = 0
            if r == "bass": fall = int(round(np.median([max(0, l["M"][k][2][0]-np.median(l["M"][k][2][len(l["M"][k][2])//2:])) for k in idx])))
            if K > 5: st.add(V.line("many", K=K, name=name), dict(k="tone", i=i, K=K, a=a, idx=idx, t0=t0, d=d), level(full[int(t0*SR):int((t0+d)*SR)], -20))
            if fall >= 5: st.add(V.line("drop", fall=fall), dict(k="roll", on=[i]))
            line = V.line("plays", name=name) if r != "pad" else V.line("plays_pad"); snd = level(loop(full, min(D, 6*bar)), -20)
            if r in ("pluck", "pad") and sung is not None and sung < i:          # thin on their own, so the robot singer, already built, stays underneath
                line += " "+V.line("company"); snd = level(snd+level(loop(L[sung]["syn"][:int(page*SR)], min(D, 6*bar)), -19), -18.5); whole_ = dict(k="roll", on=[i, sung])
            st.add(line, whole_, edge(snd, .005, .1), cap="eq")
        elif r == "kick":
            f1, dr, c = l["sweep"]; ft = int(f1+dr); q = np.linspace(0, 1, int(1.8*SR)); sw = f1+dr*np.exp(-c*q*.3)
            st.add(V.line("kick", lead=lead, name=name), dict(k="roll", on=[], ghost=[i]))
            if dr: st.add(f"It starts at {ft} waves a second and drops to {f1}. {jokes['kick']}", dict(k="wave", f=(ft, f1), glide=sw, label=f"{ft} to {f1} waves a second"), level(sine(sw, 1.8)*np.linspace(1, .25, len(q))[:, None], -19))
            else: st.add(f"It is {f1} waves a second, and it fades away almost at once.", dict(k="wave", f=(f1, f1), label=f"{f1} waves a second"), level(sine(f1, 1.2)*np.linspace(1, 0, int(1.2*SR))[:, None], -19))
            st.add(V.line("kick_full"), whole_, edge(level(loop(full, min(D, 16)), -19), .005, .1), cap="eq")
        else:
            z = np.random.default_rng(5).standard_normal((int(1.3*SR), 2)); z = level(E.hp(z, 900), -27); st.add(V.line("noise", lead=lead, name=name), dict(k="noise", fade=0), edge(z, .01, .05), hold=.15)
            h = np.zeros((int(2*bar if bar < 3 else bar)*SR+SR, 2)); u = np.arange(int(.25*SR))/SR; beat = bar/4; z2 = np.random.default_rng(6).standard_normal((len(u), 2)); nh = int(len(h)/SR/beat)
            for q in range(nh): b = int(q*beat*SR); y = z2[:len(h)-b]*np.exp(-u[:len(h)-b]*l["rate"])[:, None]; h[b:b+len(y)] += y
            st.add(V.line("fade"), dict(k="noise", fade=l["rate"], beat=beat), edge(level(E.hp(h[:int(nh*beat*SR)], 900), -27), .002, .05)); st.add(V.line("hits"), whole_, edge(level(loop(full, min(D, 16)), -23), .005, .1), cap="eq")
    if notes:                                                          # the parts arrive one by one while the song plays on from the top, then it carries on to the end
        a = max(0, min(x[0] for x in notes)-.5); z = R["whole"]["length"]; loud = np.abs(sum(bus.values())[:int(z*SR)]).max(1); q = np.flatnonzero(loud > .03*loud.max()); z = min(z, q[-1]/SR+1) if len(q) else z          # no silent tail
        def enters(x):
            h = SR//2; e = np.sqrt((x[:len(x)//h*h].reshape(-1, h*2)**2).mean(1)); on = np.flatnonzero(e > .2*np.percentile(e, 95)); return max(a, on[0]*.5) if len(on) else z
        first = {r: enters(x) for r, x in bus.items()}; order = sorted(bus, key=lambda r: (first[r], ["lead", "kick", "hat", "bass", "pluck", "pad"].index(r))); K = len(order); tq = cut*bar; join = [0.]
        for r in order[1:]: join.append(max(join[-1]+tq, first[r]-a-.2))
        if join[-1] > .6*(z-a): join = [k*tq for k in range(K)]
        i0, i1 = int(a*SR), int(z*SR); ramp = lambda t: np.clip((np.arange(i1-i0)/SR-t)/.04+1, 0, 1)[:, None] if t > 0 else 1.; m = sum((bus[r][i0:i1]*ramp(t) for r, t in zip(order, join))); m = (m+S.reverb(m*.6, sec=1.1, wet=.08))[:i1-i0]
        full = 10**((-17-rebuild.rms(m[int(join[-1]*SR):]))/20); at, g = [], []
        for k in range(K):                                              # a lone part is turned up a bit, and it settles as the others arrive
            end = join[k+1] if k < K-1 else (i1-i0)/SR; gk = full if k == K-1 else min(full*3.5, 10**((-20+3*k/max(1, K-1)-rebuild.rms(m[int(join[k]*SR):int(end*SR)]))/20)); at += [join[k], max(join[k], end-.15)]; g += [gk, gk]
        m = m*np.interp(np.arange(len(m))/SR, at, g)[:, None]; T = int(join[-1]*SR); joins = {r: a+t for r, t in zip(order, join)}; many_ = str(num_words.get(K, K)).lower(); line_ = V.line("together", count=many_); said = [(.3, line_[0].upper()+line_[1:]+f" First, {THE[order[0]]}.")]+[(t+.1, f"In comes {THE[r]}.") for r, t in zip(order[1:-1], join[1:-1])]; last = f"In comes {THE[order[-1]]}. " if K > 1 else ""
        if K > 1: st.chapter("Putting it together"); st.add(None, dict(k="song", a=a, joins=joins), edge(m[:T], .02, .002), hold=0., over=said)
        st.chapter("The whole song"); st.add(None, dict(k="song", a=a+T/SR, joins=joins, video=True), edge(m[T:], .002, 1.5), hold=.3, over=last+V.line("whole", notes=f"{tot:,}"))
    st.chapter("The end"); st.add(V.line("bye", t=title, notes=f"{tot:,}", waves=f"{int(float(f'{waves:.2g}')):,}")+" "+V.line("ask"), dict(k="end", facts=[f"{tot:,} notes", f"{int(float(f'{waves:.2g}')):,} waves", f"{max(n, len(bus))} equations", "the whole song, rebuilt"]), hold=2.5); return st

# ---------- sound: voice, demos and a quiet bed under the talking ----------
def sound_track(st, song, wav, voice, say, tmp, real_song=None):
    lines = [dict(say=m["text"], speed=m["speed"]) for m in st.M if m["text"]]; V = {}
    if voice:
        if not os.path.exists(VOICE): raise ValueError("The narrator isn't installed on this PC. Choose words on screen only.")
        json.dump(lines, open(os.path.join(tmp, "lines.json"), "w", encoding="utf8")); p = subprocess.run([VOICE, os.path.join(HERE, "speak.py"), os.path.join(tmp, "lines.json"), tmp], capture_output=True, text=True, stdin=subprocess.DEVNULL, creationflags=NOWIN, env=dict(os.environ, OMP_NUM_THREADS="3"))
        if p.returncode: raise ValueError("The narrator couldn't read the script. Choose words on screen only.")
        for i in range(len(lines)): x, r = sf.read(os.path.join(tmp, f"line{i:03d}.wav")); g = np.abs(x) > .01; b = np.flatnonzero(g); x = x[max(0, b[0]-480):b[-1]+1500]; V[i] = level(E.hp(resample_poly(x, SR, r)[:, None], 70), -18.5)
    t = 0.; k = 0; bits = []
    for m in st.M:
        m["t"] = t; m["say"] = 0.; g = .30 if m["first"] else .12
        if m["text"]:
            t += g; v = V.get(k); k += 1; m["v0"] = t; m["say"] = len(v)/SR if v is not None else max(1.8, len(m["text"].split())/2.8+.35*len(re.findall(r"[.?!](?:\s|$)", m["text"]))); bits.append((t, np.repeat(v, 2, 1), "v")) if v is not None else None; t += m["say"]
        m["d0"] = t+(.22 if m["text"] else 0); read = t; m["keep"] = False
        if not voice and m["text"] and m["demo"] is not None: m["keep"] = True; m["d0"] = max(m["v0"]+.5, t-.75*len(m["demo"])/SR)      # nobody is talking, so the sound can start while people read
        t = m["d0"]
        if m["demo"] is not None: bits.append((t, m["demo"], "d")); t += len(m["demo"])/SR
        m["end"] = t = max(t, read if m["keep"] else 0)+m["hold"]
    N = int((t+.3)*SR); out = np.zeros((N, 2), np.float32)
    for a, x, k in bits: a = int(a*SR); x = x[:N-a]; out[a:a+len(x)] += x
    if real_song is not None and len(real_song) > SR:
        gate = np.ones(N, np.float32)
        for a, x, k in bits:
            if k == "d": gate[max(0, int((a-.3)*SR)):int(a*SR)+len(x)+int(.2*SR)] = 0
        ramp = int(.3*SR); c = np.cumsum(np.r_[np.full(ramp//2, gate[0]), gate, np.full(ramp-ramp//2, gate[-1])], dtype=np.float64); gate = ((c[ramp:]-c[:-ramp])/ramp).astype(np.float32)[:N]
        at = np.cumsum(gate > 0)-1                                          # it only moves on while you can hear it, so it carries on where it left off
        bed = level(real_song, -25); out += bed[at % len(bed)]*gate[:, None]
    return S.master(out, wav), t+.2

# ---------- picture ----------
X0, X1, Y0, Y1 = 110, 1810, 170, 740
class Film:
    def __init__(self, st, song, W_, total, title):
        self.st, self.song, self.total = st, song, total; self.L = L = song["layers"]; self.page = song["page"]; self.step = self.page/(16*song["bars"]); self.bus, self.N = W_; self.cache = {}; self.back = {}
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32); v = np.clip(1-np.hypot((xx-960)/1150, (yy-460)/760), 0, 1)[..., None]; glow_, edge_ = song.get("look") or variety.LOOKS[0]; self.BG = (np.array(edge_)+v*np.array(glow_)).astype(np.uint8)
        sh = object.__new__(real.Film); sh.step, sh.page = self.step, self.page; self.C = [[(x*self.page, y, s, d) for x, y, s, d, v in sh.curve(l)] for l in L]; self.eq = [words(l["eq"], 50, maxw=1500, maxh=150) for l in L]; self.grid = self.lines(); self.dim = [self.roll_dim(i) for i in range(len(L))]
        ps = [n[4].mean() for n in self.N if n[2] not in ("hat", "kick")]; self.title = title; self.tt = [m["end"] for m in st.M]; self.starts = np.array([n[0] for n in self.N]) if self.N else np.zeros(0); self.first = [st.M[i]["t"] for i, _ in st.chap]; self.caps = [self.captions(m) for m in st.M]
        self.words_ = {}; [self.w(x["chap"][0], 40, x["chap"][1], "Cambria") for x in st.M]
    def w(self, t, size, col="#f4efe2", fam="Segoe UI", maxw=1600):
        k = (t, size, col, fam, maxw)
        if k not in self.cache: self.cache[k] = words(t, size, col, fam, maxw)
        return self.cache[k]
    def captions(self, m):
        if m.get("over"):
            o = m["over"] if isinstance(m["over"], list) else [(.1, m["over"])]; return [(m["d0"]+t, m["d0"]+min(t+4.5, o[k+1][0] if k+1 < len(o) else t+4.5), text) for k, (t, text) in enumerate(o)]
        if not m["text"]: return []
        parts = []
        for s in re.split(r"(?<=[.?!])\s+", m["text"]):
            while len(s) > 74: c = s.rfind(",", 25, 74); c = c+1 if c > 0 else s.rfind(" ", 0, 74); parts.append(s[:c].strip()); s = s[c:].strip()
            parts.append(s)
        z = sum(len(p)+6 for p in parts); t = m["v0"]; o = []
        for p in parts: d = m["say"]*(len(p)+6)/z; o.append((t, t+d, p)); t += d
        return o
    def y(self, p): return Y1-(np.asarray(p, float)-20)/88*(Y1-Y0)
    def lines(self):
        im = np.zeros_like(self.BG); c = (58, 43, 35); b = self.song["bars"]
        for k in range(b*4+1): x = int(X0+(X1-X0)*k/(b*4)); (k % 4 == 0 or b <= 8) and cv2.line(im, (x, Y0), (x, Y1), c, 2 if k % 4 == 0 else 1)
        for p in range(24, 109, 12): q = int(self.y(p)); cv2.line(im, (X0, q), (X1, q), c, 1)
        return im
    def roll_dim(self, i):
        im = np.zeros_like(self.BG); c = COL[self.L[i]["role"]]
        for x, y, *_ in self.C[i]: E.line(im, np.stack([X0+x/self.page*(X1-X0), self.y(y)], 1), c*.34, 2)
        return im
    def roll(self, im, glow, on, tp, ghost=()):
        k = tuple(sorted(set(on) | set(ghost)))
        if k not in self.back:                                                         # the background with these parts on it, put together once
            b = cv2.add(self.BG, self.grid)
            for i in k: b = cv2.add(b, self.dim[i])
            self.back[k] = b
        im = self.back[k].copy()
        if tp is None:                                                                 # while the narrator talks, a soft light passes over the notes
            x = X0+(self.t*.14 % 1)*(X1-X0+500)-250; a, b = int(max(X0, x-230)), int(min(X1, x+230))
            if b > a+2: g = np.cos((np.arange(a, b)-x)/230*np.pi/2).clip(0)[None, :, None]*1.5; z = sum(self.dim[i][Y0:Y1, a:b].astype(np.float32) for i in set(on) | set(ghost)); im[Y0:Y1, a:b] = np.clip(im[Y0:Y1, a:b]+z*g, 0, 255).astype(np.uint8) if len(set(on) | set(ghost)) else im[Y0:Y1, a:b]
            return im
        for i in on:
            c = COL[self.L[i]["role"]]
            for x, y, s, d in self.C[i]:
                if s > tp: continue
                j = max(2, int(np.searchsorted(x, tp))); P = np.stack([X0+x[:j]/self.page*(X1-X0), self.y(y[:j])], 1); live = tp <= s+d; f = 1. if live else max(0, 1-(tp-s-d)/.5); E.line(im, P, c*(.62+.38*f), 4 if live else 3)
                if f > 0: E.line(glow, P/4, c*f*.8, 2)
                if live: E.dot(im, P[-1], 9, (255, 255, 255)); E.dot(glow, P[-1]/4, 7, c)
        x = int(X0+tp/self.page*(X1-X0)); cv2.line(im, (x, Y0), (x, Y1), (150, 140, 130), 2, cv2.LINE_AA); return im
    def d_roll(self, im, glow, m, q, on_):
        z = m["draw"]; on = z["on"]
        if z.get("sched"): on = [i for i in on if q >= z["sched"][i]-1e-3]
        im = self.roll(im, glow, on if on_ else [], q % self.page if on_ else None, z.get("ghost", []) or ([] if z.get("sched") else z["on"]))
        if z.get("title"): cv2.rectangle(im, (0, 330), (W, 610), (22, 14, 10), -1) if q < 2.6 else None; a = 1. if q < 2.6 else 0; a and (put(im, self.w(z["title"][0], 130, "#ffffff", "Cambria"), 960, 430, a, 1, "c"), put(im, self.w(z["title"][1], 76, "#ffd166", "Cambria"), 960, 545, a, 1, "c"))
        if z.get("sched") and on_: x = 960-150*(len(z["on"])-1); [put(im, self.w(THE[self.L[i]["role"]][4:], 34, E.COL[self.L[i]["role"]]), x+300*k, 800, 1. if i in on else .22, 1, "c") for k, i in enumerate(z["on"])]
        if m["cap"] == "eq": put(im, self.eq[z["on"][0]], 960, 830, min(1, max(0, (q+m["say"])/.4)) if not on_ else 1, 1, "c")
        return im
    def d_wave(self, im, glow, m, q, on_):
        """a dot going round a circle draws the wave"""
        z = m["draw"]; g = z.get("glide"); f = np.asarray(g) if g is not None else np.array([z["f"][0]]); at = lambda t: f[np.clip((np.asarray(t)*SR).astype(int), 0, len(f)-1)]; base = max(z["f"][0], 1); tt = np.linspace(max(0, q)-3., max(0, q), 900); u = np.linspace(-3., 0, 900); rate = at(np.maximum(tt, 0))/base*1.15; ph = np.cumsum(rate)*(u[1]-u[0])*TAU; full = q if on_ else self.t-m["t"]; ph = ph-ph[-1]+(TAU*1.15*(m["d0"]-m["t"]) if on_ else 0)+(TAU*1.15*full if g is None or not on_ else TAU*1.15*float(np.interp(q, np.arange(0, len(f), 480)/SR, np.cumsum(f[::480])*.01)/base))
        cx, cy, R = 400, 455, 190; c = COL["pluck"]; cv2.circle(im, (cx, cy), R, (80, 62, 50), 2, cv2.LINE_AA); a = ph[-1]; p = np.array([cx+R*math.cos(a), cy-R*math.sin(a)]); y = cy-R*np.sin(ph[::-1]); x = 680+np.linspace(0, 1130, 900); P = np.stack([x, y], 1); E.line(im, P, c, 5); E.line(glow, P/4, c*(.8 if on_ else .3), 2); cv2.line(im, (cx, cy), tuple(int(v) for v in p), (150, 140, 130), 2, cv2.LINE_AA); cv2.line(im, tuple(int(v) for v in p), (680, int(y[0])), (90, 72, 60), 1, cv2.LINE_AA); E.dot(im, p, 13, (255, 255, 255)); E.dot(glow, p/4, 9, c); put(im, self.w(r"$y = \sin\,\omega t$", 60, "#ffd166"), 1245, 740, 1, 1, "c")
        if z.get("label"): put(im, self.w(z["label"], 48, "#ffffff"), 960, 836, 1, 1, "c")
        return im
    def d_tone(self, im, glow, m, q, on_):
        """left: the shape of one wiggle, right: how loud each wave is, below: the notes as they play"""
        z = m["draw"]; c = COL[self.L[z["i"]]["role"]]; K = z["K"]; a = z["a"]; e = min(1, max(0, (self.t-m["t"])/.6)); e = 1-(1-e)**3; prev = {1: 1, 2: 1, 5: 2}.get(K, 5); u = np.linspace(0, 2, 1000); w = lambda n: sum(a[k]*np.sin(TAU*(k+1)*(u-self.t*.25)) for k in range(min(n, len(a)))); y = w(prev)*(1-e)+w(K)*e; y = y/np.abs(y).max()*150; P = np.stack([X0+u/2*780, 330-y], 1); cv2.line(im, (X0, 330), (X0+780, 330), (70, 54, 44), 1); E.line(im, P, c, 5); E.line(glow, P/4, c*(.8 if on_ else .35), 2); nb = min(24, max(8, len(a))); bw = 780/nb
        for k in range(nb):
            v = a[k] if k < len(a) else 0; h = 290*math.sqrt(v); s = 1. if k < prev else e if k < K else 0; x = int(1030+k*bw); cv2.rectangle(im, (x, 480), (int(x+bw*.72), int(480-max(3, h))), tuple(c*.20), -1); s and cv2.rectangle(im, (x, 480), (int(x+bw*.72), int(480-max(3, h*s))), tuple(c), -1)
        put(im, self.w("the shape of one note", 26, "#b9b5aa"), X0+390, 515, 1, 1, "c"); put(im, self.w(f"{K} wave{'s' if K > 1 else ''}, and how loud each one is", 26, "#b9b5aa"), 1420, 515, 1, 1, "c"); L = self.C[z["i"]]; ys = np.concatenate([L[k][1] for k in z["idx"]]); lo, hi = ys.min()-1, ys.max()+1
        for k in z["idx"]:
            x, y, s, d = L[k]; P = np.stack([X0+(x-z["t0"])/z["d"]*(X1-X0), 720-(y-lo)/(hi-lo)*165], 1); P = P[P[:, 0] <= X1+20]
            if len(P) < 2: continue
            E.line(im, P, c*.34, 3); r = q+z["t0"]
            if on_ and s <= r: j = max(2, int(np.searchsorted(x, r))); live = r <= s+d; E.line(im, P[:j], c, 5 if live else 4); live and (E.line(glow, P[:j]/4, c, 2), E.dot(im, P[min(j, len(P))-1], 9, (255, 255, 255)))
        A = [(num(a[k]/max(a[0], 1e-6)) if a[k]/max(a[0], 1e-6) < .995 or a[k]/max(a[0], 1e-6) > 1.05 else "")+r"\sin\,"+(str(k+1) if k else "")+r"\omega t" for k in range(min(K, 5))]; A = [x for x in A if not x.startswith(".00")]; put(im, self.w("$y = "+" + ".join(A).replace("nan", "0")+(r" + \cdots" if K > 5 else "")+"$", 50, E.COL[self.L[z["i"]]["role"]], maxw=1650), 960, 830, 1, 1, "c"); return im
    def d_noise(self, im, glow, m, q, on_):
        z = m["draw"]; c = COL["hat"]; r = np.random.default_rng(int(self.t*FPS) if not z["fade"] else 3); x = np.linspace(X0, X1, 1300); y = r.uniform(-1, 1, 1300)
        if z["fade"]: tt = np.linspace(0, 4*z["beat"], 1300); y = y*np.exp(-(tt % z["beat"])*max(6, z["rate"] if "rate" in z else z["fade"]*.35))
        P = np.stack([x, 455-y*(230 if on_ else 120)], 1); E.line(im, P, c, 2); E.line(glow, P/4, c*.5, 1)
        if z["fade"] and on_: X = int(X0+(q % (4*z["beat"]))/(4*z["beat"])*(X1-X0)); cv2.line(im, (X, Y0), (X, Y1), (170, 160, 150), 2, cv2.LINE_AA)
        put(im, self.w(r"$y = \xi(t)$" if not z["fade"] else rf"$y = e^{{-{z['fade']:.0f}t}}\,\xi(t)$", 60, E.COL["hat"]), 960, 830, 1, 1, "c"); return im
    def d_song(self, im, glow, m, q, on_):
        z = m["draw"]; now = z.get("a", 0)+max(0, q) if on_ else max(0, self.N[0][0]-.5)-(m["end"]-self.t)*.25; span = 9.; ph = .38; px = (X1-X0+220)/span; xx = lambda t: 0+(t-now)*(W/span)+ph*W; bt = self.page/self.song["bars"]; b = math.floor((now-ph*span)/bt)
        for k in range(b, b+int(span/bt)+3): x = int(xx(k*bt+(self.song.get("start0", 0) % bt))); 0 <= x < W and cv2.line(im, (x, Y0-20), (x, Y1), (58, 43, 35), 1)
        lit = {}; i0 = int(np.searchsorted(self.starts, now-ph*span-9)); i1 = int(np.searchsorted(self.starts, now+(1-ph)*span))
        for s, d, r, x, y, _ in self.N[i0:i1]:
            joins = z.get("joins", {})
            if s+d < now-ph*span or joins.get(r, 0) > now: continue
            c = COL[r]; P = np.stack([xx(x), self.y(y)], 1); f = 0 if s > now else 1. if now <= s+d else max(0, 1-(now-s-d)/.6)
            E.line(im, P, c*(.30 if s > now else .55), 2 if r in ("hat", "pad") else 3)
            if s <= now:
                j = max(2, int(np.searchsorted(x, now))); f and (E.line(im, P[:j], c*(.55+.45*f), 4), E.line(glow, P[:j]/4, c*f*.8, 2)); lit[r] = max(lit.get(r, 0), f)
                if now <= s+d: E.dot(im, P[min(j, len(P))-1], 9, (255, 255, 255)); E.dot(glow, P[min(j, len(P))-1]/4, 7, c)
        cv2.line(im, (int(ph*W), Y0-20), (int(ph*W), Y1), (150, 140, 130), 2, cv2.LINE_AA); joins = z.get("joins", {}); R_ = sorted((r for r in ("pluck", "pad", "lead", "bass", "hat", "kick") if r in self.bus), key=lambda r: joins.get(r, 0)); x = 960-150*(len(R_)-1)
        for k, r in enumerate(R_): put(im, self.w(THE[r][4:], 34, E.COL[r]), x+300*k, 800, .12 if joins.get(r, 0) > now else .3+.7*lit.get(r, 0), 1, "c")
        if on_:
            e = [i for i, l in enumerate(self.L)]; i = e[int(q/8) % len(e)]; f = min(1, (q % 8)/.4, (8-q % 8)/.4)
            if joins and now < max(joins.values())+6: new = max((i for i, l in enumerate(self.L) if joins.get(l["role"], 0) <= now), key=lambda i: joins.get(self.L[i]["role"], 0), default=i); i, f = new, min(1, (now-joins.get(self.L[new]["role"], 0))/.4+(joins.get(self.L[new]["role"], 0) <= z["a"]))
            f > 0 and not self.talking and put(im, self.eq[i], 960, 915, f, 1, "c"); L_ = self.song["whole_len"]; cv2.rectangle(im, (X0, 1030), (X1, 1036), (60, 46, 38), -1); cv2.rectangle(im, (X0, 1030), (int(X0+(X1-X0)*min(1, now/L_)), 1036), (102, 209, 255), -1); not self.talking and put(im, self.w(f"{int(now//60)}:{int(now%60):02d}", 28, "#b9b5aa"), X1, 1000, 1, 1, "r")
        return im
    def d_end(self, im, glow, m, q, on_):
        t = self.t-m["t"]; put(im, self.w(self.title, 104, "#ffffff", "Cambria"), 960, 230, min(1, t/.4), 1, "c")
        for k, f in enumerate(m["draw"]["facts"]): a = min(1, max(0, (t-.8-k*1.1)/.35)); a and put(im, self.w(f, 66, ["#ffd166", "#4cc9f0", "#7ee6a1", "#ff5f6d"][k % 4], "Cambria"), 960, 390+k*105, a, 1, "c")
        return im
    def frame(self, t, under=None):
        import copy; F = copy.copy(self); F.t = t; i = min(len(self.tt)-1, int(np.searchsorted(self.tt, t, side="right"))); m = self.st.M[i]; q = t-m["d0"]; on_ = m["demo"] is not None and q >= 0; F.talking = any(a <= t < b for a, b, _ in self.caps[i]); im = (self.BG if under is None else under).copy(); glow = np.zeros((H//4, W//4, 3), np.uint8); im = getattr(F, "d_"+m["draw"]["k"])(im, glow, m, q, on_)
        if glow.any(): im = cv2.add(im, cv2.resize(E.shine(glow, 12), (W, H), interpolation=cv2.INTER_LINEAR))
        if m["draw"]["k"] != "end" and not m["draw"].get("title"): put(im, self.w(m["chap"][0], 48, m["chap"][1], "Cambria"), X0, 90, 1, 1); put(im, self.w(self.title, 28, "#8f97a8"), X1, 90, 1, 1, "r")
        for a, b, s in self.caps[i]:
            if a <= t < b or (m["keep"] and b == self.caps[i][-1][1] and t >= b) or (b == self.caps[i][-1][1] and b <= t < m["d0"]+(.8 if m["demo"] is not None and m["cap"] is None else 0)+(m["hold"] if m["demo"] is None else 0)): put(im, self.w(s, 50, "#ffffff"), 960, 965, 1, 1, "c")
        g = min(1, (self.total-t)/.4); return im if g >= 1 else (im*max(0, g)).astype(np.uint8)

def short_title(t):
    """the name a narrator would say: no brackets, no artist"""
    q = re.sub(r"\s*[(\[][^)\]]*[)\]]", "", t).strip(); q = q.split(" - ")[-1].strip(); return q or t

def make(R, js, title, out, voice=False, credit=None, wave="short", say=lambda f, t: None, stop=lambda: False, back=None):
    """R and js come from listen.py in whole mode. Writes out.mp4 and a text file with the chapters"""
    t0 = time.time(); song = rebuild.song_from(R, js+".npz", title); song["whole_len"] = R["whole"]["length"]; song["start0"] = R["start"]; W_ = whole(R, js+".whole.npz", lambda f, t: say(.02+.33*f, t), stop); V = variety.Choice(); order = V.pick("order", variety.ORDERS); song["layers"] = sorted(song["layers"], key=lambda l: order.index(l["role"])); song["look"] = V.pick("look", variety.LOOKS)      # no two videos in a row built or coloured alike
    L = song["layers"]; notes = W_[1]; low = min((x[2] for l in L if l["role"] == "bass" for x in l["notes"]), default=None)
    facts = f"{R['bpm']:.0f} beats a minute, {len(notes):,} notes, parts: {', '.join(THE[l['role']][4:] for l in L)}"+(f", lowest bass note {HZ(low):.0f} waves a second" if low else "")
    wrote, who = J.write(title, facts, [k for k, r in (("tune", "pluck"), ("chords", "pad"), ("bass", "bass"), ("lead", "lead"), ("kick", "kick")) if any(l["role"] == r for l in L)], lambda t: say(.36, t))
    say(.36, "Writing the story"); st = how_i_made(song, W_, R, title, wave, dict({k: v[0] for k, v in J.SPARE.items()}, **wrote), V)
    raw = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-i", js[:-5], "-vn", "-t", "600", "-f", "f32le", "-ac", "2", "-ar", str(SR), "-"], capture_output=True, creationflags=NOWIN).stdout; real_song = np.frombuffer(raw, np.float32).reshape(-1, 2); tmp = tempfile.mkdtemp(prefix="songgraphs-voice-")
    try: say(.37, "Recording the narrator" if voice else "Making the sound"); loud, total = sound_track(st, song, out+".wav", voice, say, tmp, real_song)
    finally: shutil.rmtree(tmp, ignore_errors=True)
    say(.44, "Drawing the video"); F = Film(st, song, W_, total, title); n = int(total*FPS); cv2.setNumThreads(1); from multiprocessing.pool import ThreadPool
    vid = None; show = next((m for m in st.M if m["draw"].get("video")), None)
    if back and show: say(.44, "Lining up your video"); vid = backdrop.Backdrop(back, W, H, FPS, backdrop.line_up(js[:-5], back))
    ff = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-i", out+".wav", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-threads", "2", "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-vf", "scale=out_color_matrix=bt709:out_range=tv", "-c:a", "aac", "-b:a", "320k", "-shortest", "-movflags", "+faststart", out+".mp4"], stdin=subprocess.PIPE, creationflags=NOWIN)
    try:
        with ThreadPool(power.hands()) as pool:
            for a in range(0, n, 32):
                if stop(): raise InterruptedError
                ks = range(a, min(n, a+32)); under = [None]*len(ks)
                if vid:
                    for j, k in enumerate(ks):
                        q = k/FPS-show["d0"]
                        if 0 <= q and k/FPS < show["end"]:
                            tv = q if vid.shift is None else show["draw"]["a"]+q+vid.shift; under[j] = backdrop.behind(F.BG, vid.get(tv), max(0, min(1, q/4, (show["end"]-k/FPS)/1.5)))
                for im in pool.map(lambda j: F.frame(ks[j]/FPS, under[j]), range(len(ks))): ff.stdin.write(im)
                say(.44+.55*a/n, "Drawing the video")
        ff.stdin.close(); assert ff.wait() == 0
    except BaseException: ff.kill(); raise
    finally: vid and vid.close()
    clock = lambda t: f"{int(t//60)}:{int(t%60):02d}"; chap = [(0. if k == 0 else st.M[i]["t"], c) for k, (i, c) in enumerate(st.chap)]
    titles = V.titles(t=title, notes=f"{len(notes):,}", parts=len(L)); V.save(); text = f"{titles[0]}\n(spare titles: {' / '.join(titles[1:])})\n\n"+"\n".join(f"{clock(t)} {c}" for t, c in chap)+"\n\nThe demos and the full play-through are made by equations, measured from the song. The real recording plays quietly between them.\n"+(credit+"\n" if credit else ""); open(out+".txt", "w", encoding="utf8").write(text); return dict(video=None if not vid else "matched" if vid.shift is not None else "unmatched", title_idea=titles[0], jokes=who, seconds=round(total, 1), took=round(time.time()-t0), loud=loud, chapters=[[round(t, 1), c] for t, c in chap], parts=[])
