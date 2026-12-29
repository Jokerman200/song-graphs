"""Three more kinds of long video, all made from measurements of the song:
level    the song drawn as a side-scrolling level that plays itself
climb    rebuilding the loudest loop from one beep upwards, with a progress bar from 0 to 100%
ranking  several songs rebuilt the same way and ranked by how close the maths gets
Plain Python. Every number on screen is measured; nothing is invented."""
import os, math, time, random, subprocess
import numpy as np, cv2, engine as E, rebuild, longform as L_, power, sound as S, variety
SR = E.SR; W, H, FPS = 1920, 1080, 30; NOWIN = 0x08000000 if os.name == "nt" else 0; TAU = 2*np.pi
THE, COL, rms, level_, edge = L_.THE, L_.COL, L_.rms, L_.level, L_.edge
WHITE, SOFT, GOLD = "#ffffff", "#b9b5aa", "#ffd166"

# ---------- shared ----------
_texts = {}
def text(im, t, size, x, y, col=WHITE, al=1., anchor="c", fam="Segoe UI", maxw=1700):
    k = (t, size, col, fam, maxw)
    if k not in _texts: _texts[k] = E.words(t, size, col, fam, maxw)
    if al > 0: E.put(im, _texts[k], x, y, min(1., al), 1, anchor)

def backdrop_colour(look):
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32); v = np.clip(1-np.hypot((xx-960)/1200, (yy-420)/800), 0, 1)[..., None]; glow, out = look
    return (np.array(out)+v*np.array(glow)*1.6).astype(np.uint8)

def real_audio(path, start=0., seconds=600):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-ss", f"{max(0, start):.3f}", "-i", path, "-vn", "-t", f"{seconds:.3f}", "-f", "f32le", "-ac", "2", "-ar", str(SR), "-"], capture_output=True, creationflags=NOWIN).stdout
    return np.frombuffer(raw, np.float32).reshape(-1, 2).astype(float)

class Show:
    """a video as a row of scenes: the sound of each, and a function that draws it at a time inside it"""
    def __init__(self): self.S = []; self.chap = []; self.t = 0.
    def chapter(self, name): self.chap.append((self.t, name))
    def add(self, seconds, draw, sound=None, at=0.):
        n = int(round(seconds*SR)); x = np.zeros((n, 2))
        if sound is not None and len(sound):
            a = int(at*SR); y = sound[:max(0, n-a)]; x[a:a+len(y)] += y
        self.S.append((self.t, n/SR, draw, x)); self.t += n/SR
    def make(self, out, say, stop, f0=.45):
        say(f0, "Making the sound"); mix = np.concatenate([s[3] for s in self.S]); mix[-int(.8*SR):] *= np.linspace(1, 0, int(.8*SR))[:, None]
        S.master(mix, out+".wav"); starts = np.array([s[0] for s in self.S]); n = int(self.t*FPS); cv2.setNumThreads(1); from multiprocessing.pool import ThreadPool
        def frame(k):
            t = k/FPS; i = max(0, int(np.searchsorted(starts, t, side="right"))-1); t0, d, draw, _ = self.S[i]; im = draw(t-t0, d)
            g = min(1, (self.t-t)/.5); return im if g >= 1 else (im*max(0, g)).astype(np.uint8)
        ff = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-i", out+".wav", "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-threads", "2", "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-vf", "scale=out_color_matrix=bt709:out_range=tv", "-c:a", "aac", "-b:a", "320k", "-shortest", "-movflags", "+faststart", out+".mp4"], stdin=subprocess.PIPE, creationflags=NOWIN)
        try:
            with ThreadPool(power.hands()) as pool:
                for a in range(0, n, 24):
                    if stop(): raise InterruptedError
                    for im in pool.map(frame, range(a, min(n, a+24))): ff.stdin.write(im)
                    say(f0+(.99-f0)*a/n, "Drawing the video")
            ff.stdin.close(); assert ff.wait() == 0
        except BaseException: ff.kill(); raise

def finish(show, out, titles, take, credit, note, t0):
    """the text file for the description, and what the app wants to know"""
    V = variety.Choice(); first = V.pick("title_"+titles[0][:12], titles); V.save(); spare = [x for x in titles if x != first][:2]
    clock = lambda t: f"{int(t//60)}:{int(t%60):02d}"; chap = [(0. if k == 0 else t, c) for k, (t, c) in enumerate(show.chap)]
    body = f"{first}\n(spare titles: {' / '.join(spare)})\n\n"+(take+"\n\n" if take else "")+"\n".join(f"{clock(t)} {c}" for t, c in chap)+f"\n\n{note}\n"+(credit+"\n" if credit else "")
    open(out+".txt", "w", encoding="utf8").write(body)
    return dict(title_idea=first, seconds=round(show.t, 1), took=round(time.time()-t0), loud=None, chapters=[[round(t, 1), c] for t, c in chap], parts=[])

def take_card(im, take, a=1.):
    """the creator's own words"""
    if not take or a <= 0: return
    cv2.rectangle(im, (260, 840), (1660, 990), (30, 22, 18), -1); cv2.rectangle(im, (260, 840), (272, 990), (102, 209, 255), -1)
    text(im, "My take", 26, 966, 872, GOLD, a); text(im, "“"+take+"”", 44, 966, 940, WHITE, a, maxw=1340)

def loop_of(song): n = int(song["page"]*SR); return sum(l["syn"][:n] for l in song["layers"])

# =================================================================== the level
PX, SPEED, GROUND, R = 520, 560., 790., 34

def events_from_loop(song, parts, seconds):
    """the loop's notes, over and over: role -> (start, length, pitch)"""
    page = song["page"]; step = page/(16*song["bars"]); ev = {}
    for l in song["layers"]:
        if l["role"] not in parts: continue
        ev[l["role"]] = sorted((k*page+s*step, max(.08, d*step), float(p)) for k in range(int(seconds/page)+2) for s, d, p, *_ in l["notes"])
    return ev

class World:
    """notes turned into ground, spikes, ledges, a ribbon and pillars"""
    def __init__(self, ev, length, look, loud=None):
        self.ev = ev; self.length = length; self.BG = backdrop_colour(look); self.loud = loud
        self.T = {r: np.array([e[0] for e in v]) for r, v in ev.items()}
        def span(r):
            p = [e[2] for e in ev.get(r, [])]; return (np.percentile(p, 3), max(np.percentile(p, 97), np.percentile(p, 3)+4)) if p else (40, 60)
        self.span = {r: span(r) for r in ("bass", "pluck", "pad", "lead")}
        floor = np.full(int((length+8)*50), GROUND)
        if "bass" in ev:
            lo, hi = self.span["bass"]; h = GROUND
            marks = [(e[0], GROUND-110*np.clip((e[2]-lo)/(hi-lo), 0, 1)) for e in ev["bass"]]; j = 0
            for k in range(len(floor)):
                while j < len(marks) and marks[j][0] <= k/50: h = marks[j][1]; j += 1
                floor[k] = h
        self.floor = np.convolve(floor, np.ones(5)/5, "same"); self.floor[:3] = self.floor[3]; self.floor[-3:] = self.floor[-4]
        rng = random.Random(7); self.stars = [(rng.random()*W, 120+rng.random()*330, rng.random()) for _ in range(46)]
    def ground(self, t): return self.floor[np.clip((np.asarray(t)*50).astype(int), 0, len(self.floor)-1)]
    def near(self, r, a, b):
        if r not in self.ev: return []
        i = int(np.searchsorted(self.T[r], a)); j = int(np.searchsorted(self.T[r], b)); return self.ev[r][i:j]
    def jump(self, t):
        h = 0.
        for k, *_ in self.near("kick", t-.19, t+.19): h = max(h, 165*max(0, 1-((t-k)/.19)**2))
        return h
    def ypos(self, r, p, top, bottom):
        lo, hi = self.span[r]; return bottom-(bottom-top)*float(np.clip((p-lo)/(hi-lo), 0, 1))
    def draw(self, now):
        im = self.BG.copy(); glow = np.zeros((H//4, W//4, 3), np.uint8); X = lambda t: int(PX+(t-now)*SPEED); a, b = now-PX/SPEED-1.5, now+(W-PX)/SPEED+.2
        for x, y, z in self.stars:
            cv2.circle(im, (int((x-now*SPEED*(.05+.1*z)) % W), int(y)), 1+int(2*z), (110, 100, 90), -1, cv2.LINE_AA)
        for s, d, p in self.near("pad", a-4, b):                               # chords: pillars behind
            x0, x1 = X(s), X(s+d)
            if x1 < 0 or x0 > W: continue
            y = int(self.ypos("pad", p, 380, 700)); c = COL["pad"]*(.30 if s <= now <= s+d else .17)
            cv2.rectangle(im, (max(0, x0+3), y), (min(W-1, x1-3), int(GROUND+60)), tuple(float(v) for v in c), -1)
        for s, d, p in self.near("hat", now-.25, now+.02):                    # claps and hats: sparks in the sky
            f = max(0, 1-(now-s)/.22)
            if f < .3: continue
            rng = random.Random(int(s*1000)); x, y = 200+rng.random()*1520, 150+rng.random()*250
            for k in range(6):
                th = TAU*k/6+rng.random(); r0, r1 = 8+30*(1-f), 16+52*(1-f); E.line(im, np.array([[x+r0*math.cos(th), y+r0*math.sin(th)], [x+r1*math.cos(th), y+r1*math.sin(th)]]), COL["hat"]*f, 3); E.line(glow, np.array([[x+r0*math.cos(th), y+r0*math.sin(th)], [x+r1*math.cos(th), y+r1*math.sin(th)]])/4, COL["hat"]*f, 2)
        voice = self.near("lead", a-2, b)                                      # voice: a ribbon with a bead on every note
        if voice:
            pts = []
            for s, d, p in voice:
                y = self.ypos("lead", p, 180, 390); pts += [(X(s), y), (X(s+d*.9), y)]
            P = np.array(pts, float); E.line(im, P, COL["lead"]*.45, 3)
            for s, d, p in voice:
                x, y = X(s), self.ypos("lead", p, 180, 390); hit = s <= now <= s+d
                if -20 < x < W+20:
                    E.dot(im, (x, y), 12 if hit else 8, COL["lead"]*(1 if s <= now else .55))
                    if hit: E.dot(glow, (x/4, y/4), 9, COL["lead"])
        for s, d, p in self.near("pluck", a-3, b):                             # tune: ledges to run under
            x0, x1 = X(s), X(s+d*.92)
            if x1 < 0 or x0 > W: continue
            y = int(self.ypos("pluck", p, 430, 560)); hit = s <= now <= s+d; c = COL["pluck"]*(1 if hit else .7 if s < now else .5)
            cv2.rectangle(im, (max(0, x0), y), (min(W-1, max(x1, x0+14)), y+16), tuple(float(v) for v in c), -1, cv2.LINE_AA)
            if hit: cv2.rectangle(glow, (max(0, x0)//4, y//4), (max(1, x1)//4, (y+16)//4), tuple(float(v) for v in COL["pluck"]), -1)
        xs = np.arange(-20, W+40, 12); gy = self.ground(np.maximum(0, now+(xs-PX)/SPEED)); poly = np.vstack([np.stack([xs, gy], 1), [W+40, H], [-20, H]])
        edge_c = COL["bass"] if "bass" in self.ev else np.array([150, 140, 130], float)
        cv2.fillPoly(im, [poly.astype(np.int32)], (34, 24, 20)); E.line(im, np.stack([xs, gy], 1), edge_c, 5); E.line(glow, np.stack([xs, gy], 1)/4, edge_c*.5, 2)
        for k, *_ in self.near("kick", a, b):                                  # kick: a shard of crystal to jump over
            x = X(k); y = float(self.ground(k))
            if not -50 < x < W+50: continue
            shard = np.array([[x-30, y], [x-12, y-44], [x-2, y-28], [x+9, y-66], [x+18, y-30], [x+30, y]], np.int32)
            cv2.fillPoly(im, [shard], tuple(float(v) for v in COL["kick"]*.85), cv2.LINE_AA); cv2.polylines(im, [shard], True, (235, 235, 255), 2, cv2.LINE_AA)
            if abs(now-k) < .1: cv2.fillPoly(glow, [shard//4], tuple(float(v) for v in COL["kick"]))
        for k in range(14, 0, -1):                                             # our runner: a round spark with eyes and a tail
            t = now-k*.022; y = self.ground(max(0, t))-R-self.jump(t); E.dot(im, (PX-k*15, float(y)), max(2, R*.55*(1-k/15)), np.array([102, 209, 255])*(1-k/17))
        up = self.jump(now); y = float(self.ground(now))-R-up; squash = 1+.12*math.sin(math.pi*min(1, up/165))
        cv2.ellipse(im, (PX, int(y)), (int(R/squash), int(R*squash)), 0, 0, 360, (102, 209, 255), -1, cv2.LINE_AA)
        cv2.ellipse(glow, (PX//4, int(y)//4), (R//3, R//3), 0, 0, 360, (22, 48, 66), -1)
        for dx in (2, 18): cv2.circle(im, (PX+dx, int(y)-7), 8, (255, 255, 255), -1, cv2.LINE_AA); cv2.circle(im, (PX+dx+3, int(y)-7), 4, (30, 22, 18), -1, cv2.LINE_AA)
        im = cv2.add(im, cv2.resize(E.shine(glow, 12), (W, H), interpolation=cv2.INTER_LINEAR))
        if self.loud is not None:                                              # the loud parts of the song light the whole screen
            v = float(self.loud[min(len(self.loud)-1, max(0, int(now*20)))]);
            if v > .72 and "kick" in self.ev:
                near = self.near("kick", now-.12, now+.001)
                if near: f = (1-(now-near[-1][0])/.12)*(v-.72)*1.6; im = cv2.add(im, np.full_like(im, int(70*max(0, f))))
        return im

def difficulty(ev, seconds):
    jumps = len(ev.get("kick", []))/max(1, seconds); busy = sum(map(len, ev.values()))/max(1, seconds); score = jumps*4+busy
    return ("Chill", "#7ee6a1") if score < 9 else ("Lively", GOLD) if score < 14 else ("Frantic", "#ff9f43") if score < 20 else ("Unhinged", "#ff5f6d")

WHAT = dict(kick=("The kick drum becomes the spikes", "Every hit is one crystal to jump."), bass=("The bass becomes the ground", "Higher note, higher floor."),
            pluck=("The tune becomes the ledges", "One ledge for every note."), lead=("The voice becomes the ribbon", "It bends exactly as the pitch does."),
            pad=("The chords become the pillars", "They change when the harmony does."), hat=("The claps and hats become sparks", "Blink and you miss them."))

def level(R_, js, title, out, take="", credit=None, say=lambda f, t: None, stop=lambda: False):
    """the song as a level. One part is added at a time, then the whole song is played through"""
    t0 = time.time(); name = L_.short_title(title); song = rebuild.song_from(R_, js+".npz", title); bus, notes = L_.whole(R_, js+".whole.npz", lambda f, t: say(.02+.3*f, t), stop)
    V = variety.Choice(); look = V.pick("level_look", variety.LOOKS); V.save(); page = song["page"]; say(.34, "Building the level")
    roles = [r for r in ("kick", "bass", "pluck", "lead", "pad", "hat") if any(l["role"] == r for l in song["layers"])]; syn = {l["role"]: l["syn"] for l in song["layers"]}
    whole_ev = {}
    for s, d, r, x, y, _ in notes: whole_ev.setdefault(r, []).append((s, max(.08, d), float(np.median(y))))
    for v in whole_ev.values(): v.sort()
    mix = sum(bus.values()); hot = np.flatnonzero(np.abs(mix).max(1) > .03*np.abs(mix).max()); a = max(0, hot[0]/SR-.2) if len(hot) else 0; z = hot[-1]/SR+1 if len(hot) else len(mix)/SR; mix = mix[:int(z*SR)]
    h = SR//20; env = np.sqrt((mix[:len(mix)//h*h].reshape(-1, h, 2)**2).mean((1, 2))); env = np.convolve(env/(np.percentile(env, 98)+1e-9), np.ones(20)/20, "same")
    full = World(whole_ev, z, look, env); diff = difficulty(whole_ev, z-a); spikes = len(whole_ev.get("kick", [])); total = sum(map(len, whole_ev.values())); sh = Show(); quiet = real_audio(js[:-5])
    bar = page/song["bars"]; each = bar*max(2, math.ceil(5.5/bar)); loopn = lambda r: np.tile(syn[r][:int(page*SR)], (int(each/page)+2, 1))[:int(each*SR)]
    peak = int(np.argmax(np.convolve(env, np.ones(100)/100, "same")))/20
    def intro(t, d):
        im = full.draw(max(a, peak-3)+t); cv2.rectangle(im, (0, 250), (W, 540), (22, 14, 10), -1); e = min(1, t/.6)
        text(im, f"I turned {name} into a level", 92, 960, 345, WHITE, e, fam="Cambria"); text(im, f"using only its sound: {spikes:,} spikes, {total:,} notes", 44, 960, 455, GOLD, e); take_card(im, take, min(1, max(0, t-1)/.5)); return im
    sh.chapter("The level"); sh.add(7., intro, level_(edge(quiet[int(max(a, peak-3)*SR):int((max(a, peak-3)+7)*SR)], .05, .6), -20) if len(quiet) else None)
    have = []
    for r in roles:
        have = have+[r]; world = World(events_from_loop(song, have, each), each, look)
        def part(t, d, world=world, r=r, n=len(have)):
            im = world.draw(t); head, sub = WHAT[r]; text(im, head, 60, 960, 90, E.COL[r], fam="Cambria"); text(im, sub, 34, 960, 160, SOFT)
            text(im, f"{n} of {len(roles)}", 30, 1850, 60, SOFT, anchor="r"); return im
        sh.chapter(WHAT[r][0]); sh.add(each, part, level_(edge(sum(loopn(x) for x in have), .01, .08), -17))
    def ready(t, d):
        im = full.draw(a); n = 3-int(t); cv2.rectangle(im, (0, 300), (W, 560), (22, 14, 10), -1)
        text(im, "Now the whole song, in one go", 64, 960, 370, WHITE, fam="Cambria"); text(im, str(max(1, n)), 110, 960, 480, GOLD, 1-.6*(t % 1)); return im
    beep = lambda f, s=.13: np.repeat((np.sin(TAU*f*np.arange(int(s*SR))/SR)*np.hanning(int(s*SR))*.3)[:, None], 2, 1)
    count = np.zeros((3*SR, 2));
    for k, f in enumerate((440, 440, 660)): y = beep(f); count[k*SR:k*SR+len(y)] += y
    sh.add(3., ready, count)
    def run(t, d):
        now = a+t; im = full.draw(now); f = min(1, t/max(1, d-1))
        cv2.rectangle(im, (460, 50), (1460, 82), (40, 30, 24), -1); cv2.rectangle(im, (460, 50), (int(460+1000*f), 82), (102, 209, 255), -1); cv2.rectangle(im, (460, 50), (1460, 82), (200, 200, 200), 2)
        text(im, f"{int(f*100)}%", 34, 1540, 66, WHITE); text(im, name, 30, 420, 66, SOFT, anchor="r"); text(im, diff[0], 30, 960, 120, diff[1]); return im
    sh.chapter("The whole run"); sh.add(z-a+.5, run, level_(edge(mix[int(a*SR):], .005, 1.), -16))
    def over(t, d):
        im = full.draw(z); cv2.rectangle(im, (0, 150), (W, 700), (22, 14, 10), -1); text(im, "Level complete", 96, 960, 255, "#7ee6a1", min(1, t/.3), fam="Cambria")
        for k, (line, col) in enumerate(((f"{spikes:,} spikes, one for every kick", WHITE), (f"{total:,} notes built it", WHITE), (f"Difficulty: {diff[0]}", diff[1]))): text(im, line, 52, 960, 390+k*85, col, (t-.7-k*.8)/.3)
        text(im, "Which song should become a level next?", 40, 960, 660, GOLD, (t-3.5)/.4); take_card(im, take, (t-1)/.5); return im
    sh.chapter("Result"); sh.add(8., over, level_(edge(quiet[int(peak*SR):int((peak+8)*SR)], .3, 2.), -22) if len(quiet) else None)
    sh.make(out, say, stop)
    return finish(sh, out, [f"I turned {name} into a level using only its sound", f"{name}, but the sound builds the level", f"What {name} looks like as a level", f"{spikes:,} spikes: {name} as a level"],
                  take, credit, "The level is drawn from the song's own notes, and the music in the run is rebuilt from equations. It is not Geometry Dash footage.", t0)

# =================================================================== closeness
def spectro(x):
    """loudness in 48 bands from 40 to 12,000 waves a second, in decibels under the loudest"""
    m = x.mean(1) if x.ndim > 1 else x; n, hop = 2048, 512
    if len(m) < n: m = np.pad(m, (0, n-len(m)))
    idx = np.arange(0, len(m)-n+1, hop)[:, None]+np.arange(n); P = np.abs(np.fft.rfft(m[idx]*np.hanning(n), axis=1))**2
    cut = np.unique(np.clip((np.geomspace(40, 12000, 49)*n/SR).astype(int), 1, n//2)); B = np.stack([P[:, a:max(a+1, b)].mean(1) for a, b in zip(cut[:-1], cut[1:])], 1)
    B /= B.mean()+1e-12; D = 10*np.log10(B+1e-9); return np.clip(D-np.percentile(D, 99.5), -50, 0)

def closeness(real, ours, zero):
    """0 is no better than the one beep, 100 is the same picture of sound as the recording"""
    n = min(len(real), len(ours), len(zero)); d = np.abs(real[:n]-ours[:n]).mean(); d0 = np.abs(real[:n]-zero[:n]).mean()+1e-9
    return int(round(float(np.clip(100*(1-d/d0), 0, 99))))

def heat(D, w, h, tint):
    """the picture of a sound: time across, pitch upwards"""
    v = ((D.T[::-1]+50)/50)**1.6; v = cv2.resize(v.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    c = np.array(tint, np.float32); hot = np.clip(v-.6, 0, 1)[..., None]*2.2; return np.clip(v[..., None]*c+hot*(255-c)+np.array([30, 22, 18]), 0, 255).astype(np.uint8)

def ladder(song):
    """the attempts, each adding one thing: (what was added, the sound of one loop)"""
    page = song["page"]; step = page/(16*song["bars"]); n = int(page*SR); by = {l["role"]: l for l in song["layers"]}
    def waves(r, K):
        l = by[r]
        if K is None or not l.get("M"): return l["syn"][:n]
        idx = [i for i, x in enumerate(l["notes"]) if x[0]*step < page]; y = L_.some_waves(l, idx, K, step, 0, page); y = np.pad(y, ((0, max(0, n-len(y))), (0, 0)))[:n]
        return y*10**((rms(l["syn"][:n])-rms(y))/20) if np.abs(y).max() > 1e-6 else y
    main = next((r for r in ("pluck", "lead", "pad", "bass") if r in by and by[r].get("M")), None)
    if main is None: raise ValueError("I couldn't find enough notes in this song to climb with. Try another one.")
    pitch = int(np.bincount([x[2] for x in by[main]["notes"]]).argmax()); u = np.arange(n)/SR; beep = np.repeat((np.sin(TAU*440*2**((pitch-69)/12)*u)*.25)[:, None], 2, 1)
    steps = [("One beep", beep)]; have = {}
    def add(label, **new):
        have.update({r: K for r, K in new.items() if r in by})
        if any(r in by for r in new): steps.append((label, sum(waves(r, K) for r, K in have.items())))
    add("The right notes of "+THE[main], **{main: 1}); add("Add the bass", bass=1) if main != "bass" else None; add("Add the drums", kick=None, hat=None)
    add("Add the chords", pad=1) if main != "pad" else None
    pitched = [r for r in have if r not in ("kick", "hat")]; add("Three waves in every note", **{r: 3 for r in pitched}); add("Every wave I can find", **{r: None for r in pitched})
    if "lead" in by and main != "lead": add("Add the voice", lead=None)
    return steps

def scored(song, path, R_):
    """every attempt with its score against the real loop"""
    page = song["page"]; real = real_audio(path, R_["start"], page); real = level_(real, -17)
    if len(real) < SR: raise ValueError("I couldn't read that part of the song.")
    steps = ladder(song); D = spectro(real); zero = spectro(level_(steps[0][1], -17)); out = []
    for label, x in steps:
        x = level_(x, -17); P = spectro(x); out.append((label, x, P, closeness(D, P, zero)))
    return real, D, out

# =================================================================== 0% to 100%
def climb(R_, js, title, out, take="", credit=None, say=lambda f, t: None, stop=lambda: False):
    """from one beep towards the real thing, one attempt at a time"""
    t0 = time.time(); name = L_.short_title(title); song = rebuild.song_from(R_, js+".npz", title); say(.05, "Scoring every attempt"); real, D, tries = scored(song, js[:-5], R_)
    bus, notes = L_.whole(R_, js+".whole.npz", lambda f, t: say(.08+.3*f, t), stop); V = variety.Choice(); BG = backdrop_colour(V.pick("climb_look", variety.LOOKS)); V.save()
    page = song["page"]; each = page*max(1, math.ceil(7/page)); tile = lambda x, d: np.tile(x, (int(d*SR)//len(x)+2, 1))[:int(d*SR)]
    goal = heat(D, 800, 420, (102, 209, 255)); best_i = int(np.argmax([s for *_, s in tries])); best = tries[best_i][3]; sh = Show()
    def panel(im, pic, x, label, col, upto=1.):
        cv2.rectangle(im, (x-4, 376), (x+804, 804), (70, 56, 46), 2); k = max(1, int(800*min(1, upto))); im[380:800, x:x+k] = pic[:, :k]; text(im, label, 32, x+400, 356, col)
        if upto < 1: cv2.line(im, (x+k, 380), (x+k, 800), (255, 255, 255), 2)
    def bar(im, pct, mark):
        cv2.rectangle(im, (210, 180), (1710, 236), (40, 30, 24), -1); cv2.rectangle(im, (210, 180), (int(210+1500*pct/100), 236), (102, 209, 255), -1)
        if mark: x = int(210+1500*mark/100); cv2.line(im, (x, 168), (x, 248), (255, 255, 255), 3); text(im, f"best {mark}%", 24, x, 270, SOFT)
        cv2.rectangle(im, (210, 180), (1710, 236), (200, 200, 200), 2); text(im, f"{int(pct)}%", 80, 960, 100, WHITE, fam="Cambria")
    def intro(t, d):
        im = BG.copy(); text(im, f"Can maths get to 100% of {name}?", 80, 960, 230, WHITE, min(1, t/.5), fam="Cambria")
        text(im, "Every attempt adds one thing. The score is how close its sound is to the real recording.", 36, 960, 330, SOFT, (t-.8)/.4)
        panel_w = heat(D, 800, 420, (102, 209, 255)); im[390:810, 560:1360] = panel_w; text(im, "This is the target: a picture of the real song", 30, 960, 875, GOLD, (t-1.5)/.4) if not take else None; take_card(im, take, (t-2)/.5); return im
    sh.chapter("The target"); sh.add(max(6., each), intro, level_(edge(tile(real, max(6., each)), .05, .4), -18))
    reached = 0
    for i, (label, x, P, score) in enumerate(tries):
        ours = heat(P, 800, 420, (161, 230, 126)); before = reached; prev = tries[i-1][3] if i else 0; reached = max(reached, score)
        verdict = "A new best!" if score > before else "That made it worse." if score < prev else "No better than before."
        def attempt(t, d, ours=ours, label=label, score=score, before=before, verdict=verdict, i=i):
            im = BG.copy(); run = d-2.6; f = min(1, t/run); pct = score*min(1, f); pos = (t % page)/page if t < run else 1.
            bar(im, pct, before); text(im, f"Attempt {i+1}: {label}", 44, 960, 303, GOLD, fam="Cambria")
            panel(im, goal, 130, "The real song", "#4cc9f0"); panel(im, ours, 990, "My maths", "#7ee6a1", pos if t < run else 1.)
            if t >= run:
                e = min(1, (t-run)/.25); flash = max(0, .55-(t-run)*2)
                cv2.rectangle(im, (460, 830), (1460, 990), (30, 22, 18), -1); text(im, f"Got to {score}%", 66, 960, 880, WHITE, e, fam="Cambria")
                text(im, verdict if i else "That is the starting line.", 36, 960, 955, "#7ee6a1" if "best" in verdict else "#ff5f6d" if "worse" in verdict else SOFT, e)
                if flash > 0: im = cv2.add(im, np.full_like(im, int(120*flash)))
            return im
        sh.chapter(f"Attempt {i+1}: {label}"); sound = edge(tile(x, each), .01, .05)
        thud = np.zeros((int(2.6*SR), 2)); u = np.arange(int(.35*SR))/SR; y = np.sin(TAU*np.cumsum(60+160*np.exp(-u*18))/SR)*np.exp(-u*9)*.35; thud[:len(y)] += y[:, None]
        sh.add(each+2.6, attempt, np.concatenate([level_(sound, -17), thud+level_(edge(tile(real, 2.6), .25, .2), -23)]))
    mix = sum(bus.values()); hot = np.flatnonzero(np.abs(mix).max(1) > .03*np.abs(mix).max()); a = max(0, hot[0]/SR-.2); z = min(hot[-1]/SR+1, a+200); mix = mix[int(a*SR):int(z*SR)]
    full = spectro(mix); wide = heat(full, int((z-a)*130), 420, (161, 230, 126))
    def whole_(t, d):
        im = BG.copy(); text(im, f"The whole song at our best: everything we have", 54, 960, 110, WHITE, fam="Cambria"); text(im, f"Rebuilt from equations, start to finish", 34, 960, 185, SOFT)
        head = int(t*130); x0 = max(0, head-700); piece = wide[:, x0:x0+1640]; im[380:800, 140:140+piece.shape[1]] = piece; x = 140+head-x0
        if 140 <= x < 1780: cv2.line(im, (x, 370), (x, 810), (255, 255, 255), 3)
        cv2.rectangle(im, (140, 870), (1780, 880), (60, 46, 38), -1); cv2.rectangle(im, (140, 870), (int(140+1640*min(1, t/d)), 880), (102, 209, 255), -1); text(im, "higher up = higher sound", 26, 140, 345, SOFT, anchor="l"); return im
    sh.chapter("The whole song"); sh.add(z-a, whole_, level_(edge(mix, .01, 1.), -16))
    def end(t, d):
        im = BG.copy(); bar(im, best, 0); text(im, f"Best: {best}%", 86, 960, 370, WHITE, min(1, t/.3), fam="Cambria")
        text(im, f"Where it got stuck: {100-best}% of {name} is still missing.", 40, 960, 480, GOLD, (t-1)/.4)
        text(im, "And now the real one, for comparison.", 36, 960, 560, SOFT, (t-2.5)/.4); take_card(im, take, (t-1.5)/.5); text(im, "What should try to reach 100% next?", 40, 960, 720, WHITE, (t-d+4)/.4); return im
    sh.chapter("The result"); last = max(10., each+3); sh.add(last, end, level_(edge(tile(real, last-.4), .05, 1.2), -16), at=.4)
    sh.make(out, say, stop)
    return finish(sh, out, [f"Can maths get to 100% of {name}?", f"Rebuilding {name} from one beep", f"{name}: 0% to {best}%", f"I tried to rebuild {name} with maths. I got {best}%"],
                  take, credit, "The percentage compares the sound picture of each rebuild with the recording (0 = a single beep, 100 = identical). It is a rough measure, not a judgement of the music.", t0)

# =================================================================== the ranking
TIERS = [("Easy to copy", "#7ee6a1"), ("Doable", "#4cc9f0"), ("Tricky", "#ffd166"), ("Hard", "#ff9f43"), ("Nearly impossible", "#ff5f6d")]

def tier(score): return 0 if score >= 62 else 1 if score >= 54 else 2 if score >= 46 else 3 if score >= 38 else 4

def ranking(songs, out, take="", credit=None, say=lambda f, t: None, stop=lambda: False):
    """songs is a list of (title, R, js). Each gets the same attempt and the same measure"""
    t0 = time.time(); got = []
    for k, (title, R_, js) in enumerate(songs):
        if stop(): raise InterruptedError
        say(.02+.4*k/len(songs), f"Rebuilding song {k+1} of {len(songs)}"); song = rebuild.song_from(R_, js+".npz", title); real, D, tries = scored(song, js[:-5], R_)
        label, x, P, score = max(tries, key=lambda s: s[3]); got.append(dict(name=L_.short_title(title)[:34], real=real, D=D, x=x, P=P, score=score, bpm=R_["bpm"], notes=sum(len(l["notes"]) for l in song["layers"]), page=song["page"]))
    V = variety.Choice(); BG = backdrop_colour(V.pick("rank_look", variety.LOOKS)); V.save(); sh = Show(); n = len(got); tile = lambda x, d: np.tile(x, (int(d*SR)//len(x)+2, 1))[:int(d*SR)]
    def board(im, placed, new=-1, e=1.):
        for k, (label, col) in enumerate(TIERS):
            y = 150+k*122; c = tuple(int(col[i:i+2], 16) for i in (5, 3, 1)); cv2.rectangle(im, (90, y), (430, y+110), c, -1); cv2.rectangle(im, (440, y), (1830, y+110), (38, 28, 22), -1); text(im, label, 34, 260, y+55, "#141414", maxw=320)
        used = {}
        for i, g in enumerate(placed):
            k = tier(g["score"]); x = 456+used.get(k, 0)*230; y = 159+k*122; used[k] = used.get(k, 0)+1; grow = 1+.25*(1-e) if i == new else 1
            w, h = int(216*grow), int(92*grow); x -= (w-216)//2; y -= (h-92)//2; cv2.rectangle(im, (x, y), (x+w, y+h), (86, 66, 52), -1); cv2.rectangle(im, (x, y), (x+w, y+h), (255, 255, 255) if i == new else (130, 105, 90), 2)
            text(im, g["name"], 26, x+w//2, y+30, WHITE, maxw=w-14); text(im, f"{g['score']}%", 34, x+w//2, y+68, GOLD)
    def intro(t, d):
        im = BG.copy(); board(im, []); text(im, "Which song is hardest to rebuild with maths?", 64, 960, 90, WHITE, min(1, t/.5), fam="Cambria"); text(im, f"{n} songs, the same equations, one score each", 34, 960, 795, GOLD, (t-.8)/.4); take_card(im, take, (t-1.5)/.5); return im
    sh.chapter("The challenge"); sh.add(8., intro, level_(edge(np.concatenate([g["real"][:int(8/n*SR)] for g in got]), .02, .3), -18))
    for k, g in enumerate(got):
        goal, ours = heat(g["D"], 800, 420, (102, 209, 255)), heat(g["P"], 800, 420, (161, 230, 126)); listen = max(5., min(g["page"], 9.)); copy = max(8., g["page"]*(2 if g["page"] < 6 else 1))
        def side(im, pic, x, label, col, pos):
            cv2.rectangle(im, (x-4, 376), (x+804, 804), (70, 56, 46), 2); w = max(1, int(800*pos)); im[380:800, x:x+w] = pic[:, :w]; text(im, label, 36, x+400, 345, col); pos < 1 and cv2.line(im, (x+w, 380), (x+w, 800), (255, 255, 255), 2)
        def hear(t, d, g=g, goal=goal, k=k):
            im = BG.copy(); text(im, f"Song {k+1} of {n}", 34, 960, 80, SOFT); text(im, g["name"], 76, 960, 170, WHITE, fam="Cambria"); text(im, f"{g['bpm']:.0f} beats a minute, {g['notes']} notes in this bit", 32, 960, 260, GOLD)
            side(im, goal, 560, "The real thing", "#4cc9f0", min(1, (t % g["page"])/g["page"]) if t < g["page"] else 1.); return im
        def try_(t, d, g=g, goal=goal, ours=ours, copy=copy):
            im = BG.copy(); run = copy; f = min(1, t/run); text(im, g["name"], 46, 960, 80, WHITE, fam="Cambria")
            cv2.rectangle(im, (210, 150), (1710, 206), (40, 30, 24), -1); cv2.rectangle(im, (210, 150), (int(210+1500*g["score"]*f/100), 206), (102, 209, 255), -1); cv2.rectangle(im, (210, 150), (1710, 206), (200, 200, 200), 2); text(im, f"{int(g['score']*f)}%", 58, 960, 265, GOLD)
            side(im, goal, 130, "The real thing", "#4cc9f0", 1.); side(im, ours, 990, "My maths", "#7ee6a1", min(1, (t % g["page"])/g["page"]) if t < copy-.2 else 1.); return im
        def place(t, d, placed=got[:k+1], k=k, g=g):
            im = BG.copy(); board(im, placed, k, min(1, t/.35)); text(im, f"{g['name']}: {TIERS[tier(g['score'])][0].lower()}", 52, 960, 90, TIERS[tier(g["score"])][1], fam="Cambria"); return im
        sh.chapter(g["name"]); sh.add(listen, hear, level_(edge(tile(g["real"], listen), .03, .15), -18)); sh.add(copy, try_, level_(edge(tile(g["x"], copy), .01, .1), -17))
        thud = np.zeros((SR//2, 2)); u = np.arange(int(.35*SR))/SR; y = np.sin(TAU*np.cumsum(60+160*np.exp(-u*18))/SR)*np.exp(-u*9)*.35; thud[:len(y)] += y[:, None]; bed = level_(edge(tile(g["x"], 3.4), .3, .15), -22); thud = np.pad(thud, ((0, max(0, len(bed)+SR//4-len(thud))), (0, 0))); thud[SR//4:SR//4+len(bed)] += bed; sh.add(3.8, place, thud)
    order = sorted(got, key=lambda g: g["score"]); hard, easy = order[0], order[-1]
    def end(t, d):
        im = BG.copy(); board(im, got); text(im, f"Hardest to rebuild: {hard['name']} ({hard['score']}%)", 56, 960, 90, "#ff5f6d", min(1, t/.4), fam="Cambria")
        text(im, f"Easiest: {easy['name']} ({easy['score']}%). Which song should join the list?", 34, 960, 795, GOLD, (t-2)/.4); take_card(im, take, (t-3)/.5); return im
    sh.chapter("The final list"); sh.add(12., end, level_(edge(tile(hard["real"], 12.), .2, 2.), -18))
    sh.make(out, say, stop)
    return dict(finish(sh, out, ["Which song is hardest to rebuild with maths?", f"I ranked {n} songs by how badly maths copies them", f"Can maths copy {hard['name']}? Ranking {n} songs", f"Ranking {n} songs from easy to copy to impossible"],
                       take, credit, "Songs, in order: "+", ".join(g["name"] for g in got)+". The score compares the sound picture of the rebuild with the recording; it says nothing about how good a song is.", t0), hardest=hard["name"])
