"""Turns a MIDI file, or what listen.py heard in a recording, into the parts the engine plays."""
import numpy as np
N = "C C# D D# E F F# G G# A A# B".split()
SHAPES = [((0, 4, 7), 1.), ((0, 3, 7), 1.), ((0, 5, 7), .82), ((0, 2, 7), .82), ((0, 4, 7, 11), .93), ((0, 3, 7, 10), .95), ((0, 4, 7, 10), .92), ((0, 3, 6), .8)]

def chord(w):
    """best chord for how much each of the 12 notes is heard: (root, shape)"""
    w = np.asarray(w, float); best = (-9, 0, (0, 4, 7)); tot = w.sum()+1e-9
    for r in range(12):
        for sh, g in SHAPES:
            i = [(r+k) % 12 for k in sh]; v = g*(w[i].sum()/tot-.35*sum(w[k] < .04*tot for k in i)/len(i))+.10*w[r]/tot
            if v > best[0]: best = (v, r, sh)
    return best[1], best[2]
def chords_from(notes, bass, steps):
    """one chord for every half bar, from everything that sounds in it; each voice moves as little as it can"""
    out = []; last = None; cur = None
    for a in range(0, steps, 8):
        w = np.zeros(12)
        for s, l, p, v in notes: w[p % 12] += max(0, min(a+8, s+l)-max(a, s))*v
        for s, l, p, v in bass: w[p % 12] += 1.2*max(0, min(a+8, s+l)-max(a, s))*v
        if w.sum() < .5: cur = None; continue
        r, sh = chord(w)
        if cur and cur[0] == (r, sh) and a % 16: 
            for n in cur[1]: n[1] += 8
            continue
        pcs = [(r+k) % 12 for k in sh]; cand = []
        for b in range(53, 66): c = sorted(b+((q-b) % 12) for q in pcs); cand.append(c+([c[0]+12] if len(c) == 3 else []))
        c = min(cand, key=lambda c: sum(min(abs(x-y) for y in last) for x in c)+.2*abs(np.mean(c)-61) if last else abs(np.mean(c)-61)); last = c; new = [[a, 8, p, .8] for p in c]; out += new; cur = ((r, sh), new)
    return [tuple(n) for n in out]
def roots(ch, steps):
    """a bass line under the chords: off the beat, so that the kick has room"""
    out = []
    for s in range(steps):
        if s % 16 in (2, 4, 6, 10, 12, 14):
            c = sorted(p for a, l, p, v in ch if a <= s < a+l)
            if c: w = np.zeros(12); np.add.at(w, [p % 12 for p in c], 1); r = chord(w)[0]; out.append((s, 2, 31+(r-31) % 12+(12 if s % 16 in (6, 14) else 0), .8))
    return out
def fold(notes, lo, hi):
    """moves a whole part by octaves so that it sits between lo and hi"""
    if not notes: return notes
    m = np.mean([n[2] for n in notes]); k = round(((lo+hi)/2-m)/12)*12; return [(s, l, p+k, v) for s, l, p, v in notes]
def one_line(notes, high=.03, jump=.012, cost=0., lo=.2):
    """the most likely tune: strong, long, high notes that don't leap about; never two at once"""
    n = sorted(notes); 
    if not n: return []
    w = [v*min(l, 4)**.5*max(lo, 1+high*(p-67)) for s, l, p, v in n]; mid = float(np.median(w))*cost; w = [q-mid for q in w]; best = list(w); back = [-1]*len(n)
    for i in range(len(n)):
        for j in range(i):
            if n[j][0] < n[i][0]:
                q = best[j]+w[i]-jump*abs(n[i][2]-n[j][2])
                if q > best[i]: best[i], back[i] = q, j
    i = int(np.argmax(best)); r = []
    while i >= 0: r.append(n[i]); i = back[i]
    r = r[::-1]; return [(s, max(1, min(l, (r[k+1][0] if k+1 < len(r) else 999)-s)), p, v) for k, (s, l, p, v) in enumerate(r)]
def beat(steps): return [(s, 4, 36, 1.) for s in range(0, steps, 4)], [(s, 1, 42 if s % 8 != 4 else 39, .8) for s in range(0, steps, 2) if s % 4 == 2 or s % 8 == 4]
def snap(v, steps):
    d = {}
    for s, l, p, q in v:
        a = int(round(s)); 
        if a >= steps or a < 0: continue
        l = max(1, min(int(round(l)), steps-a)); k = (a, int(p)); d[k] = max(d.get(k, (0, 0)), (q, l))
    return [(a, l, p, q) for (a, p), (q, l) in sorted(d.items())]
def straighten(v):
    """the listener is a little early or late: moves every note by the same small amount, so that they sit on the sixteenths"""
    if len(v) < 6: return v
    z = np.sum([q*np.exp(2j*np.pi*s) for s, l, p, q in v]); d = np.angle(z)/(2*np.pi); d = d if abs(d) < .42 else 0; return [(s-d, l, p, q) for s, l, p, q in v]
def doubled(v, g):
    """a note that starts together with itself an octave away counts for more"""
    return [(s, l, p, q*(1+g*sum(abs(p-y) in (12, 24) and s == x for x, _, y, _ in v))) for s, l, p, q in v]
def finish(title, bpm, bars, melody, second, ch, bass, kick, hat):
    steps = bars*16; k0, h0 = beat(steps); melody = fold(melody, 66, 82); ch = ch or chords_from(melody, bass, steps); bass = fold(bass, 34, 46) or roots(ch, steps); bass = [(s, l, p+12 if p < 29 else p-12 if p > 52 else p, v) for s, l, p, v in bass]
    if not melody: melody = [(s, l, p+12, v) for s, l, p, v in one_line(ch)]
    parts = [("pluck", melody), ("arp", fold(second, 66, 84)), ("pad", ch), ("bass", bass), ("hat", hat or h0), ("kick", kick or k0), ("lead", [(s, l, p+(12 if np.mean([n[2] for n in melody]) < 74 else 0), v) for s, l, p, v in melody])]; parts = [(r, v) for r, v in parts if v]
    return dict(title=title, bpm=bpm, bars=bars, hook=[title, f"as {len(parts)} equations"], layers=[dict(role=r, notes=v) for r, v in parts])

def from_midi(path, title, bar0=0, bars=0, want=0):
    """bar0 = the bar to start at (0 = find the fullest part)"""
    import mido
    try: m = mido.MidiFile(path, clip=True)
    except Exception: raise ValueError("This doesn't look like a MIDI file I can read.")
    T = m.ticks_per_beat; tempo = []; found = {}; three = False
    for k, tr in enumerate(m.tracks):
        t = 0; on = {}
        for e in tr:
            t += e.time
            if e.type == "set_tempo": tempo.append((t, mido.tempo2bpm(e.tempo)))
            elif e.type == "time_signature": three = three or (e.numerator, e.denominator) in ((3, 4), (6, 8))
            elif e.type == "note_on" and e.velocity: on.setdefault((e.channel, e.note), []).append((t, e.velocity))
            elif e.type in ("note_off", "note_on") and on.get((e.channel, e.note)): a, v = on[e.channel, e.note].pop(0); found.setdefault((k, e.channel), []).append((a/T*4, max(.5, (t-a)/T*4), e.note, v/127))
    if not found: raise ValueError("There are no notes in this MIDI file.")
    last = max(s for v in found.values() for s, *_ in v); B = 12 if three else 16; nb = int(last//B)+1; starts = [s for v in found.values() for s, *_ in v]
    bpm0 = tempo[0][1] if tempo else 120.; sec = B/4*60/bpm0
    if not bars and want: bars = min((2, 4, 8, 16), key=lambda b: abs(np.log((5+(2 if b*sec < 9 else 1))*b*sec/want)))
    if not bars:                                                                    # the shortest stretch after which the notes come round again
        G = [set() for _ in range(nb)]
        for v in found.values(): [G[min(nb-1, int((s+.3)//B))].add((round(s % B), p)) for s, l, p, q in v]
        sim = {b: np.mean([len(G[i] & G[i+b])/max(1, len(G[i] | G[i+b])) for i in range(nb-b)]) for b in (2, 4, 8, 16) if nb >= 2*b and 5 < b*sec < 33}; bars = next((b for b in sorted(sim) if sim[b] >= .88*max(sim.values()) and sim[b] > .1), 4 if three or 4*sec < 10.8 else 2)
    bars = min(bars, max(2, nb)) if nb < 16 and bars > nb else bars; W = bars*B
    if bar0: a = min(max(0, bar0-1), nb-1)*B
    else:
        opt = [b for b in range(0, max(1, nb-bars+1))]; sc = [sum(1+.02*min(60, sum(b*B-.3 <= s < b*B+W-.3 for s, *_ in v)) for v in found.values() if any(b*B-.3 <= s < b*B+W-.3 for s, *_ in v)) for b in opt]; first = int((min(starts)+.3)//B); top = max(sc); a = next((b for b, q in zip(opt, sc) if q >= top*.9 and (b-first) % bars == 0), opt[int(np.argmax(sc))])*B
    bpm = [b for t, b in sorted(tempo) if t/T*4 <= a+.1][-1] if [1 for t, _ in tempo if t/T*4 <= a+.1] else bpm0; bpm = round(bpm, 2); bpm = bpm*2 if bpm < 60 else bpm; cut = lambda v: snap([(s-a, l, p, q) for s, l, p, q in v if a-.3 <= s < a+W-.5], W)
    dr = [x for (k, c), v in found.items() if c == 9 for x in cut(v)]; P = [cut(v) for (k, c), v in found.items() if c != 9]; P = [p for p in P if p]; bars16 = max(1, W//16)
    if not P: raise ValueError("I found drums but no tune in that part of the song. Try another bar.")
    mean = lambda p: np.mean([n[2] for n in p]); poly = lambda p: len(p)/len({n[0] for n in p}); bass, ch, mel, sec = [], [], [], []
    low = min(P, key=mean)
    if len(P) > 1 and mean(low) < 52: bass = one_line(low, -.03); P.remove(low)
    c = [p for p in P if poly(p) > 1.7]
    if c and len(P) > 1: ch = max(c, key=len); P.remove(ch)
    P.sort(key=lambda p: -(mean(p)+.15*min(60, len(p)))); mel = P[0]
    if len(P) > 1: sec = one_line(P[1], .02)
    if poly(mel) > 1.25:                                                          # one piano part: its top notes are the tune, the notes under them the chords
        by = {}; [by.setdefault(n[0], []).append(n) for n in mel]; top = {s: max(v, key=lambda n: n[2]) for s, v in by.items()}; rest = [n for n in mel if n != top[n[0]]]; hi = [n for n in top.values()]; lim = np.median([n[2] for n in hi])-14; under = [n for n in hi if n[2] < lim]; mel = sorted(n for n in hi if n[2] >= lim); rest += under
        if not bass and any(n[2] < 48 for n in rest): bass = one_line([n for n in rest if n[2] < 48], -.03); rest = [n for n in rest if n[2] >= 48]
        ch = ch or rest
    else: mel = one_line(mel)
    if ch and (poly(ch) < 1.7 or max(sum(1 for y in ch if y[0] == x[0]) for x in ch) > 5): ch = chords_from(ch+mel, bass, W)
    hat = sorted({(s, 1, 42 if p in (42, 44, 46, 51, 53, 59, 54, 69, 70) else 39, q) for s, l, p, q in dr if p in (37, 38, 39, 40, 42, 44, 46, 51, 53, 59, 54, 69, 70)}); seen = {}; [seen.__setitem__((n[0], n[2]), n) for n in hat]; kick = sorted({(s, 4, 36, 1.) for s, l, p, q in dr if p in (35, 36)})
    song = finish(title, bpm, bars16, mel, sec, ch, bass, kick, sorted(seen.values())); song["where"] = f"bars {a//B+1} to {a//B+bars}"; return song

def from_heard(R, title):
    steps = R["bars"]*16; q = lambda v, d=.4: snap(straighten([n for n in v if n[1] >= d]), steps); L = R["level"]; other = q(R["other"]); bass = one_line(q(R["bass"]), -.03, .004, .9) if L["bass"] > .008 else []; loudest = max(L.values())+1e-9
    voice = one_line(q(R["voice"], .6), .01, .012, .3) if L["vocals"] > .16*loudest else []; ch = chords_from(other, bass, steps); sung = sum(n[1] for n in voice) > .22*steps and len(voice) >= 5; tune = one_line([n for n in doubled(q(R["other"], .6), 2) if n[2] >= 57], .03, .025, 1.1); tune = tune if len(tune) >= 5 else one_line([n for n in other if n[2] >= 57]); mel = voice if sung else tune
    if not mel and not ch: raise ValueError("I couldn't hear a tune in that part of the song. Try starting somewhere else.")
    kick = hat = []
    if L["drums"] > .06*loudest:
        def clean(v, gap):
            keep = []
            for s, g in sorted(v, key=lambda x: -x[1]):
                a = int(round(s+.05)); 
                if 0 <= a < steps and all(abs(a-b) >= gap for b, _ in keep): keep.append((a, g))
            return sorted(keep)
        kick = [(s, 3, 36, max(.7, g)) for s, g in clean(R["kick"], 2)]; clap = [(s, 1, 39, g) for s, g in clean(R["snare"], 3)]; at = {n[0] for n in clap}; hat = sorted(clap+[(s, 1, 42, g) for s, g in clean(R["hat"], 1) if s not in at])
    song = finish(title, round(R["bpm"], 2), R["bars"], mel, tune if sung else [], ch, bass, kick, hat); song["where"] = f"{int(R['start']//60)}:{int(R['start']%60):02d} in"; song["heard"] = "voice" if sung else "instruments"; return song
