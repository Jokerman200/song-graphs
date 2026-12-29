"""Song Graphs: a window you drop a song on. Everything runs on this PC; nothing is sent anywhere."""
import unicodedata, os, sys, re, json, time, threading, subprocess, shutil, traceback, secrets, tempfile, urllib.parse
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); os.environ.setdefault("OPENBLAS_NUM_THREADS", "2"); os.environ.setdefault("OMP_NUM_THREADS", "2")
HOME = os.path.expanduser("~"); LISTEN = os.path.join((os.environ.get("SONGGRAPHS_RUNTIME") or os.path.join(os.path.dirname(HERE), "runtime")), "listen", "Scripts", "python.exe"); WORK = os.path.join(tempfile.gettempdir(), f"songgraphs-{os.getpid()}"); SAVE = os.environ.get("SONGGRAPHS_SAVE") or os.path.join(HOME, "Videos", "Song Graphs"); KEY = secrets.token_urlsafe(16)
BACK = WORK+"-video"; MORE = WORK+"-more"; VIDEO = (".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v")
MIDI, AUDIO = (".mid", ".midi"), (".mp3", ".wav", ".flac", ".m4a", ".ogg", ".aac"); NOWIN = 0x08000000 if os.name == "nt" else 0
J = dict(state="idle"); stop = threading.Event(); child = []; seen = [time.time()]; lock = threading.Lock()
def say(f, t):
    if t == "PARTS": J["parts_ready"] = True
    else: J.update(progress=round(f, 3), text=t)

def free_name(title, what):
    os.makedirs(SAVE, exist_ok=True); name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "", title).strip(" .") or "Song"; dst = os.path.join(SAVE, f"{name} {what}.mp4"); k = 2
    while os.path.exists(dst): dst = os.path.join(SAVE, f"{name} {what} {k}.mp4"); k += 1
    return dst

UNMATCHED = "Your video's music didn't match the song, so the video just starts from its beginning."
def hear(path, js, at, loop, want, whole, to):
    """listens to one recording. to = turns its progress into the bar's"""
    import power
    p = subprocess.Popen([LISTEN, os.path.join(HERE, "listen.py"), path, js, str(at), str(loop), str(want)]+(["whole"] if whole else []), stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL, text=True, encoding="utf8", errors="replace", creationflags=NOWIN, env=dict(os.environ, OMP_NUM_THREADS=str(min(8, power.hands())))); child[:] = [p]; err = []
    th = threading.Thread(target=lambda: err.extend(p.stderr), daemon=True); th.start()
    for l in p.stdout:
        if l.startswith("@"): f, t = l[1:].split(" ", 1); to(float(f), t.strip())
    p.wait(); th.join(2); child.clear()
    if stop.is_set(): raise InterruptedError
    if p.returncode: raise ValueError(err[-1].strip() if err and err[-1].startswith("This file") else "I couldn't listen to that file. "+(err[-1].strip()[:160] if err else ""))
    return json.load(open(js))

def clean(title): return " ".join("".join(c for c in title if unicodedata.category(c) not in ("So", "Cs", "Co", "Cn", "Cf") and not 0xFE00 <= ord(c) <= 0xFE0F and not 0x1F3FB <= ord(c) <= 0x1F3FF).split())[:60] or "My song"
take_of = lambda o: " ".join((o.get("take") or "").split())[:110]

def rank(paths, o):
    """several songs in, one video that ranks them"""
    import formats, longform
    t0 = time.time(); songs = []; n = len(paths)
    if n < 2: raise ValueError("A ranking needs at least two songs. Choose them all at once, or drop them together.")
    if not os.path.exists(LISTEN): raise ValueError("The part that listens to recordings isn't installed.")
    for k, (path, title) in enumerate(paths):
        if path.lower().endswith(MIDI): raise ValueError("A ranking needs recordings, like MP3s, not MIDI files.")
        heard = hear(path, path+".json", -1, 0, 0, False, lambda f, t: say((k+f)/n*.4, f"Song {k+1} of {n}: {t}")); songs.append((title, heard, path+".json"))
    out = os.path.join(WORK, "song"); r = formats.ranking(songs, out, take_of(o), (o.get("credit") or "").strip()[:90] or None, lambda f, t: say(.4+.6*f, t), stop.is_set)
    dst = free_name("Song ranking", "long video"); shutil.copyfile(out+".mp4", dst); shutil.copyfile(out+".txt", dst[:-4]+".txt"); r.pop("hardest", None)
    r["took"] = round(time.time()-t0); J.update(state="done", progress=1, text="Done", long=True, title="Your song ranking", bpm=songs[0][1]["bpm"], cut=False, saved=os.path.basename(dst), path=dst, note="Title to use: "+r["title_idea"], **r)

def save_long(js, heard, title, o, t0, f0=.25, both=False):
    """the long video. For now there is one preset: How I made X"""
    import longform
    name = (o.get("line1") or "").strip() or longform.short_title(title); out = os.path.join(WORK, "long" if both else "song"); credit = (o.get("credit") or "").strip()[:90] or None; pre = "Long video: " if both else ""
    kind = o.get("preset")
    if kind in ("level", "climb"):
        import formats; r = getattr(formats, kind)(heard, js, name, out, take_of(o), credit, lambda f, t: say(f0+(1-f0)*f, pre+t[0].lower()*bool(pre)+t[1:] if pre else t), stop.is_set)
    else: r = longform.make(heard, js, name, out, False, credit, o.get("wave") if o.get("wave") in ("none", "full") else "short", lambda f, t: say(f0+(1-f0)*f, pre+t[0].lower()*bool(pre)+t[1:] if pre else t), stop.is_set, o.get("video"))
    if r.get("jokes") == "spare lines": J.update(note="Qwen couldn't get a turn this time, so the long video has spare jokes.")
    J.update(note=" ".join(x for x in (J.get("note"), "Title to use for the long video: "+r["title_idea"]) if x))
    if r.get("video") == "unmatched": J.update(note=" ".join(x for x in (J.get("note"), UNMATCHED) if x))
    dst = free_name(name, "long video"); shutil.copyfile(out+".mp4", dst); shutil.copyfile(out+".txt", dst[:-4]+".txt"); cut = heard["length"] > heard["whole"]["length"]+1
    if both: J.update(state="done", progress=1, text="Done", took=round(time.time()-t0), second=dict(saved=os.path.basename(dst), seconds=r["seconds"], chapters=r["chapters"], cut=cut)); return
    r["took"] = round(time.time()-t0); J.update(state="done", progress=1, text="Done", long=True, title=name, bpm=heard["bpm"], cut=cut, saved=os.path.basename(dst), path=dst, **r)

def work(path, title, o):
    import arrange, engine, power
    try:
        t0 = time.time(); loop = int(o["loop"]) if o.get("loop") in ("2", "4", "8", "16") else 0; want = min(180, max(0, int(o["length"]))) if (o.get("length") or "").isdigit() else 0
        if o.get("preset") == "rank" and o.get("mode") != "short": return rank([(path, title)]+o.get("more_songs", []), o)
        long = o.get("mode") == "long"; both = o.get("mode") == "both"; midi = path.lower().endswith(MIDI); note = "Long videos need a recording for now, like an MP3, so I made just the Short." if both and midi else ""; both = both and not midi; top = .4 if both else 1
        if long and midi: raise ValueError("Long videos need a recording for now, like an MP3. A MIDI still works as a Short.")
        if path.lower().endswith(MIDI): say(.05, "Reading the notes"); song = arrange.from_midi(path, title, int(o.get("start") or 0), loop, want); base = .05
        else:
            if not os.path.exists(LISTEN): raise ValueError("The part that listens to recordings isn't installed. MIDI files still work.")
            js = path+".json"; m = re.match(r"^(?:(\d+):)?(\d+(?:\.\d+)?)$", str(o.get("start") or "").strip()); at = int(m[1] or 0)*60+float(m[2]) if m else -1
            p = subprocess.Popen([LISTEN, os.path.join(HERE, "listen.py"), path, js, str(at), str(loop), str(0 if long else want)]+(["whole"] if long or both else []), stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL, text=True, encoding="utf8", errors="replace", creationflags=NOWIN, env=dict(os.environ, OMP_NUM_THREADS=str(min(8, power.hands())))); child[:] = [p]; err = []
            th = threading.Thread(target=lambda: err.extend(p.stderr), daemon=True); th.start()
            for l in p.stdout:
                if l.startswith("@"): f, t = l[1:].split(" ", 1); say((.25 if long else .2 if both else .4)*float(f), t.strip())
            p.wait(); th.join(2); child.clear()
            if stop.is_set(): raise InterruptedError
            if p.returncode: raise ValueError(err[-1].strip() if err and err[-1].startswith("This file") else "I couldn't listen to that file. "+(err[-1].strip()[:160] if err else ""))
            heard = json.load(open(js)); base = .2 if both else .4
            if long: return save_long(js, heard, title, o, t0)
            if o.get("sound") == "equations": song = arrange.from_heard(heard, title)
            elif o.get("sound") == "real" and not o.get("guess"): import real; song = real.song_from(heard, js+".npz", title)
            else: import rebuild; say(base, "Measuring every note"); song = rebuild.song_from(heard, js+".npz", title)
        n = len(song["layers"]); a, b = (o.get("line1") or "").strip(), (o.get("line2") or "").strip(); import longform; song["hook"] = [a or longform.short_title(title), b or f"as {n} equations"]; song["credit"] = (o.get("credit") or "").strip()[:90] or None
        import variety; V = variety.Choice(); order = V.pick("short_order", variety.ORDERS); song["layers"] = sorted(song["layers"], key=lambda l: order.index(l["role"]) if l["role"] in order else 9)
        main = engine.main_part(song); order = [main]+[r for r in order if r != main]; order += [r for r in engine.ORDER if r not in order]; song["order"] = order; song["layers"] = sorted(song["layers"], key=lambda l: order.index(l["role"]))
        if not b: song["hook"][1] = V.line("short_two", parts=n)
        song["look"] = V.pick("short_look", variety.LOOKS); song["ask"] = V.pick("short_ask", variety.LINES["short_ask"]); song["all"] = V.pick("short_all", variety.LINES["short_all"])
        if not midi: song["at"], song["source"] = heard["start"], path
        if o.get("guess"):                                                             # the drums first and the voice last, adding up, and no name until the answer
            order = ["kick", "hat", "bass", "pad", "pluck", "lead"]; song["layers"] = sorted(song["layers"], key=lambda l: order.index(l["role"]) if l["role"] in order else 9)
            song.update(order=order, stack=True, answer=song["hook"][0], hook=["Can you name it?", "Guess the song"], ask=("Did you get it?", "Say below"), more=False)
        song["more"] = both; J.update(bpm=song["bpm"], where=song.get("where"), heard=song.get("heard")); out = os.path.join(WORK, "song"); r = engine.make(song, out, want or "auto", lambda f, t: say(base+(top-base)*f, ("Short: "+t[0].lower()+t[1:]) if both else t), stop.is_set, o.get("video"))
        if r.get("video") == "unmatched" and not midi and not both: note = (note+" "+UNMATCHED).strip()
        dst = free_name("Guess the song" if o.get("guess") else title, "graph")
        shutil.copyfile(out+".mp4", dst); r["took"] = round(time.time()-t0)
        titles = V.titles(t=a or longform.short_title(title), notes=f"{sum(len(l['v']) for l in song['layers']):,}", parts=n)
        if o.get("guess"): titles = V.pick("guess_titles", [["Guess the song from its equations", "Can you name this song from maths?", "Which song is this?"], ["Can you name this song from maths?", "Which song is this?", "Guess the song, one clue at a time"], ["Which song is this? One clue at a time", "Guess the song from its equations", "Name it before the voice comes in"]])
        V.save(); open(dst[:-4]+".txt", "w", encoding="utf8").write(titles[0]+"\n(spare titles: "+" / ".join(titles[1:])+")\n"); note = (note+" Title to use: "+titles[0]).strip(); J.update(want=want, note=note); J.update(state="busy" if both else "done", progress=top, text="The Short is saved" if both else "Done", saved=os.path.basename(dst), path=dst, **r)
        if both:
            try: save_long(js, heard, title, o, t0, top, True)
            except (InterruptedError, KeyboardInterrupt): J.update(state="done", note="You stopped before the long video was finished. The Short is saved.")
            except Exception as e: traceback.print_exc(); J.update(state="done", note=f"The Short is saved, but the long video didn't work: {str(e)[:160] or type(e).__name__}")
    except InterruptedError: J.update(state="idle", text="")
    except ValueError as e: J.update(state="error", text=str(e))
    except Exception as e: traceback.print_exc(); J.update(state="error", text=f"Something went wrong: {type(e).__name__}. {str(e)[:200]}")

class Web(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *a): pass
    def ok(self):
        """only this app's own window may talk to it"""
        host = self.headers.get("Host", ""); q = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
        if host != f"127.0.0.1:{self.server.server_port}" or not secrets.compare_digest(q.get("k", [""])[0], KEY): self.send(403, b"no"); return False
        seen[0] = time.time(); return True
    def send(self, code, body, kind="text/plain; charset=utf-8", **h):
        self.send_response(code); self.send_header("Content-Type", kind); self.send_header("Content-Length", str(len(body))); self.send_header("Cache-Control", "no-store"); [self.send_header(k.replace("_", "-"), v) for k, v in h.items()]; self.end_headers(); self.wfile.write(body)
    def js(self, d, code=200): self.send(code, json.dumps(d).encode(), "application/json")
    def do_GET(self):
        if not self.ok(): return
        p = urllib.parse.urlparse(self.path).path
        if p == "/": return self.send(200, open(os.path.join(HERE, "window.html"), encoding="utf8").read().replace("__KEY__", KEY).encode(), "text/html; charset=utf-8")
        if p == "/job": return self.js({k: v for k, v in J.items() if k != "path"})
        m = re.match(r"^/f/((?:song(?:_[a-z]+)?|long)\.(?:mp4|wav))$", p); f = m and os.path.join(WORK, m[1])
        if not f or not os.path.exists(f): return self.send(404, b"not here")
        size = os.path.getsize(f); r = re.match(r"bytes=(\d+)-(\d*)", self.headers.get("Range", "")); a = int(r[1]) if r else 0; b = min(size-1, int(r[2]) if r and r[2] else size-1)
        if a >= size: return self.send(416, b"", Content_Range=f"bytes */{size}")
        self.send_response(206 if r else 200); self.send_header("Content-Type", "video/mp4" if f.endswith("mp4") else "audio/wav"); self.send_header("Accept-Ranges", "bytes"); self.send_header("Content-Length", str(b-a+1)); self.send_header("Cache-Control", "no-store")
        if r: self.send_header("Content-Range", f"bytes {a}-{b}/{size}")
        self.end_headers()
        try:
            with open(f, "rb") as h:
                h.seek(a); left = b-a+1
                while left > 0: d = h.read(min(1 << 18, left)); left -= len(d); self.wfile.write(d)
        except OSError: pass
    def do_POST(self):
        if not self.ok(): self.close_connection = True; return
        u = urllib.parse.urlparse(self.path); n = int(self.headers.get("Content-Length") or 0)
        if u.path == "/video":
            name = os.path.basename(urllib.parse.parse_qs(u.query).get("name", ["video"])[0]); ext = os.path.splitext(name)[1].lower()
            if ext not in VIDEO or n == 0 or n > 2 << 30: self.close_connection = True; return self.js(dict(error="The background has to be a video, like an MP4, under 2 GB."), 400)
            if J["state"] == "busy": self.close_connection = True; return self.js(dict(error="I'm still making the last one."), 409)
            shutil.rmtree(BACK, ignore_errors=True); os.makedirs(BACK, exist_ok=True); left = n
            with open(os.path.join(BACK, "video"+ext), "wb") as h:
                while left > 0:
                    d = self.rfile.read(min(1 << 20, left))
                    if not d: break
                    h.write(d); left -= len(d); seen[0] = time.time()
            if left: shutil.rmtree(BACK, ignore_errors=True); return self.js(dict(error="The video didn't finish loading. Try it again."), 400)
            return self.js(dict(ok=1))
        if u.path == "/extra":
            q = urllib.parse.parse_qs(u.query); name = os.path.basename(q.get("name", ["song"])[0]); ext = os.path.splitext(name)[1].lower()
            if ext not in AUDIO or not 0 < n <= 300 << 20 or J["state"] == "busy": self.close_connection = True; return self.js(dict(error="The songs for a ranking need to be recordings, like MP3s."), 400)
            if q.get("first"): shutil.rmtree(MORE, ignore_errors=True)
            os.makedirs(MORE, exist_ok=True)
            if len(os.listdir(MORE)) >= 14: self.close_connection = True; return self.js(dict(error="Eight songs is the most for one ranking."), 400)
            d = os.path.join(MORE, f"{len(os.listdir(MORE)):02d}"); os.makedirs(d); left = n
            with open(os.path.join(d, name), "wb") as h:
                while left > 0:
                    x = self.rfile.read(min(1 << 18, left))
                    if not x: break
                    h.write(x); left -= len(x); seen[0] = time.time()
            return self.js(dict(ok=1))
        if u.path == "/song":
            q = {k: v[0] for k, v in urllib.parse.parse_qs(u.query).items()}; name = os.path.basename(q.get("name", "song")); ext = os.path.splitext(name)[1].lower()
            if ext not in MIDI+AUDIO or n > 300 << 20 or n == 0: self.close_connection = True; return self.js(dict(error="Drop a MIDI file (.mid) or a song (.mp3, .wav, .flac, .m4a)." if ext not in MIDI+AUDIO else "That file is empty or too big."), 400)
            with lock:
                if J["state"] == "busy": self.close_connection = True; return self.js(dict(error="I'm still making the last one."), 409)
                J.clear(); J.update(state="busy", progress=0, text="Opening the song", id=int(time.time()))
            shutil.rmtree(WORK, ignore_errors=True); os.makedirs(WORK, exist_ok=True); f = os.path.join(WORK, "input"+ext); left = n
            with open(f, "wb") as h:
                while left > 0:
                    d = self.rfile.read(min(1 << 18, left))
                    if not d: break
                    h.write(d); left -= len(d)
            q.pop("video", None)
            if q.pop("usevideo", None) and os.path.isdir(BACK) and os.listdir(BACK): q["video"] = os.path.join(BACK, os.listdir(BACK)[0])
            q.pop("more_songs", None)
            if q.pop("extras", None) and os.path.isdir(MORE):
                got = [(os.path.join(MORE, d, f), clean(os.path.splitext(f)[0])) for d in sorted(os.listdir(MORE)) for f in os.listdir(os.path.join(MORE, d)) if os.path.splitext(f)[1].lower() in AUDIO]; q["more_songs"] = got[:7]
            stop.clear(); title = q.get("title") or os.path.splitext(name)[0]; title = " ".join("".join(c for c in title if unicodedata.category(c) not in ("So", "Cs", "Co", "Cn", "Cf") and not 0xFE00 <= ord(c) <= 0xFE0F and not 0x1F3FB <= ord(c) <= 0x1F3FF).split())[:60] or "My song"; J["title"] = title; threading.Thread(target=work, args=(f, title, q), daemon=True).start(); return self.js(dict(ok=1))
        if n: self.rfile.read(min(n, 1 << 16))
        if u.path == "/stop": stop.set(); [p.kill() for p in child]; return self.js(dict(ok=1))
        if u.path == "/novideo": J["state"] != "busy" and shutil.rmtree(BACK, ignore_errors=True); return self.js(dict(ok=1))
        if u.path == "/folder":
            if J.get("path") and os.path.exists(J["path"]): subprocess.Popen(["explorer", "/select,", J["path"]])
            else: os.makedirs(SAVE, exist_ok=True); os.startfile(SAVE)
            return self.js(dict(ok=1))
        self.send(404, b"no")

class Quiet(ThreadingHTTPServer):
    """the player often drops a connection when it has heard enough. That is normal, so it doesn't belong in the log"""
    def handle_error(self, request, address):
        if not isinstance(sys.exc_info()[1], ConnectionError): super().handle_error(request, address)

if __name__ == "__main__":
    import power; power.polite()
    if sys.stderr is None: sys.stderr = sys.stdout = open(os.path.join(HERE, "log.txt"), "a", encoding="utf8", buffering=1)
    os.makedirs(WORK, exist_ok=True); s = Quiet(("127.0.0.1", int(os.environ.get("SONGGRAPHS_PORT", 0))), Web); s.daemon_threads = True; url = f"http://127.0.0.1:{s.server_port}/?k={KEY}"; threading.Thread(target=s.serve_forever, daemon=True).start()
    if "--no-window" in sys.argv: print(url, flush=True)
    else:
        edge = [p for p in (os.path.join(os.environ.get(v, ""), "Microsoft", "Edge", "Application", "msedge.exe") for v in ("ProgramFiles(x86)", "ProgramFiles")) if os.path.exists(p)]
        if edge: subprocess.Popen([edge[0], f"--app={url}", "--window-size=1060,900"])
        else: import webbrowser; webbrowser.open(url)
    while time.time()-seen[0] < 90 or J["state"] == "busy" and time.time()-seen[0] < 1800: time.sleep(2)      # the window says hello every second; when it is closed the app ends by itself
    stop.set(); [p.kill() for p in child]
    time.sleep(1); shutil.rmtree(WORK, ignore_errors=True); shutil.rmtree(BACK, ignore_errors=True)
    shutil.rmtree(MORE, ignore_errors=True)
