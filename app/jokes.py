"""Fresh jokes for the long video, written by Qwen on this PC (llama.cpp). One run per video, then it is closed.
The only thing that goes online is the song's name, to look it up on Wikipedia. If Qwen can't run, spare lines are used."""
import os, re, sys, json, time, random, socket, secrets, ctypes, difflib, subprocess, urllib.request, urllib.parse
HERE = os.path.dirname(os.path.abspath(__file__)); UP = os.path.dirname(HERE)
BASE = UP
MODEL = os.path.join(BASE, "models", "Qwen3-8B-Q4_K_M.gguf"); SERVER = os.path.join(BASE, "llama", "llama-server.exe")
USED = os.path.join(BASE, "data", "jokes used.txt"); NOWIN = 0x08000000 if os.name == "nt" else 0

SPARE = {
    "tune": ["Lovely. That is a doorbell.", "Nice. An ice cream van.", "That is a very polite microwave.", "Somewhere, a lift has arrived.", "My washing machine sings this when it is done.", "A Game Boy, feeling hopeful."],
    "chords": ["Very calm. Very church.", "Please hold. Your call is important to us.", "Somebody is about to get married.", "This is what a spa smells like.", "An organ, on its best behaviour."],
    "bass": ["Your phone has no chance. Headphones will help.", "Your neighbours will hear it before you do.", "That one is mostly for the furniture.", "Somewhere a mug is walking off a table."],
    "lead": ["Equations cannot do words, so meet our slightly haunted singer.", "The words are gone. The feelings are still in there somewhere.", "Our singer has been replaced by a very keen kettle."],
    "kick": ["Slowed down, it is mostly a disappointed noise.", "Slowly, it is a cartoon falling off a cliff.", "It sounds very let down.", "That is one wave giving up."],
}
WHAT = dict(tune="the main tune has just played using one plain sine wave per note, so it sounds thin and beepy",
            chords="the chords have just played using one plain sine wave per note, so it sounds like a soft organ",
            bass="the bass is so low that phone speakers can hardly play it",
            lead="the singer is about to be rebuilt from waves, which cannot make words, so it sounds like a ghostly robot",
            kick="the kick drum is being slowed down: it is one wave sliding from high to low, which sounds sad and silly")

def look_up(title):
    """one or two sentences from Wikipedia, only if it has a page about a song of this name"""
    try:
        ask = lambda **q: json.load(urllib.request.urlopen(urllib.request.Request("https://en.wikipedia.org/w/api.php?"+urllib.parse.urlencode(dict(q, format="json", action="query")), headers={"User-Agent": "SongGraphs/1.0"}), timeout=8))["query"]
        for p in ask(list="search", srsearch=f"{title} song", srlimit=3)["search"]:
            if title.lower() not in p["title"].lower(): continue
            t = next(iter(ask(prop="extracts", exintro=1, explaintext=1, pageids=p["pageid"])["pages"].values())).get("extract", "")
            if re.search(r"\b(song|single|track)\b", t[:300]): return " ".join(re.split(r"(?<=[.!?])\s+", t)[:3])[:500]
    except Exception: pass
    return ""

def free_ram():
    class M(ctypes.Structure): _fields_ = [("n", ctypes.c_uint32), ("load", ctypes.c_uint32)]+[(k, ctypes.c_uint64) for k in ("total", "avail", "a", "b", "c", "d", "e")]
    m = M(); m.n = ctypes.sizeof(M); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)); return m.avail/2**30

def card():
    import gpu; return gpu

def ask_qwen(prompt, on_card, log):
    s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close(); key = secrets.token_hex(12)
    a = [SERVER, "-m", MODEL, "--host", "127.0.0.1", "--port", str(port), "--api-key", key, "-c", "4096", "--jinja", "--reasoning-budget", "0", "-t", "4"]+([] if on_card else ["--device", "none"])
    p = subprocess.Popen(a, stdout=log, stderr=log, stdin=subprocess.DEVNULL, creationflags=NOWIN, env=dict(os.environ, LLAMA_API_KEY=key))
    try:
        net = urllib.request.build_opener(urllib.request.ProxyHandler({})); url = f"http://127.0.0.1:{port}"; end = time.time()+180
        while True:
            if p.poll() is not None or time.time() > end: raise RuntimeError("Qwen didn't start")
            try: net.open(url+"/health", timeout=3); break
            except OSError: time.sleep(1)
        body = dict(messages=[dict(role="user", content=prompt)], temperature=.9, top_p=.95, presence_penalty=.6, max_tokens=1200, seed=random.randrange(1 << 30), chat_template_kwargs=dict(enable_thinking=False))
        r = json.load(net.open(urllib.request.Request(url+"/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json", "Authorization": "Bearer "+key}), timeout=240))
        return re.sub(r"(?s)<think>.*?</think>", "", r["choices"][0]["message"]["content"])
    finally: p.kill(); p.wait()

def tidy(s):
    s = " ".join(str(s).split()).strip(' "\'').replace("—", ", ").replace("–", ", "); s = "".join(c for c in s if ord(c) < 0x2500)
    return s if s.endswith((".", "!", "?")) else s+"."

def like(a, b): return difflib.SequenceMatcher(None, a.lower(), b.lower()).ratio() > .6

def write(title, facts, slots, say=lambda t: None):
    """one joke for each slot. facts is a short line of things measured from this song"""
    try: used = [l.strip() for l in open(USED, encoding="utf8") if l.strip()][-60:]
    except OSError: used = []
    got = {}; source = "spare lines"
    if os.path.exists(MODEL) and os.path.exists(SERVER):
        say("Qwen is reading up on the song"); about = look_up(title); say("Qwen is writing jokes")
        prompt = ("You write jokes for a YouTube video that takes a song apart into sine waves and rebuilds it. British, dry, a bit absurd, friendly. The jokes appear as captions.\n"
                  f"Song: {title}\nMeasured from it: {facts}\n"+(f"From Wikipedia: {about}\n" if about else "You know nothing else about it, so do not invent facts about the song or artist.\n")
                  +"Write 6 different jokes for each of these moments:\n"+"".join(f"- {k}: {WHAT[k]}\n" for k in slots)
                  +"A good joke names one specific, ordinary, slightly embarrassing thing from British life that could really make that sound, or imagines what a particular person or animal would do on hearing it. "
                  +"For example (do not copy these): 'That is a reversing lorry with ambitions.' 'My nan's doorbell, but she has let herself go.' 'A pigeon has just looked up from its chips.' 'This is the noise a Tesco self-checkout makes when it gives up on you.'\n"
                  +"Bad jokes, never write these: anything about silence, static, a vacuum, feelings or the soul; anything starting with 'It's', 'It is', 'It sounds' or 'Like'.\n"
                  +"Rules: one sentence each, under 85 characters. Plain words. No emojis. Never quote lyrics. Each joke uses a different thing and starts differently."
                  +("\nAlready used, so do something completely different: "+" | ".join(used[-15:]) if used else "")
                  +"\nAnswer with JSON only: {"+", ".join(f'"{k}": ["...", "...", "...", "...", "...", "..."]' for k in slots)+"} /no_think")
        try:
            with open(os.path.join(BASE, "data", "qwen log.txt") if os.path.isdir(os.path.join(BASE, "data")) else os.devnull, "w") as log:
                text = None
                try:
                    say("Qwen is waiting for the graphics card")
                    with card().turn("song jokes", mem=4500, wait=180): say("Qwen is writing jokes"); text = ask_qwen(prompt, True, log); source = "Qwen, on the graphics card"
                except Exception as e: print("jokes: card not used:", type(e).__name__, str(e)[:200], file=log, flush=True)
                if text is None and free_ram() > 7: text = ask_qwen(prompt, False, log); source = "Qwen, on the processor"
            if text: got = json.loads(text[text.find("{"):text.rfind("}")+1])
        except Exception as e: print("jokes:", type(e).__name__, str(e)[:200], file=sys.stderr)
    out = {}
    for k in slots:
        mine = [tidy(j) for j in got.get(k, []) if isinstance(j, str)]; mine = [j for j in mine if not re.match(r"(?i)(it.?s\b|it is\b|it sounds|like )", j) and not re.search(r"(?i)\b(silen\w*|static|vacuum|soul|lorry with ambitions|self-checkout|nan's doorbell|pigeon has just)\b", j)]
        ok = [j for j in mine if 12 < len(j) <= 100 and not any(like(j, u) for u in used+list(out.values()))]
        spare = [j for j in SPARE[k] if j not in used] or SPARE[k]
        out[k] = random.choice(ok) if ok else random.choice(spare)
    try: os.makedirs(os.path.dirname(USED), exist_ok=True); open(USED, "a", encoding="utf8").write("".join(j+"\n" for j in out.values()))
    except OSError: pass
    return out, source

if __name__ == "__main__":
    r, src = write(sys.argv[1] if len(sys.argv) > 1 else "Shiawase", "150 beats a minute, 4,109 notes, lowest bass note 41 waves a second", list(WHAT), print); print(src); print(json.dumps(r, indent=1))
