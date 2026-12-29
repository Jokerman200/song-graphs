"""Makes each video differ from the last ones: title, opening, order of the parts, what is written on screen, colours and the question at the end.
Plain Python, no AI. It remembers what it chose, and takes whatever was used longest ago."""
import os, json, random
HERE = os.path.dirname(os.path.abspath(__file__)); UP = os.path.dirname(HERE)
BASE = UP
STATE = os.environ.get("SONGGRAPHS_VARIETY") or os.path.join(BASE, "data", "variety.json")

TITLES = ["How I made {t} with maths", "{t}, but every sound is an equation", "I rebuilt {t} out of waves", "What {t} looks like as maths", "{notes} notes: taking {t} apart",
          "The equations hiding inside {t}", "Taking {t} to pieces, then putting it back", "Your maths teacher never played you {t}", "{t}, one wave at a time", "{parts} equations try to play {t}",
          "Can maths pull off {t}?", "I drew every sound in {t}"]

# the order the parts are built in. Something with a voice or a beat always comes before the tune and the chords, which are thin on their own
ORDERS = [["lead", "kick", "hat", "bass", "pluck", "pad"], ["kick", "hat", "bass", "lead", "pluck", "pad"], ["bass", "kick", "lead", "hat", "pluck", "pad"], ["lead", "pluck", "kick", "hat", "bass", "pad"]]

# (what you hear first, the two things written after it)
OPENINGS = [
    ("all", ["This is {t}. Every sound in that was made by an equation. The quiet music you can hear now is the real song.", "I measured the real song, turned it into numbers, and built it again out of waves. Here is how."]),
    ("voice", ["That ghost is the singer of {t}, made entirely from maths. The quiet music now is the real song.", "If equations can do that to a voice, the rest of the band is in trouble. Let's build it."]),
    ("beat", ["That is the rhythm of {t}, and no drum was involved. The quiet music now is the real song.", "Every hit is an equation. So is everything else we are about to add."]),
    ("bass", ["That is the low end of {t}, drawn by an equation. The quiet music now is the real song.", "Everything else gets built to sit with it, a part at a time."]),
    ("all", ["Spoiler: that is where we end up. {t}, rebuilt from nothing but equations. The quiet music now is the original.", "{notes} notes had to be measured to get there. Here they come, a part at a time."]),
]

LINES = {
    "one_wave": ["Everything here is built from this. One wave, one note.", "This is the only ingredient. One smooth wave.", "Here is your building block. It is not much yet.", "All of it starts with this: one wave, holding one note."],
    "tune": ["{lead}{name}. There are {many} notes in this bit. Here they are with just one wave each.", "{lead}{name}: {many} notes. One wave apiece, to begin with.", "{lead}{name}. I found {many} notes here. This is them, undressed."],
    "pad": ["{lead}{name}. Same trick, but up to {together} notes at the same time. One wave each.", "{lead}{name}. Now notes stack, up to {together} at once, one wave each.", "{lead}{name}. These arrive in groups of up to {together}. Plain waves first."],
    "bass": ["{lead}{name}. Its lowest note is only {hz} waves a second.", "{lead}{name}, down where a wave happens {hz} times a second.", "{lead}{name}. At its deepest it manages {hz} waves a second."],
    "lead_end": ["One wave first.", "Start with one wave.", "Here is the thin version."],
    "second": ["Now add a second wave. It goes twice as fast, and it is {how}.", "Second wave in. This time it is {how}.", "A second wave joins, twice the speed, {how}."],
    "five": ["Then a third, a fourth and a fifth. Every one gets its own speed and its own loudness.", "Three more. Hear it getting brighter?", "Up to five.", "Five waves now. It is starting to have a personality."],
    "many": ["And {K} waves later, it starts to sound like {name}.", "Jump to {K} waves, and there is {name}.", "{K} waves in, you would recognise {name}."],
    "drop": ["Look at the start of each note. It drops {fall} semitones in a blink. That is where the punch comes from.", "Every note opens with a quick {fall} semitone fall. That is the thump."],
    "plays": ["So this one equation plays all of {name}.", "Here is {name} from a single equation.", "One line of maths, and that is {name} done."],
    "plays_pad": ["One equation, and it plays every chord.", "Every chord, from the same equation.", "That single line handles all the chords."],
    "company": ["Our robot singer is keeping it company.", "The robot singer has come back to help.", "The singer is staying on for this one."],
    "kick": ["{lead}{name}. It sounds like a drum. It is actually one wave falling over.", "{lead}{name}. No drum here, only a wave sliding downhill.", "{lead}{name}. One wave, pushed off a ledge."],
    "kick_full": ["At full speed, though, that is a kick.", "Put it back to full speed and it thumps.", "Played properly, there is your kick."],
    "noise": ["{lead}{name}. These are not waves at all. They are random numbers.", "{lead}{name}. No waves this time, only dice rolls.", "{lead}{name}. This is pure randomness."],
    "fade": ["Make them fade away very fast, and random numbers turn into a clap.", "Cut them off quickly and the hiss becomes a clap.", "Let each burst die fast, and you have a clap."],
    "hits": ["Every hit lands where it does in the real song.", "Each one is placed where the song puts it.", "The timing is copied hit for hit."],
    "together": ["{count} parts. {count} equations. Let's stack them up.", "Time to put all {count} in the same room.", "Now the {count} of them, one on top of another.", "{count} parts built. Watch them pile up."],
    "whole": ["Everyone is in. Here is the rest of the song.", "That is all of them. Enjoy the rest: {notes} notes in total.", "Full band. Sit back.", "Now just let it play."],
    "bye": ["So that was {t}. {notes} notes, about {waves} little waves, and all of it just maths.", "{t}, finished: {waves} waves doing an impression of a band.", "That is {t}, held together by {notes} notes and some algebra.", "Done. {t} needed about {waves} waves, and none of them complained."],
    "ask": ["What song should I take apart next?", "Which part fooled you best?", "What should the equations attempt next?", "Name a song you think maths cannot do.", "Which sound would you have built differently?"],
    "short_two": ["as {parts} equations", "but it's all maths", "rebuilt from waves", "without the recording", "{parts} equations at once"],
    "short_ask": [("What should I", "make next?"), ("Which part", "was best?"), ("Can maths do", "your song?"), ("What did it", "get wrong?"), ("Name the next", "victim.")],
    "short_all": ["Now all {count} together", "Everything at once", "The full stack", "And all together now"],
}
# background colours, blue green red: (middle glow added on top, edge)
LOOKS = [((30, 18, 11), (26, 17, 13)), ((34, 10, 26), (24, 12, 20)), ((14, 26, 10), (14, 20, 12)), ((8, 14, 34), (12, 12, 24)), ((30, 26, 6), (22, 20, 10))]

class Choice:
    """the choices for one video"""
    def __init__(self):
        try: self.old = json.load(open(STATE, encoding="utf8"))
        except (OSError, ValueError): self.old = {}
        self.now = {}
    def pick(self, key, options):
        if key not in self.now:
            seen = self.old.get(key, []); age = lambda i: seen[::-1].index(i) if i in seen[::-1] else len(seen)+1
            best = max(age(i) for i in range(len(options))); self.now[key] = random.choice([i for i in range(len(options)) if age(i) == best])
        return options[self.now[key] % len(options)]
    def line(self, key, **v): return self.pick(key, LINES[key]).format(**v)
    def save(self):
        for k, i in self.now.items(): self.old[k] = (self.old.get(k, [])+[i])[-12:]
        try: os.makedirs(os.path.dirname(STATE), exist_ok=True); json.dump(self.old, open(STATE, "w", encoding="utf8"))
        except OSError: pass
    def titles(self, **v):
        """the title to use, and two spares"""
        first = self.pick("title", TITLES); spare = random.sample([x for x in TITLES if x != first], 2); return [x.format(**v) for x in [first]+spare]
