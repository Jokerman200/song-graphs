"""python split.py in.npy out.npy: splits a song into drums, bass, other and vocals on the graphics card. Runs in its own Python and waits for its turn in the shared queue.
Exit code 75 = the card was busy too long, anything else but 0 = it didn't work; listen.py then uses the processor instead"""
import os, sys, time, logging; logging.disable(logging.WARNING)
import numpy as np, torch
try: import gpu                                                                # optional: a shared queue, if several programs take turns on the graphics card
except ImportError:
    import contextlib
    class gpu:
        class Busy(Exception): pass
        turn = staticmethod(lambda *a, **k: contextlib.nullcontext())
from demucs.pretrained import get_model; from demucs.apply import apply_model
if not torch.cuda.is_available(): sys.exit(3)
w = torch.from_numpy(np.load(sys.argv[1])); m = get_model("htdemucs"); m.eval()              # everything is ready before asking for the card
try:
    with gpu.turn("Song Graphs: splitting a song", mem=2300, wait=float(os.environ.get("SONGGRAPHS_WAIT", 45)), tell=lambda s: print("waiting:", s, flush=True)):
        t = time.time(); print("go", flush=True)
        with torch.no_grad(): y = apply_model(m, w[None], shifts=0, split=True, overlap=.2, device="cuda")[0].cpu().numpy()
        torch.cuda.empty_cache(); print("card seconds", round(time.time()-t, 1), "MB", torch.cuda.max_memory_allocated() >> 20, flush=True)
except gpu.Busy: sys.exit(75)
np.save(sys.argv[2], y); print(",".join(m.sources), flush=True)
