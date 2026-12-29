"""A video of your own behind the picture while every part plays together. It is lined up with the song by matching the music in it."""
import os, subprocess
import numpy as np, cv2
NOWIN = 0x08000000 if os.name == "nt" else 0; RATE = 100

def beats(path):
    """how suddenly the sound gets louder in low, middle and high, 100 times a second"""
    raw = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-i", path, "-vn", "-t", "900", "-ac", "1", "-ar", "8000", "-f", "f32le", "-"], capture_output=True, creationflags=NOWIN).stdout; x = np.frombuffer(raw, np.float32)
    if len(x) < 8000*5: return None
    n = (len(x)-256)//80+1; w = np.hanning(256).astype(np.float32); out = np.zeros((n, 3))
    for a in range(0, n, 4000):
        s = np.log1p(30*np.abs(np.fft.rfft(np.stack([x[k*80:k*80+256] for k in range(a, min(n, a+4000))])*w, axis=1)))
        out[a:a+len(s)] = np.stack([s[:, 1:8].sum(1), s[:, 8:48].sum(1), s[:, 48:].sum(1)], 1)
    d = np.maximum(0, np.diff(out, axis=0, prepend=out[:1])); return d-d.mean(0)

def line_up(song, video):
    """seconds to add to a time in the song to get the same moment in the video, or None if the music doesn't match"""
    a, b = beats(song), beats(video)
    if a is None or b is None: return None
    N = 1 << int(np.ceil(np.log2(len(a)+len(b)))); f = lambda x: np.fft.rfft(x, N, axis=0); corr = lambda x, y: np.fft.irfft(f(y)*np.conj(f(x)), N, axis=0)          # at lag k: x[t] against y[t+k]
    one = lambda x: np.ones((len(x), 1)); top = corr(a, b).sum(1); ea = corr((a*a).sum(1, keepdims=True), one(b))[:, 0]; eb = corr(one(a), (b*b).sum(1, keepdims=True))[:, 0]; over = corr(one(a), one(b))[:, 0]
    ok = over > min(20*RATE, .6*min(len(a), len(b)))-.5; score = np.where(ok, top/np.sqrt(np.maximum(ea*eb, 1e-9)), 0); k = int(np.argmax(score))
    if score[k] < .12: return None                                                  # a different song scores about .03
    return round((k if k < len(b) else k-N)/RATE, 2)

class Backdrop:
    """hands out frames of the video, already cut to the shape of the picture and darkened so the lines show"""
    def __init__(self, path, W, H, fps, shift=None, dim=.42):
        self.path, self.W, self.H, self.fps, self.shift, self.dim = path, W, H, fps, shift, dim; self.p = None; self.at = 0; self.last = None
        q = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=codec_type:format=duration", "-of", "default=nw=1", path], capture_output=True, text=True, creationflags=NOWIN).stdout
        d = [l[9:] for l in q.splitlines() if l.startswith("duration=")]
        if "codec_type=video" not in q: raise ValueError("I couldn't read a picture from that background video. An MP4 works best.")
        self.length = float(d[0]) if d and d[0] != "N/A" else 1e9
    def _open(self, k):
        self.close(); W, H = self.W, self.H
        vf = f"crop=w='min(iw,ih*{W}/{H})':h='min(ih,iw*{H}/{W})',scale={W}:{H},fps={self.fps}"
        self.p = subprocess.Popen(["ffmpeg", "-v", "error", "-nostdin", "-ss", f"{k/self.fps:.3f}", "-i", self.path, "-an", "-sn", "-vf", vf, "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, creationflags=NOWIN, bufsize=W*H*3); self.at = k
    def get(self, t):
        """the frame at t seconds into the video. Call in order of time; going back starts the reader again"""
        t = min(max(0, t), max(0, self.length-2/self.fps)) if self.shift is not None else t % max(1, self.length-.1); k = int(t*self.fps+1e-6)
        if self.p is None or k < self.at-1 or k > self.at+self.fps*3: self._open(k); self.last = None
        while self.last is None or self.at <= k:
            raw = self.p.stdout.read(self.W*self.H*3)
            if len(raw) < self.W*self.H*3: break                                     # the end: hold the last picture
            self.last = cv2.convertScaleAbs(np.frombuffer(raw, np.uint8).reshape(self.H, self.W, 3), alpha=self.dim); self.at += 1
        return self.last
    def close(self):
        if self.p: self.p.kill(); self.p.stdout.close(); self.p.wait(); self.p = None

def behind(BG, pic, e):
    """the plain background fading into the video"""
    return BG if pic is None or e <= 0 else pic if e >= 1 else cv2.addWeighted(pic, e, BG, 1-e, 0)
