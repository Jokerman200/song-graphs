"""Follows one voice (a bass or a singer) through every slide: the YIN method (de Cheveigne and Kawahara, 2002), with the smoothest path through its guesses"""
import numpy as np
from scipy.signal import resample_poly
HOP = .010
def track(m, sr, lo, hi, page):
    """gives [(start, length, pitch times, pitches, loudness)] in seconds and MIDI numbers"""
    q = 4 if hi < 500 else 3; x = resample_poly(m, 1, q); r = sr//q; top = int(r/440/2**((lo-69)/12))+2; W = max(top, int(.030*r)); N = int(page/HOP)+4; F = 1 << int(np.ceil(np.log2(W+top*2))); x = np.pad(x, (W//2, W+top+r))
    grid = np.arange(lo, hi, .1); tau = r/(440*2**((grid-69)/12)); C = np.zeros((N, len(grid))); ld = np.zeros(N)
    for i in range(N):
        a = int(i*HOP*r); y = x[a:a+W+top]; c = np.fft.irfft(np.fft.rfft(y, F)*np.conj(np.fft.rfft(y[:W], F)), F)[:top]; e = np.r_[0, np.cumsum(y**2)]; d = np.maximum(0, e[W]+(e[W+np.arange(top)]-e[np.arange(top)])-2*c); d[0] = 0; cm = d*np.arange(top)/(np.cumsum(d)+1e-12); cm[0] = 1; C[i] = np.interp(tau, np.arange(top), cm); ld[i] = np.sqrt((y[W//2-W//4:W//2+W//4]**2).mean())
    C = np.minimum(C, 1.5)+.004*(grid[-1]-grid)/12*0+np.linspace(.06, 0, len(grid))                                     # between octaves that fit equally well, the higher one is the real note
    on = ld > ld.max()*.018; cost = np.zeros_like(C); back = np.zeros(C.shape, int); cost[0] = C[0]; D = np.minimum(.12*np.abs(grid[:, None]-grid[None]), .45)
    for i in range(1, N): z = cost[i-1][None]+D*(1. if on[i] and on[i-1] else .1); back[i] = z.argmin(1); cost[i] = z[np.arange(len(grid)), back[i]]+C[i]*(1 if on[i] else .1)
    p = [int(cost[-1].argmin())]
    for i in range(N-1, 0, -1): p.append(back[i][p[-1]])
    pit = grid[np.array(p[::-1])]; pit = np.convolve(np.pad(pit, 1, "edge"), [.25, .5, .25], "valid")
    # a new note: the sound starts, jumps up in loudness, or the pitch leaps
    db = 20*np.log10(ld+1e-7); h = int(.004*sr); e = np.sqrt((m[:len(m)//h*h].reshape(-1, h)**2).mean(1)); e = 20*np.log10(np.convolve(e, np.ones(5)/5, "same")+1e-7); cuts = []; last = -9
    for i in range(N):
        k = int(i*HOP/.004); rise = e[min(len(e)-1, k+6)]-e[max(0, k-2)]; jump = abs(pit[min(N-1, i+2)]-pit[max(0, i-2)]) > 1.4
        if on[i] and (i == 0 or not on[i-1] or (rise > 5 and db[min(N-1, i+3)] > db.max()-26) or jump) and i-last >= 6: cuts.append(i); last = i
    out = []
    for a, b in zip(cuts, cuts[1:]+[N-3]):
        off = [i for i in range(a+1, b) if not on[i]]; b = off[0] if off else b
        if b-a >= 4: out.append((a*HOP, (b-a)*HOP, np.arange(b-a+1)*HOP, pit[a:b+1], float(ld[a:b].max()/ld.max())))
    return out
