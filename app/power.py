"""how many things to do at once: only what is spare on this PC right now. Everything the app starts runs at low priority, so games and other work go first"""
import os, time, ctypes
def spare():
    """share of the processor that is idle, measured for a third of a second"""
    def now(): a = [ctypes.c_uint64() for _ in range(3)]; ctypes.windll.kernel32.GetSystemTimes(*map(ctypes.byref, a)); return [x.value for x in a]
    a = now(); time.sleep(.35); b = now(); all_ = b[1]-a[1]+b[2]-a[2]; return (b[0]-a[0])/all_ if all_ else 0
def hands(top=10):
    e = os.environ.get("SONGGRAPHS_THREADS")
    if e: return max(1, int(e))
    try: return int(min(top, max(3, os.cpu_count()*spare()-2)))
    except (OSError, AttributeError): return 4
def polite():
    """low priority for this program and everything it starts"""
    try: k = ctypes.windll.kernel32; k.GetCurrentProcess.restype = ctypes.c_void_p; k.SetPriorityClass(ctypes.c_void_p(k.GetCurrentProcess()), 0x4000)
    except (OSError, AttributeError): pass
