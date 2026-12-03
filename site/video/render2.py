import os, subprocess, sys
from pathlib import Path
sys.path.insert(0, "/tmp/vid2")
import compose2 as K
OUT = Path("/tmp/vid2/scenes"); OUT.mkdir(exist_ok=True)
ENC = ["-c:v", "libx264", "-crf", "18", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-r", "30"]
FADE = 0.4
only = set(sys.argv[1:])
def fades(dur): return f"fade=t=in:st=0:d={FADE},fade=t=out:st={dur - FADE:.3f}:d={FADE}"
def probe(p): return float(subprocess.check_output(["ffprobe","-v","error","-show_entries","format=duration","-of","csv=p=0",str(p)]))
for name, fn, dur in K.SCENES:
    if only and name not in only: continue
    tmp, final = OUT / f"{name}.tmp.mp4", OUT / f"{name}.mp4"
    if name == "10_site":
        lst = "/tmp/vid2/rec/list.txt"
        dur = sum(float(l.split()[1]) for l in open(lst) if l.startswith("duration"))
        subprocess.run(["ffmpeg","-y","-loglevel","error","-f","concat","-safe","0","-i",lst,
                        "-vf",f"fps=30,format=yuv420p,trim=duration={dur:.3f},{fades(dur)}",*ENC,str(tmp)],check=True)
    elif dur is not None:
        png = OUT / f"{name}.png"; fn().save(png)
        subprocess.run(["ffmpeg","-y","-loglevel","error","-framerate","30","-i",str(png),
               "-vf",f"format=yuv420p,loop=-1:1,trim=duration={dur},{fades(dur)}",*ENC,str(tmp)],check=True)
    else:
        frame, n = fn(); dur = n / 30
        p = subprocess.Popen(["ffmpeg","-y","-loglevel","error","-f","rawvideo","-pix_fmt","rgb24","-s","1920x1080","-r","30",
                              "-i","-","-vf",fades(dur),*ENC,str(tmp)], stdin=subprocess.PIPE)
        for i in range(n): p.stdin.write(frame(i).convert("RGB").tobytes())
        p.stdin.close()
        if p.wait() != 0: raise SystemExit(f"ffmpeg failed on {name}")
    os.replace(tmp, final); print(name, f"{probe(final):.2f}s", flush=True)
lst = OUT / "list.txt"; lst.write_text("".join(f"file '{OUT / (n + '.mp4')}'\n" for n, _, _ in K.SCENES))
subprocess.run(["ffmpeg","-y","-loglevel","error","-f","concat","-safe","0","-i",str(lst),"-c","copy","-movflags","+faststart","/tmp/vid2/anvil_demo.tmp.mp4"],check=True)
os.replace("/tmp/vid2/anvil_demo.tmp.mp4","/tmp/vid2/anvil_demo_full.mp4")
print("total", probe("/tmp/vid2/anvil_demo_full.mp4"))
