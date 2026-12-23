"""Render festival/intro_html/journey.html (오목 AI 발자취 x 환희의 송가 48인 합창) to MP4.

Same frame-exact method as render_summary.py: the page draws any time t with window.seek(t),
so every frame is a screenshot of seek(i / FPS) in headless 1920x1080 Chromium.
Before rendering, this script writes intro_html/data/journey_env.js (the song's loudness per frame,
so the choir stones breathe with the music) and passes the song length as the end cue.

Usage:
  python render_journey.py --audio ode_to_joy_48_chimera_full.wav                # full render -> journey.mp4
  python render_journey.py --audio ode_to_joy_48_chimera_full.wav --preview       # 960x540, 15 fps, quick check
  python render_journey.py --audio x.wav --from 190 --to 230        # render only part of it
  python render_journey.py --audio x.wav --duck-db -20               # 좌절 구간을 더 작게 (0 = 끔)
  python render_journey.py --short --audio ode_to_joy_48_chimera_1min.wav   # 1분 버전 (journey_short.html) -> journey_short.mp4
  python render_journey.py --short --audio x.wav --fps 60 --out a_60fps.mp4 --half-out a_30fps.mp4 --workers 3   # 60 · 30fps 한 번에, 세 토막 동시에
Needs: playwright (chromium), imageio-ffmpeg, soundfile, numpy. Internet for Google Fonts. Port 8794 free.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time

import imageio_ffmpeg
import numpy as np
import soundfile as sf
from playwright.sync_api import sync_playwright

HERE = os.path.dirname(os.path.abspath(__file__))
PORT = 8794

ap = argparse.ArgumentParser()
ap.add_argument("--audio", required=True, help="노래 파일 (합창 + 반주 믹스 권장)")
ap.add_argument("--out", default=os.path.join(HERE, "journey.mp4"))
ap.add_argument("--fps", type=int, default=30)
ap.add_argument("--preview", action="store_true", help="960x540, 15fps 빠른 확인용")
ap.add_argument("--from", dest="t_from", type=float, default=0.0)
ap.add_argument("--to", dest="t_to", type=float, default=None)
ap.add_argument("--duck-db", type=float, default=-10.0, help="좌절 구간에서 줄일 음량(dB). 0이면 끔 (--short 는 항상 끔)")
ap.add_argument("--short", action="store_true", help="1분 버전: journey_short.html + data/journey_short_cues.js")
ap.add_argument("--half-out", default=None, help="한 프레임 걸러 하나씩 절반 fps 영상도 함께 저장 (예: --fps 60 으로 60 · 30fps 를 한 번에)")
ap.add_argument("--workers", type=int, default=1, help="영상을 N 토막으로 나눠 동시에 그린 뒤 이어 붙임 (전체 렌더 전용)")
ap.add_argument("--port", type=int, default=PORT)
ap.add_argument("--silent-part", action="store_true", help=argparse.SUPPRESS)   # --workers 가 쓰는 토막 (소리 · 음량 곡선 없이)
args = ap.parse_args()
PORT = args.port
PAGE, CUES_FILE = ("journey_short.html", "journey_short_cues.js") if args.short else ("journey.html", "journey_cues.js")
if args.short:
    args.duck_db = 0.0
    if args.out == os.path.join(HERE, "journey.mp4"):
        args.out = os.path.join(HERE, "journey_short.mp4")
if args.preview:
    args.fps = 15
    if args.out.endswith(("journey.mp4", "journey_short.mp4")):
        args.out = args.out.replace(".mp4", "_preview.mp4")

# ---- cues (same defaults and design lengths as journey.html) ----
DEFAULT_CUES = {"intro": 0, "verse1": 14, "pre1": 40, "chorus1": 55, "inter1": 80, "verse2": 92, "pre2": 115,
                "chorus2": 128, "bridge": 155, "quiet": 180, "last": 195, "outro": 230, "end": 252}
cues = dict(DEFAULT_CUES)
with open(os.path.join(HERE, "intro_html", "data", CUES_FILE), encoding="utf-8") as f:
    m = re.search(r"\{.*\}", re.sub(r"//.*", "", f.read()), re.S)
    if m:
        cues.update(json.loads(m.group(0)))


def duck_gain(t):
    """좌절 구간 볼륨 곡선 (journey.html 의 duckGain 과 같음)."""
    g = np.ones_like(t)
    if args.duck_db == 0:
        return g
    a, b = cues["verse2"], cues["pre2"]
    sc = min(1.0, (b - a) / (DEFAULT_CUES["pre2"] - DEFAULT_CUES["verse2"]))
    h, lo = a + 9 * sc, 10 ** (args.duck_db / 20)
    x = np.clip((t - a) / 1.5, 0, 1)
    down = 1 + (lo - 1) * (1 - (1 - x) ** 3)
    k = np.clip((t - h) / max(0.1, b - h), 0, 1)
    up = lo * (1 / lo) ** (k * k)
    g = np.where((t >= a) & (t < a + 1.5), down, g)
    g = np.where((t >= a + 1.5) & (t < h), lo, g)
    g = np.where((t >= h) & (t < b), up, g)
    return g


# ---- audio with the ducking applied, then the loudness envelope for the page (window.JOURNEY_ENV) ----
y, sr = sf.read(args.audio, always_2d=True)
y = y * duck_gain(np.arange(len(y)) / sr)[:, None]
ducked = os.path.splitext(args.out)[0] + "_audio.wav"
sf.write(ducked, y.astype(np.float32), sr)
mono = y.mean(1)
dur = len(mono) / sr
ENV_FPS = 30
hop = sr // ENV_FPS
n = len(mono) // hop
rms = np.sqrt((mono[: n * hop].reshape(n, hop) ** 2).mean(1) + 1e-12)
db = 20 * np.log10(rms)
lo, hi = np.percentile(db, 5), np.percentile(db, 99)
env = np.clip((db - lo) / max(hi - lo, 1e-6), 0, 1)
env = np.convolve(env, np.ones(3) / 3, mode="same")   # 살짝 부드럽게
if not args.silent_part:
    os.makedirs(os.path.join(HERE, "intro_html", "data"), exist_ok=True)
    with open(os.path.join(HERE, "intro_html", "data", "journey_env.js"), "w", encoding="utf-8") as f:
        f.write("// generated by render_journey.py from " + os.path.basename(args.audio) + "\n")
        f.write("window.JOURNEY_ENV = " + json.dumps({"fps": ENV_FPS, "v": [round(float(v), 3) for v in env]}) + ";\n")
    print(f"audio {dur:.1f}s, envelope {n} frames written")

if args.workers > 1:
    # 토막 경계는 정수 초 → 프레임 시각이 한 번에 그릴 때와 똑같음. 영상은 다시 압축하지 않고 잇고, 소리는 마지막에 한 번만 입힘
    cut = [round(dur * k / args.workers) for k in range(args.workers)] + [dur]
    outs = [o for o in (args.out, args.half_out) if o]
    seg = lambda o, k: f"{os.path.splitext(o)[0]}_part{k}.mp4"
    cmds = [[sys.executable, os.path.abspath(__file__), "--audio", args.audio, "--fps", str(args.fps), "--duck-db", str(args.duck_db),
             "--from", str(cut[k]), "--to", f"{cut[k + 1]:.4f}", "--port", str(PORT + 1 + k), "--silent-part", "--out", seg(args.out, k)]
            + (["--half-out", seg(args.half_out, k)] if args.half_out else []) + (["--short"] if args.short else [])
            for k in range(args.workers)]
    procs = [subprocess.Popen(c) for c in cmds]
    codes = [p_.wait() for p_ in procs]
    if any(codes):
        sys.exit(f"worker failed: {codes}")
    for o in outs:
        lst = os.path.splitext(o)[0] + "_parts.txt"
        with open(lst, "w", encoding="utf-8") as f:
            f.writelines(f"file '{os.path.abspath(seg(o, k))}'\n" for k in range(args.workers))
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst, "-i", ducked,
                        "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", o], check=True)
        for x in [lst] + [seg(o, k) for k in range(args.workers)]:
            os.remove(x)
        print("done:", o, f"{os.path.getsize(o) / 1e6:.1f} MB")
    os.remove(ducked)
    sys.exit(0)

t0_ = args.t_from
t1_ = min(dur, args.t_to) if args.t_to else dur
W, H, SCALE = (960, 540, 0.5) if args.preview else (1920, 1080, 1)

srv = subprocess.Popen([sys.executable, "-m", "http.server", str(PORT), "--bind", "127.0.0.1", "--directory", HERE],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
time.sleep(1.5)
try:
    with sync_playwright() as p:
        b = p.chromium.launch(executable_path=os.environ.get("CHROMIUM_PATH") or None)
        page = b.new_page(viewport={"width": 1920, "height": 1080}, device_scale_factor=SCALE)
        page.goto(f"http://127.0.0.1:{PORT}/intro_html/{PAGE}?capture=1&dur={dur:.3f}")
        page.wait_for_function("window.READY === true", timeout=60000)
        frames = int(round((t1_ - t0_) * args.fps))

        def encoder(fps, out):
            return subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
                                     "-f", "image2pipe", "-framerate", str(fps), "-i", "-",
                                     *([] if args.silent_part else ["-ss", f"{t0_:.3f}", "-i", ducked, "-t", f"{t1_ - t0_:.3f}"]),
                                     "-vf", f"scale={W}:{H}",
                                     "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18" if not args.preview else "26",
                                     "-preset", "slow" if not args.preview else "veryfast",
                                     *([] if args.silent_part else ["-c:a", "aac", "-b:a", "192k"]), "-movflags", "+faststart", out],
                                    stdin=subprocess.PIPE)
        ffs = [(1, encoder(args.fps, args.out))] + ([(2, encoder(args.fps // 2, args.half_out))] if args.half_out else [])
        st = time.time()
        for i in range(frames):
            t = t0_ + i / args.fps
            page.evaluate(f"window.seek({t})")
            png = page.screenshot(type="png")
            for step, ff in ffs:
                if i % step == 0:
                    ff.stdin.write(png)
            if i % 300 == 0:
                print(f"frame {i}/{frames} ({time.time() - st:.0f}s)", flush=True)
        for _, ff in ffs:
            ff.stdin.close()
            if ff.wait() != 0:
                sys.exit("ffmpeg failed")
        b.close()
    for o in filter(None, (args.out, args.half_out)):
        print("done:", o, f"{os.path.getsize(o) / 1e6:.1f} MB")
finally:
    srv.terminate()
    if os.path.exists(ducked):
        os.remove(ducked)
