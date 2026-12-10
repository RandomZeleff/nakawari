# Training samples for the light GMFSS fusion, cut from local videos.
#
#   py -3.13 -B tools/nakawari/triplets.py --out <dir> [--per 2000] "video.mp4" "video.mp4!720-840" "video.mp4@720-840" ...
#
# !a-b leaves those seconds out (kept for validation); @a-b takes only them.
# Anime holds drawings for 2 or 3 frames: frames are first grouped into drawings. A sample is made of three
# consecutive drawings A, M, B without a scene cut. When A and M stay on screen equally long, M is a usable ground
# truth at t = 0.5 (flag 1); otherwise the sample only serves as an (A, B) pair for the teacher (flag 0).
# At most --per samples per video, drawn with a strong preference for large motion; the bottom of the frame
# (burned-in subtitles) is left out. Writes <out>/samples.bin (N x 3 x 384 x 384 x 3, u8), flags.bin, motion.bin
# and sources.json; never committed.
import os, sys, subprocess, json, argparse, heapq, re
import numpy as np

CROP = 384
ap = argparse.ArgumentParser()
ap.add_argument('--out', required=True)
ap.add_argument('--per', type=int, default=2000)
ap.add_argument('videos', nargs='+')
args = ap.parse_args()
OUT = args.out
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(1)
FPS = 24000 / 1001


def parse(spec):
    m = re.match(r'^(.*?)([!@])([\d.]+)-([\d.]+)$', spec)
    return (m[1], m[2], float(m[3]), float(m[4])) if m else (spec, None, 0, 0)


def frames(path):
    info = json.loads(subprocess.check_output(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
                                               'stream=width,height', '-of', 'json', path]))['streams'][0]
    w, h = info['width'], info['height']
    if h > 720:
        w, h = round(w * 720 / h / 2) * 2, 720
    cmd = ['ffmpeg', '-v', 'error', '-i', path, '-vf', f'scale={w}:{h}:flags=area', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-']
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    n = w * h * 3
    while True:
        buf = p.stdout.read(n)
        if len(buf) < n:
            break
        yield np.frombuffer(buf, np.uint8).reshape(h, w, 3)[:max(CROP, int(h * 0.82))]
    p.wait()


def blocks(a, b):
    """Mean absolute difference per 16 x 16 block, on a half-size gray image."""
    d = np.abs(a.astype(np.int16) - b.astype(np.int16))
    h, w = d.shape[0] // 16 * 16, d.shape[1] // 16 * 16
    return d[:h, :w].reshape(h // 16, 16, w // 16, 16).mean((1, 3))


def small(f):
    return (f[::2, ::2].astype(np.uint16).sum(2) // 3).astype(np.uint8)


def crop_of(three):
    """A 384 x 384 window where something moves: the busiest of a few random ones."""
    h, w = three[0].shape[:2]
    best, score = None, -1
    for _ in range(6):
        y, x = rng.integers(0, h - CROP + 1), rng.integers(0, w - CROP + 1)
        s = np.abs(three[0][y:y + CROP:4, x:x + CROP:4].astype(np.int16) - three[2][y:y + CROP:4, x:x + CROP:4]).mean()
        if s > score:
            best, score = (y, x), s
    y, x = best
    return np.stack([f[y:y + CROP, x:x + CROP] for f in three]), score


total, supervised, sources = 0, 0, []
SIZE = 3 * CROP * CROP * 3
with open(os.path.join(OUT, 'samples.bin'), 'w+b') as fs, open(os.path.join(OUT, 'flags.bin'), 'wb') as ff, \
        open(os.path.join(OUT, 'motion.bin'), 'wb') as fm:
    for spec in args.videos:
        path, mode, start, end = parse(spec)
        base = total
        drawings = []   # [frame, frames on screen, preceded by a cut]
        prev = None
        kept = []       # heap of (key, slot, even, score): weighted sampling without replacement

        def emit():
            if len(drawings) < 3:
                return
            a, m, b = drawings[-3:]
            if m[2] or b[2]:
                return
            c, score = crop_of([a[0], m[0], b[0]])
            # nothing moves, or a flash / effect that no motion explains
            if score < 2.0 or score > 70 or abs(float(c[0].mean()) - float(c[2].mean())) > 20:
                return
            key = rng.random() ** (1.0 / (min(score, 40.0) / 10.0) ** 2)
            if len(kept) >= args.per:
                if key <= kept[0][0]:
                    return
                slot = heapq.heappop(kept)[1]
            else:
                slot = len(kept)
            fs.seek((base + slot) * SIZE)
            fs.write(c.tobytes())
            heapq.heappush(kept, (key, slot, int(a[1] == m[1] and a[1] <= 3), float(score)))

        for i, f in enumerate(frames(path)):
            inside = mode and start <= i / FPS < end
            if mode == '@' and i / FPS >= end:
                break
            if (mode == '!' and inside) or (mode == '@' and not inside):
                prev, drawings = None, []
                continue
            g = small(f)
            if prev is None:
                drawings.append([f, 1, True])
            else:
                d = blocks(prev, g)
                if d.max() < 6 and d.mean() < 1.2:   # same drawing, compression noise aside
                    drawings[-1][1] += 1
                    prev = g
                    continue
                cut = d.mean() > 28 or (d > 30).mean() > 0.45
                # the previous drawing is complete (its duration is known): the triplet ending on it can be judged
                emit()
                drawings.append([f, 1, bool(cut)])
                del drawings[:-3]
            prev = g
        emit()
        kept.sort(key=lambda k: k[1])
        ff.write(bytes(k[2] for k in kept))
        fm.write(np.array([k[3] for k in kept], np.float32).tobytes())
        total += len(kept)
        sup = sum(k[2] for k in kept)
        supervised += sup
        sources.append({'name': os.path.basename(path), 'count': len(kept)})
        print(f'{os.path.basename(path)}: {len(kept)} samples, {sup} with ground truth', flush=True)
    fs.truncate(total * SIZE)
json.dump(sources, open(os.path.join(OUT, 'sources.json'), 'w'), indent=1)
print(f'total: {total} samples, {supervised} with ground truth')
