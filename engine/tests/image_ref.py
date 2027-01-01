#!/usr/bin/env python3
"""Makes pictures of every kind image.cpp reads and what Pillow makes of them: image_ref.py DIR [PHOTO...]
Writes DIR/cases.txt for image_test. ImageMagick (`magick`) and libjpeg-turbo's `cjpeg` (in PATH or $CJPEG) add the cases Pillow cannot write."""
import hashlib, io, os, random, re, shutil, struct, subprocess, sys, warnings, zlib
import numpy as np
from PIL import Image, ImageDraw, ImageOps

out, photos = sys.argv[1], sys.argv[2:]
os.makedirs(out, exist_ok=True)
warnings.simplefilter("ignore")
Image.MAX_IMAGE_PIXELS = None
seed = int(os.environ.get("SEED", 1))
rng, rnd = np.random.default_rng(seed), random.Random(seed)
magick, cjpeg = shutil.which("magick"), os.environ.get("CJPEG") or shutil.which("cjpeg")
cases, seen = [], {}


def raw(im):
    data = im.tobytes()
    name = hashlib.sha1(data).hexdigest()[:16] + ".rgb"
    if name not in seen:
        seen[name] = open(f"{out}/{name}", "wb").write(data)
    return f"{im.width} {im.height} {name}"


def alpha(name):
    """the alpha channel, or - if all of it is opaque; image.cpp keeps none of a BMP's"""
    im = Image.open(f"{out}/{name}")
    if im.mode.startswith("I"): a = np.where(np.asarray(im) == im.info.get("transparency", -1), 0, 255).astype("uint8").tobytes()
    else: a = b"" if name.endswith(".bmp") else im.convert("RGBA").getchannel("A").tobytes()
    if a.count(255) == len(a):
        return "-"
    file = hashlib.sha1(a).hexdigest()[:16] + ".a"
    if file not in seen:
        seen[file] = open(f"{out}/{file}", "wb").write(a)
    return file


def case(name, data, pads=()):
    """a file, and the sizes to pad it to; Pillow says what should come out"""
    open(f"{out}/{name}", "wb").write(data)
    try:
        im = ImageOps.exif_transpose(Image.open(f"{out}/{name}"))  # upright, and grey of 16 bits by its high byte: not as the published code
        im = (Image.fromarray((np.asarray(im) >> 8).astype("uint8")) if im.mode.startswith("I") else im).convert("RGB")
    except Exception:
        cases.append(f"throws {name}")
        return
    cases.append(f"decode {name} {raw(im)} {alpha(name)}")
    for size in pads:
        cases.append(f"pad {name} {raw(ImageOps.pad(im, size, color=(127, 127, 127)))}")


def save(im, fmt, **kw):
    b = io.BytesIO()
    im.save(b, fmt, **kw)
    return b.getvalue()


def smooth(w, h):
    x, y = np.meshgrid(np.linspace(0, 1, w), np.linspace(0, 1, h))
    return Image.fromarray(np.stack([255 * x, 255 * y, 127 + 120 * np.sin(7 * x + 5 * y)], -1).astype(np.uint8))


def noise(w, h):
    return Image.fromarray(rng.integers(0, 256, (h, w, 3), np.uint8))


def text(w, h):
    im = Image.new("RGB", (w, h), (250, 250, 245))
    d = ImageDraw.Draw(im)
    for y in range(0, h, 12):
        d.text((3, y), " ".join(rnd.choice(["alpha", "beta", "x = 1;", "0123", "(r820)", "fjord"]) for _ in range(w // 30 + 1)), fill=tuple(rnd.randrange(160) for _ in range(3)))
    d.rectangle((w // 2, h // 3, max(w // 2, w - 2), h // 2), fill=(200, 30, 40))
    return im


def flat(w, h):
    return Image.new("RGB", (w, h), (13, 200, 77))


def mixed(w, h):
    im = smooth(w, h)
    im.paste(noise(w, h), (w // 2, 0))
    im.paste(text(w, h), (0, h // 2))
    return im


def cmyk(w, h):
    return Image.merge("CMYK", (*mixed(w, h).split(), smooth(h, w).rotate(90, expand=True).convert("L")))


made = {"smooth": smooth, "noise": noise, "text": text, "flat": flat, "mixed": mixed}
sizes = [(1, 1), (1, 9), (9, 1), (2, 2), (3, 3), (7, 5), (5, 7), (8, 8), (16, 16), (17, 33), (31, 17), (64, 48), (97, 61)]
some = [(1, 1), (3, 2), (7, 5), (17, 33), (100, 75)]
big = [(640, 427)]


# PNG, written by hand: every colour type and depth, interlaced or not, every filter
def png(w, h, depth, kind, lace, filters, level=6, strategy=0, split=0, data=None, plte=True, key=None):
    channels = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}[kind]
    bits = depth * channels
    if data is None:
        px = rng.integers(0, 256, (h, (w * bits + 7) // 8), np.uint8)
        if bits >= 8 and rnd.random() < 0.5:
            px = (np.cumsum(px // 40, 1) + np.arange(h)[:, None] * 3).astype(np.uint8)
    else:
        px = data
    def samples(ys, xs):
        if bits >= 8:
            return px.reshape(h, w, bits // 8)[ys][:, xs].reshape(len(ys), -1)
        flat_bits = np.unpackbits(px, axis=1)[:, : w * bits].reshape(h, w, bits)
        return np.packbits(flat_bits[ys][:, xs].reshape(len(ys), -1), axis=1)
    passes = [(0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4), (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2)] if lace else [(0, 0, 1, 1)]
    body, bpp = bytearray(), max(1, bits // 8)
    for x0, y0, dx, dy in passes:
        ys, xs = np.arange(y0, h, dy), np.arange(x0, w, dx)
        if not len(ys) or not len(xs):
            continue
        rows = samples(ys, xs).astype(np.int32)
        up = np.zeros(rows.shape[1], np.int32)
        for row in rows:
            f = rnd.choice(filters)
            a = np.concatenate([np.zeros(bpp, np.int32), row])[: len(row)]
            c = np.concatenate([np.zeros(bpp, np.int32), up])[: len(row)]
            pa, pb, pc = abs(up - c), abs(a - c), abs(a + up - 2 * c)
            guess = [0, a, up, (a + up) // 2, np.where((pa <= pb) & (pa <= pc), a, np.where(pb <= pc, up, c))][f]
            body += bytes([f]) + ((row - guess) & 255).astype(np.uint8).tobytes()
            up = row
    z = zlib.compressobj(level, zlib.DEFLATED, 15, 9, strategy)
    z = z.compress(bytes(body)) + z.flush()
    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))
    f = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, depth, kind, 0, 0, lace)) + chunk(b"tEXt", b"a\0b")
    if kind == 3 and plte:
        n = rnd.choice([1 << depth, max(1, (1 << depth) - 3)])
        one = bytearray(b"\xff" * n)  # one entry clear and the others opaque is a case of its own in Pillow
        one[rnd.randrange(n)] = 0
        f += chunk(b"PLTE", rng.integers(0, 256, n * 3, np.uint8).tobytes()) + chunk(b"tRNS", rnd.choice([bytes(one), bytes(rnd.randrange(11, 256) for _ in range(rnd.randrange(n + 1)))]))
    if key and kind in (0, 2):  # a colour to be clear: a sample as stored, as Pillow shows it, or high and low byte swapped
        if bits >= 8:
            v = px.reshape(-1, bits // 8)[rnd.randrange(w * h)].tobytes()
            v = [int.from_bytes(v[i : i + depth // 8], "big") for i in range(0, len(v), depth // 8)]
        else:
            v = [rnd.randrange(1 << depth)]
        f += chunk(b"tRNS", b"".join(struct.pack(">H", {"stored": x, "shown": x * 255 // ((1 << depth) - 1), "swapped": (x >> 8 | x << 8) & 0xFFFF}[key]) for x in v))
    parts = [z] if not split else [z[i : i + split] for i in range(0, len(z), split)]
    return f + b"".join(chunk(b"IDAT", p) for p in parts) + chunk(b"IEND", b"")


for kind, depths in ((0, (1, 2, 4, 8, 16)), (2, (8, 16)), (3, (1, 2, 4, 8)), (4, (8, 16)), (6, (8, 16))):
    for depth in depths:
        for lace in (0, 1):
            for w, h in sizes:
                case(f"t{kind}d{depth}i{lace}_{w}x{h}.png", png(w, h, depth, kind, lace, [0, 1, 2, 3, 4], split=rnd.choice([0, 0, 7, 100])))
            for f in range(5):
                case(f"t{kind}d{depth}i{lace}f{f}.png", png(41, 23, depth, kind, lace, [f]))
            for key in ("stored", "shown", "swapped") if kind in (0, 2) else ():
                for i in range(3):
                    data = rng.integers(0, 256, (29, (37 * depth * (kind + 1) + 7) // 8), np.uint8)
                    if depth == 16 and i:  # few values over 255, or grey is all white
                        data[:, ::2] = 0
                    case(f"t{kind}d{depth}i{lace}{key}{i}.png", png(37, 29, depth, kind, lace, [0, 1, 4], key=key, data=data))
for level, strategy in ((0, 0), (1, 0), (9, 0), (6, zlib.Z_FIXED), (6, zlib.Z_RLE), (6, zlib.Z_HUFFMAN_ONLY), (6, zlib.Z_FILTERED)):
    case(f"z{level}s{strategy}.png", png(300, 200, 8, 2, 0, [0, 1, 2, 3, 4], level, strategy))
    case(f"z{level}s{strategy}t.png", png(300, 200, 8, 2, 0, [0], level, strategy, data=np.asarray(text(300, 200)).reshape(200, -1)))
case("nopalette.png", png(9, 9, 8, 3, 0, [0], plte=False))
for w, h in big:
    for n, f in made.items():
        im = f(w, h)
        case(f"{n}.png", save(im, "PNG"), [(1024, 1024), (100, 300)] if n in ("text", "noise") else [])
        case(f"{n}_p.png", save(im.quantize(rnd.choice([3, 16, 200])), "PNG"))
        case(f"{n}_a.png", save(im.convert("RGBA"), "PNG", compress_level=1))
case("i16.png", save(Image.fromarray((np.arange(5000).reshape(50, 100) * 13 % 65536).astype(np.uint16)), "PNG"))
case("moving.png", save(text(60, 40), "PNG", save_all=True, append_images=[flat(60, 40), noise(60, 40)]))
case("moving_default.png", save(text(60, 40), "PNG", save_all=True, default_image=True, append_images=[flat(60, 40), noise(60, 40)]))

# JPEG
for n, f in made.items():
    for w, h in sizes if n in ("mixed", "noise") else some:
        im = f(w, h)
        for sub in ("4:4:4", "4:2:2", "4:2:0"):
            case(f"{n}_{sub.replace(':', '')}_{w}x{h}.jpg", save(im, "JPEG", quality=rnd.choice([1, 30, 75, 90, 100]), subsampling=sub, optimize=rnd.random() < 0.5))
            case(f"{n}_{sub.replace(':', '')}p_{w}x{h}.jpg", save(im, "JPEG", quality=rnd.choice([1, 30, 75, 90, 100]), subsampling=sub, progressive=True))
        case(f"{n}_grey_{w}x{h}.jpg", save(im.convert("L"), "JPEG", progressive=rnd.random() < 0.5))
        case(f"{n}_rgb_{w}x{h}.jpg", save(im, "JPEG", keep_rgb=True))
        case(f"{n}_cmyk_{w}x{h}.jpg", save(cmyk(w, h), "JPEG", quality=rnd.choice([80, 100]), progressive=rnd.random() < 0.5))
for w, h in big:
    for n, f in made.items():
        im = f(w, h)
        for q in (5, 50, 85, 100):
            case(f"{n}_q{q}.jpg", save(im, "JPEG", quality=q, subsampling=rnd.choice(["4:2:0", "4:2:2", "4:4:4"])), [(rnd.randrange(1, 900), rnd.randrange(1, 900))])
        case(f"{n}_rst.jpg", save(im, "JPEG", restart_marker_blocks=rnd.randrange(1, 40)))
        case(f"{n}_rstp.jpg", save(im, "JPEG", progressive=True, restart_marker_rows=1))
rgbk = save(cmyk(75, 50), "JPEG", quality=95)
at = rgbk.index(b"Adobe")
for transform in (0, 1, 2):
    case(f"adobe4_{transform}.jpg", rgbk[: at + 11] + bytes([transform]) + rgbk[at + 12 :])
case("adobe4_none.jpg", rgbk[: at - 4] + rgbk[at + 12 :])
three = save(mixed(75, 50), "JPEG", keep_rgb=True)
at = three.index(b"Adobe")
for transform in (0, 1, 2):
    case(f"adobe3_{transform}.jpg", three[: at + 11] + bytes([transform]) + three[at + 12 :])
case("adobe3_none.jpg", three[: at - 4] + three[at + 12 :])
ycc = save(mixed(75, 50), "JPEG", quality=85)
at = ycc.index(b"JFIF")
case("bare.jpg", ycc[: at - 4] + ycc[at + 14 :])
for sub in ("4:2:0", "4:2:2"):  # no Huffman tables, as in Motion JPEG
    f = save(mixed(90, 70), "JPEG", quality=85, subsampling=sub)
    while (at := f.find(b"\xff\xc4")) >= 0:
        f = f[:at] + f[at + 2 + int.from_bytes(f[at + 2 : at + 4], "big") :]
    case(f"notables_{sub.replace(':', '')}.jpg", f)
for i in range(12):  # cut short, with an end put on: libjpeg goes on in grey, and guesses in progressive files
    im = (mixed, smooth, text)[i % 3](rnd.choice([23, 33, 90, 160]), rnd.choice([17, 33, 80, 120]))
    f = save(im, "JPEG", quality=85, progressive=bool(i & 1), subsampling=rnd.choice(["4:4:4", "4:2:2", "4:2:0"]), **({"restart_marker_rows": 1} if i % 4 > 1 else {}))
    for part in (0.35, 0.5, 0.6, 0.75, 0.9):
        cut = f[: int(len(f) * part)]
        case(f"cut{i}_{part}.jpg", cut + b"\xff\xd9")
        case(f"short{i}_{part}.jpg", cut)
for i in range(6):
    im = mixed(rnd.choice([90, 160, 200]), rnd.choice([80, 120, 200]))
    f = save(im, "JPEG", quality=85, progressive=True, subsampling="4:2:0")
    for k in range(12):
        case(f"cutp{i}_{k}.jpg", f[: len(f) * (k + 3) // 16] + b"\xff\xd9")
f = save(mixed(120, 90), "JPEG", quality=80, restart_marker_blocks=3)
marks = [i for i in range(len(f) - 1) if f[i] == 255 and 0xD0 <= f[i + 1] <= 0xD7]
for i in range(24):  # restart markers renumbered, lost or doubled
    g, k = bytearray(f), rnd.choice(marks)
    if i % 3 == 0:
        g[k + 1] = 0xD0 + rnd.randrange(8)
    elif i % 3 == 1:
        del g[k : k + 2 + rnd.randrange(9)]
    else:
        g[k:k] = bytes([255, 0xD0 + rnd.randrange(8)])
    case(f"marks{i}.jpg", bytes(g))
if cjpeg:
    scripts = {
        "each": "0;\n1;\n2;\n", "two": "0;\n1 2;\n", "dc": "0 1 2: 0-0, 0, 0;\n", "dc1": "0 1 2: 0-0, 0, 1;\n", "low": "0 1 2: 0-0, 0, 0;\n0: 1-5, 0, 2;\n1: 1-63, 0, 0;\n",
        "steps": "0: 0-0, 0, 3;\n1 2: 0-0, 0, 1;\n0: 1-63, 0, 4;\n0: 1-63, 4, 3;\n1: 1-20, 0, 1;\n2: 1-63, 0, 0;\n0: 0-0, 3, 2;\n0: 1-63, 3, 2;\n0: 0-0, 2, 1;\n",
        "many": "".join(f"{c}: 0-0, 0, 0;\n" for c in range(3)) + "".join(f"{c}: {k}-{k + 6}, 0, 1;\n" for k in range(1, 64, 7) for c in range(3)) + "".join(f"{c}: {k}-{k + 6}, 1, 0;\n" for k in range(1, 64, 7) for c in range(3)),
    }
    def turbo(name, im, *args, **kw):
        ppm = save(im, "PPM")
        got = subprocess.run([cjpeg, *args], input=ppm, capture_output=True)
        if got.returncode:
            sys.exit(f"cjpeg {args}: {got.stderr.decode()}")
        case(name, got.stdout, **kw)
    for sample in ("1x1,1x1,1x1", "2x1,1x1,1x1", "2x2,1x1,1x1", "1x2,1x1,1x1", "4x1,1x1,1x1", "4x2,1x1,1x1", "2x4,1x1,1x1", "1x4,1x1,1x1", "3x1,1x1,1x1", "2x2,2x1,1x2", "2x2,1x2,2x1", "1x1,2x2,1x1", "4x2,1x2,1x1", "4x4,2x2,1x1", "2x4,1x2,1x1"):
        for w, h in ((1, 1), (4, 3), (5, 9), (16, 16), (17, 33), (90, 70)):
            tag = f"{sample.replace(',', '-')}_{w}x{h}"
            fits = sum(int(c[0]) * int(c[2]) for c in sample.split(",")) <= 10  # blocks in an MCU
            if fits:
                turbo(f"s{tag}.jpg", mixed(w, h), "-quality", "88", "-sample", sample)
            open(f"{out}/scans.txt", "w").write(scripts["each"])
            turbo(f"s{tag}_each.jpg", mixed(w, h), "-quality", "88", "-sample", sample, "-scans", f"{out}/scans.txt", *(["-restart", "3B"] if w & 1 else []))
            if fits:
                turbo(f"s{tag}_p.jpg", mixed(w, h), "-quality", "88", "-sample", sample, "-progressive")
    for n, s in scripts.items():
        open(f"{out}/scans.txt", "w").write(s)
        for i, (w, h) in enumerate(((1, 1), (9, 9), (17, 17), (20, 40), (40, 24), (33, 50), (150, 110))):
            for sample in ("2x2", "1x1", "2x1", "1x2"):
                if n != "many" or i == 6:
                    turbo(f"scans_{n}_{sample}_{w}x{h}.jpg", smooth(w, h) if i & 1 else mixed(w, h), "-quality", rnd.choice(["40", "90"]), "-sample", sample, "-scans", f"{out}/scans.txt")
    open(f"{out}/scans.txt", "w").write(scripts["dc"])
    for sample in ("2x2", "1x1"):
        turbo(f"dc_{sample}.jpg", mixed(90, 150), "-sample", sample, "-scans", f"{out}/scans.txt")
        f = open(f"{out}/dc_{sample}.jpg", "rb").read()
        for part in (0.7, 0.8, 0.9):
            case(f"dc_{sample}_{part}.jpg", f[: int(len(f) * part)] + b"\xff\xd9")
    turbo("coarse.jpg", mixed(90, 70), "-quality", "1", "-optimize")  # 16 bit tables: SOF1
    turbo("arithmetic.jpg", mixed(90, 70), "-arithmetic")
    cases[-1] = "throws arithmetic.jpg"  # the one kind Pillow reads and image.cpp does not
    turbo("fine.jpg", mixed(90, 70), "-quality", "100", "-rgb", "-restart", "1")
    os.remove(f"{out}/scans.txt")

# WebP
for n, f in made.items():
    for w, h in sizes if n in ("mixed", "noise") else some:
        im = f(w, h)
        for lossless in (False, True):
            case(f"{n}_{'l' if lossless else 'y'}_{w}x{h}.webp", save(im, "WEBP", lossless=lossless, quality=rnd.choice([0, 40, 80, 100]), method=rnd.randrange(7)))
        a = im.convert("RGBA")
        a.putalpha(rnd.choice([smooth(w, h).convert("L"), noise(w, h).convert("L"), noise(w, h).convert("1").convert("L"), Image.new("L", (w, h), 254)]))
        case(f"{n}_ya_{w}x{h}.webp", save(a, "WEBP", quality=rnd.choice([10, 80]), alpha_quality=rnd.choice([20, 100])))
        case(f"{n}_la_{w}x{h}.webp", save(a, "WEBP", lossless=True, exact=rnd.random() < 0.5))
for w, h in big:
    for n, f in made.items():
        im = f(w, h)
        for q, m in ((0, 0), (15, 4), (50, 2), (75, 6), (95, 4), (100, 5)):
            case(f"{n}_q{q}m{m}.webp", save(im, "WEBP", quality=q, method=m))
        for q, m in ((0, 0), (50, 3), (75, 4), (100, 6)):
            case(f"{n}_lq{q}m{m}.webp", save(im, "WEBP", quality=q, method=m, lossless=True))
        for colours in (2, 4, 13, 60, 256):
            case(f"{n}_c{colours}.webp", save(im.quantize(colours).convert("RGB").crop((0, 0, 163, 90)), "WEBP", lossless=True))
frames = [text(60, 40), flat(60, 40), noise(60, 40)]
case("moving.webp", save(frames[0], "WEBP", save_all=True, append_images=frames[1:], lossless=True))
case("moving_y.webp", save(frames[0], "WEBP", save_all=True, append_images=frames[1:], quality=70, minimize_size=True))
small = save(noise(20, 12), "WEBP", save_all=True, append_images=[flat(20, 12)], lossless=True)
at = small.index(b"ANMF") + 8
for x, y in ((0, 0), (3, 1), (10, 9)):  # a first frame smaller than the canvas
    f = bytearray(small)
    f[24:30] = (39).to_bytes(3, "little") + (29).to_bytes(3, "little")
    f[at : at + 6] = x.to_bytes(3, "little") + y.to_bytes(3, "little")
    case(f"moving_at{x}.webp", bytes(f))
if magick:
    for i, args in enumerate((["filter-type=0"], ["filter-type=0", "filter-strength=100", "filter-sharpness=7"], ["filter-type=1", "filter-strength=100", "filter-sharpness=3"], ["filter-strength=0"], ["partitions=3", "segment=4", "filter-sharpness=5"],
                              ["partitions=1", "segment=1", "filter-strength=63"], ["low-memory=true", "sns-strength=100", "auto-filter=true"], ["emulate-jpeg-size=true", "image-hint=graph"])):
        for n in ("mixed", "photo") if photos else ("mixed", "text"):
            im = Image.open(photos[0]).convert("RGB").resize((333, 257)) if n == "photo" else made[n](333, 257)
            got = subprocess.run([magick, "png:-", "-quality", rnd.choice(["20", "50", "90"]), *(x for a in args for x in ("-define", "webp:" + a)), "webp:-"], input=save(im, "PNG"), capture_output=True)
            case(f"{n}_im{i}.webp", got.stdout)



# VP8 frames of random bits behind a random header: whatever the bits are, they are a picture. This reaches what libwebp's encoder never writes
def vp8(w, h):
    low, span, bits = 0, 255, 0
    def put(prob, bit):
        nonlocal low, span, bits
        split = 1 + ((span - 1) * prob >> 8)
        low, span = (low + split, span - split) if bit else (low, split)
        while span < 128:
            low, span, bits = low * 2, span * 2, bits + 1
    def number(v, n):
        for i in reversed(range(n)):
            put(128, v >> i & 1)
    def maybe(n, top=None):
        put(128, f := rnd.randrange(2))
        if f:
            number(rnd.randrange(min(1 << n, top or 1 << n)), n)
            put(128, rnd.randrange(2))
    number(0, 2)
    put(128, segments := rnd.randrange(4) > 0)
    if segments:
        put(128, mapped := rnd.randrange(4) > 0)
        put(128, update := rnd.randrange(4) > 0)
        if update:
            number(rnd.randrange(2), 1)
            for _ in range(4):
                maybe(7, 40)
            for _ in range(4):
                maybe(6)
        if mapped:
            for _ in range(3):
                put(128, f := rnd.randrange(2))
                if f:
                    number(rnd.randrange(256), 8)
    number(rnd.randrange(3) == 0, 1)
    number(rnd.randrange(64), 6)
    number(rnd.randrange(8), 3)
    put(128, f := rnd.randrange(4) > 0)
    if f:
        put(128, f := rnd.randrange(4) > 0)
        for _ in range(8 * f):
            maybe(6)
    number(parts := rnd.randrange(4), 2)
    number(rnd.randrange(60), 7)
    for _ in range(5):
        maybe(4)
    number(0, 1)
    source = open_probs()
    for i, p in enumerate(source):  # all probabilities renewed, so that large coefficients are rare: they would overflow
        put(p, 1)
        number({2: 235, 3: 254, 4: 200, 6: 255, 7: 250}.get(i % 11, rnd.randrange(1, 256)), 8)
    put(128, f := rnd.randrange(2))
    if f:
        number(rnd.randrange(256), 8)
    number(0, 32)
    head = (low << (-bits + 8) % 8).to_bytes((bits + 15) // 8, "big")
    mbs = (w + 15) // 16 * ((h + 15) // 16)
    head += rng.integers(0, 256, mbs * 16 + 50, np.uint8).tobytes()
    tokens = [rng.integers(0, 256, mbs * 400 + 50, np.uint8).tobytes() for _ in range(1 << parts)]
    body = (len(head) << 5 | 16 | rnd.randrange(4) << 1).to_bytes(3, "little") + b"\x9d\x01\x2a" + struct.pack("<HH", w, h) + head
    body += b"".join(len(t).to_bytes(3, "little") for t in tokens[:-1]) + b"".join(tokens)
    body += b"\0" * (len(body) & 1)
    return b"RIFF" + struct.pack("<I", 12 + len(body)) + b"WEBPVP8 " + struct.pack("<I", len(body)) + body


def open_probs():
    """the odds of each coefficient probability being renewed, from image.cpp"""
    s = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../src/image.cpp")).read()
    s = s[s.index("coef_update[158] = {") :]
    got = [255] * 1056
    for k, v in re.findall(r"\{(\d+), (\d+)\}", s[: s.index("};")]):
        got[int(k)] = int(v)
    return got


# ALPH chunks by hand: stored or lossless, with each filter; the flag that says there is one, and frames of an animation
def chunks(*parts):
    body = b"".join(t + struct.pack("<I", len(d)) + d + b"\0" * (len(d) & 1) for t, d in parts)
    return b"RIFF" + struct.pack("<I", 4 + len(body)) + b"WEBP" + body


def le24(*v):
    return b"".join(x.to_bytes(3, "little") for x in v)


def alph(w, h, filter, lossless):
    if lossless:
        return bytes([1 | filter << 2 | rnd.randrange(2) << 4]) + vp8l(w, h, bare=True)
    a = rng.integers(0, 256, w * h, np.uint8) if rnd.random() < 0.5 else rng.integers(-2, 3, w * h).astype(np.uint8)
    return bytes([filter << 2]) + a.tobytes()


# VP8L streams of random choices: all transforms, predictors, cache sizes and tile layouts, whichever an encoder would use
def vp8l(w, h, bare=False):
    bits, count = 0, 0
    def put(v, n):
        nonlocal bits, count
        bits, count = bits | v << count, count + n
    def code(n, used):
        """writes a random complete code for these symbols; returns symbol -> (reversed code, length)"""
        used = sorted(set(used))
        depth = [0]
        while len(depth) < len(used):
            d = depth.pop(rnd.choice([i for i, x in enumerate(depth) if x < 14]))
            depth += [d + 1, d + 1]
        rnd.shuffle(depth)
        if depth == [0]:
            depth = [rnd.randrange(1, 9)]
        length = dict(zip(used, depth))
        put(0, 1)
        put(15, 4)
        order = [17, 18, 0, 1, 2, 3, 4, 5, 16, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
        for s in order:
            put(4 if s < 13 else 5, 3)
        put(0, 1)
        meta = canonical({s: 4 if s < 13 else 5 for s in range(19)})
        for s in range(n):
            put(*meta[length.get(s, 0)])
        return canonical(length) if len(used) > 1 else {used[0]: (0, 0)}
    def canonical(length):
        got, c, last = {}, 0, 0
        for l, s in sorted((l, s) for s, l in length.items()):
            c, last = c << l - last, l
            got[s] = int(format(c, f"0{l}b")[::-1], 2), l
            c += 1
        return got
    def prefix(v):  # a length or distance as symbol, extra bits and their number
        if v <= 4:
            return v - 1, 0, 0
        x = (v - 1).bit_length() - 2
        return 2 * (x + 1) + (v - 1 >> x & 1), (v - 1) & (1 << x) - 1, x
    near = near_codes()
    def image(w, h, outer=False, green=256, red=256):
        cache_bits = rnd.choice([0, 0, 1, 4, 11])
        put(cache_bits > 0, 1)
        if cache_bits:
            put(cache_bits, 4)
        tile, which = 0, None
        if outer:
            put(f := rnd.randrange(2), 1)
            if f:
                put(tile := rnd.randrange(3), 3)
                tile += 2
                which = [p >> 8 & 0xFFFF for p in image((w + (1 << tile) - 1) >> tile, (h + (1 << tile) - 1) >> tile, green=7, red=1)]
        groups = []
        for _ in range(max(which) + 1 if which else 1):
            pick = lambda n, k: rnd.sample(range(n), min(n, rnd.randrange(1, k)))
            sets = [pick(green, 40), pick(red, 30), pick(256, 30), pick(256, 5), range(40)]
            groups.append((sets, [code(280 + (1 << cache_bits if cache_bits else 0), [*sets[0], *range(256, 268), *(280 + i for i in range(min(32, 1 << cache_bits if cache_bits else 0)))]), code(256, sets[1]), code(256, sets[2]), code(256, sets[3]), code(40, sets[4])]))
        px, cache = [], [0] * (1 << cache_bits)
        def add(p):
            px.append(p)
            if cache_bits:
                cache[(p * 0x1E35A7BD & 0xFFFFFFFF) >> 32 - cache_bits] = p
        while len(px) < w * h:
            at = len(px)
            sets, codes = groups[which[(at // w >> tile) * ((w + (1 << tile) - 1) >> tile) + (at % w >> tile)] if which else 0]
            kind = rnd.randrange(10)
            if kind < 3 and at:
                n, d = min(w * h - at, rnd.randrange(1, 65)), rnd.randrange(1, 121)
                far = max(1, (near[d - 1] >> 4) * w + 8 - (near[d - 1] & 15))
                if far > at or kind == 0:
                    far = rnd.randrange(1, at + 1)
                    d = far + 120
                s, x, k = prefix(n)
                put(*codes[0][256 + s])
                put(x, k)
                s, x, k = prefix(d)
                put(*codes[4][s])
                put(x, k)
                for _ in range(n):
                    add(px[-far])
            elif kind < 6 and cache_bits:
                i = rnd.randrange(min(32, 1 << cache_bits))
                put(*codes[0][280 + i])
                add(cache[i])
            else:
                g, r, b, a = (rnd.choice(x) for x in sets[:4])
                for s, c in zip((g, r, b, a), codes):
                    put(*c[s])
                add(a << 24 | r << 16 | g << 8 | b)
        return px
    if not bare:
        put(0x2F, 8)
        put(w - 1, 14)
        put(h - 1, 14)
        put(rnd.randrange(2), 1)
        put(0, 3)
    now = w
    for t in rnd.sample(range(4), rnd.randrange(5)):
        put(1, 1)
        put(t, 2)
        if t < 2:
            put(b := rnd.randrange(4), 3)
            image((now + (4 << b) - 1) >> b + 2, (h + (4 << b) - 1) >> b + 2)
        elif t == 3:
            n = rnd.choice([1, 2, 3, 4, 9, 16, 17, 200, 256])
            put(n - 1, 8)
            image(n, 1)
            b = 0 if n > 16 else 1 if n > 4 else 2 if n > 2 else 3
            now = (now + (1 << b) - 1) >> b
    put(0, 1)
    image(now, h, outer=True)
    return bits.to_bytes((count + 7) // 8, "little")


def near_codes():
    s = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../src/image.cpp")).read()
    s = s[s.index("near[120] = {") :]
    return [int(x, 16) for x in s[s.index("{") + 1 : s.index("}")].split(",")]


for i in range(300):
    case(f"random{i}l.webp", chunks((b"VP8L", vp8l(rnd.choice([1, 2, 3, 7, 8, 9, 16, 33, 70]), rnd.choice([1, 2, 5, 16, 33, 60])))))
for i in range(120):
    w, h = rnd.choice([(1, 1), (1, 7), (9, 1), (16, 16), (33, 21)])
    y, l = save(mixed(w, h), "WEBP", quality=50)[20:], vp8l(w, h)
    a = (b"ALPH", alph(w, h, i % 4, i // 4 % 2))
    size, flag = le24(w - 1, h - 1), rnd.choice([0, 16, 16, 16])
    case(f"alph{i}.webp", chunks((b"VP8X", bytes([flag, 0, 0, 0]) + size), a, (b"VP8 ", y)))
    if i % 3 == 0:
        case(f"alph{i}l.webp", chunks((b"VP8X", bytes([flag, 0, 0, 0]) + size), (b"VP8L", l)))
    dx, dy, more = rnd.choice([(0, 0, 0), (0, 0, 0), (0, 0, 1), (2, 0, 0), (0, 4, 2), (4, 2, 1)])  # a first frame that may leave some of the canvas uncovered
    canvas = le24(w - 1 + dx + more, h - 1 + dy + more)
    inside = rnd.choice([[a, (b"VP8 ", y)], [(b"VP8 ", y)], [(b"VP8L", l)]])
    frame = le24(dx // 2, dy // 2, w - 1, h - 1, 100) + bytes([rnd.randrange(4)]) + chunks(*inside)[12:]
    case(f"alph{i}m.webp", chunks((b"VP8X", bytes([flag | 2, 0, 0, 0]) + canvas), (b"ANIM", bytes(6)), (b"ANMF", frame)))
for i in range(150):
    case(f"random{i}.webp", vp8(*rnd.choice([(1, 1), (16, 16), (17, 15), (40, 33), (64, 64), (75, 100)])))

# GIF
for n, f in made.items():
    for w, h in sizes if n == "mixed" else some + big:
        im = f(w, h)
        for lace in (0, 1):
            case(f"{n}_{w}x{h}i{lace}.gif", save(im.quantize(rnd.choice([2, 5, 64, 256])), "GIF", interlace=lace))
        case(f"{n}_{w}x{h}g.gif", save(im.convert("L"), "GIF"))
        case(f"{n}_{w}x{h}b.gif", save(im.convert("1"), "GIF"))
p = mixed(50, 40).quantize(100)
case("moving.gif", save(p, "GIF", save_all=True, append_images=[noise(50, 40).quantize(30), flat(50, 40).quantize(2)]))
for lace in (0, 1):
    for transparency in (None, 0, 7):
        for w, h, x, y in ((60, 45, 3, 2), (10, 10, 0, 0), (50, 40, 5, 9)):  # the screen larger or smaller than the frame
            f = bytearray(save(p, "GIF", interlace=lace, **({} if transparency is None else {"transparency": transparency})))
            struct.pack_into("<HH", f, 6, w, h)
            at = 13 + (3 << (f[10] & 7) + 1)
            while f[at] == 0x21:
                at += 2
                while f[at]:
                    at += f[at] + 1
                at += 1
            struct.pack_into("<HH", f, at + 1, x, y)
            case(f"part_{lace}{transparency}_{w}.gif", bytes(f))
            colours = f[13 : 13 + (3 << (f[10] & 7) + 1)]  # the same palette as a local one
            g = f[:10] + bytes([f[10] & 0x70]) + f[11:13] + f[13 + len(colours) : at + 9] + bytes([f[at + 9] | 0x80 | f[10] & 7]) + colours[::-1] + f[at + 10 :]
            case(f"local_{lace}{transparency}_{w}.gif", bytes(g))
            case(f"none_{lace}{transparency}_{w}.gif", bytes(f[:10] + bytes([f[10] & 0x70]) + f[11:13] + f[13 + len(colours) :]))


# BMP, by hand
def bmp(w, h, bits, down=False, head=40, masks=None, kind=0, body=None, colours=0, grey=False):
    stride = (w * bits + 31) // 32 * 4
    n = colours or 1 << bits
    pal = b""
    if bits <= 8:
        pal = b"".join(bytes([i * 255 // max(1, n - 1)] * 3) if grey else bytes(rnd.randrange(256) for _ in range(3)) for i in range(n))
        if head != 12:
            pal = b"".join(pal[i : i + 3] + b"\0" for i in range(0, len(pal), 3))
    if body is None:
        body = rng.integers(0, 256 if bits > 8 or not colours else colours, stride * h, np.uint8).tobytes()
    if head == 12:
        info = struct.pack("<IHHHH", 12, w, h, 1, bits)
    else:
        info = struct.pack("<IiiHHIIiiII", head, w, -h if down else h, 1, bits, kind, len(body), 2835, 2835, colours, 0)
        rest = b"" if not masks else b"".join(struct.pack("<I", m) for m in masks)
        info += rest[: 12 if head == 40 else 16].ljust(head - 40, b"\0")
    return b"BM" + struct.pack("<IHHI", 14 + len(info) + len(pal) + len(body), 0, 0, 14 + len(info) + len(pal)) + info + pal + body


for w, h in sizes:
    for bits in (1, 4, 8, 16, 24, 32):
        case(f"b{bits}_{w}x{h}.bmp", bmp(w, h, bits))
        case(f"b{bits}d_{w}x{h}.bmp", bmp(w, h, bits, down=True, head=rnd.choice([52, 56, 64, 108, 124]) if bits > 8 else 40))
        if bits in (1, 4, 8, 24):
            case(f"b{bits}o_{w}x{h}.bmp", bmp(w, h, bits, head=12))
    case(f"565_{w}x{h}.bmp", bmp(w, h, 16, kind=3, masks=(0xF800, 0x7E0, 0x1F)))
    case(f"555_{w}x{h}.bmp", bmp(w, h, 16, kind=3, masks=(0x7C00, 0x3E0, 0x1F), head=56))
    for i, m in enumerate(((0xFF0000, 0xFF00, 0xFF, 0), (0xFF000000, 0xFF0000, 0xFF00, 0xFF), (0xFF, 0xFF00, 0xFF0000, 0xFF000000), (0xFF000000, 0xFF00, 0xFF, 0), (0, 0, 0, 0))):
        case(f"m{i}_{w}x{h}.bmp", bmp(w, h, 32, kind=3, masks=m, head=124))
case("grey1.bmp", bmp(33, 20, 1, grey=True))
case("grey8.bmp", bmp(33, 20, 8, grey=True))
case("few8.bmp", bmp(33, 20, 8, colours=20))
for w, h in ((1, 1), (7, 5), (30, 21), (300, 40)):
    for four in (0, 1):
        for i in range(4):
            top, body, x, y = 16 if four else 256, bytearray(), 0, 0
            while y < h:
                kind = rnd.randrange(12)
                left = w - x
                if left <= 0 or kind == 0 and x:  # Pillow skips an empty line
                    body += b"\0\0"
                    x, y = 0, y + 1
                elif kind == 1 and left > 1 and y + 1 < h:
                    dx, dy = rnd.randrange(min(left, 200)), rnd.randrange(min(2, h - y - 1) + 1)
                    body += bytes([0, 2, dx, dy])
                    x, y = x + dx, y + dy
                elif kind < 6 and left > 3:
                    n = rnd.randrange(3, min(left, 255) + 1)
                    lit = bytes(rnd.randrange(256) for _ in range((n + 1) // 2 if four else n))
                    body += bytes([0, n]) + lit + b"\0" * (len(lit) & 1)
                    x += n
                else:
                    n = rnd.randrange(1, min(left, 255) + 1)
                    body += bytes([n, rnd.randrange(256)])
                    x += n
            case(f"rle{4 if four else 8}_{w}x{h}_{i}.bmp", bmp(w, h, 4 if four else 8, kind=2 if four else 1, body=bytes(body) + b"\0\1", down=i == 3))
for mode in ("1", "L", "P", "RGB", "RGBA"):
    case(f"pil_{mode}.bmp", save(mixed(97, 61).convert(mode), "BMP"))

# sizes for the resize: up, down, both, long and thin
shapes = [(1, 1), (1, 7), (2, 3), (5, 1), (10, 10), (50, 3), (3, 50), (64, 64), (200, 113), (113, 200), (1000, 7), (7, 1000), (700, 300), (301, 701), (1, 1500), (1500, 1)]
goals = [(1, 1), (2, 2), (3, 7), (64, 64), (100, 50), (50, 100), (224, 224), (333, 111), (448, 448), (9, 500), (500, 9)]
for w, h in shapes:
    case(f"r{w}x{h}.png", save(mixed(w, h) if w * h > 30 else noise(w, h), "PNG"), goals + [(w, h), (w * 2, h * 2), (w, h + 5), (w + 5, h)] + [(rnd.randrange(1, 600), rnd.randrange(1, 600)) for _ in range(6)])
    case(f"n{w}x{h}.png", save(noise(w, h), "PNG"), [(rnd.randrange(1, 400), rnd.randrange(1, 400)) for _ in range(4)])

full = mixed(1920, 1080)
if photos:
    full = Image.open(photos[0]).convert("RGB").resize((1920, 1080))
case("hd.png", save(full, "PNG"), [(1024, 1024), (768, 768), (2048, 1000)])
case("hd_text.png", save(text(1920, 1080), "PNG"))
full.putalpha(smooth(1920, 1080).convert("L"))
case("hd_a.png", save(full, "PNG"))
case("hd_a.webp", save(full, "WEBP", quality=85))
full = full.convert("RGB")
case("hd.jpg", save(full, "JPEG", quality=90), [(1024, 1024)])
case("hd_p.jpg", save(full, "JPEG", quality=90, progressive=True, subsampling="4:4:4"))
case("hd.webp", save(full, "WEBP", quality=85))
case("hd_l.webp", save(full, "WEBP", lossless=True, method=1))
for i, f in enumerate(photos):
    data = open(f, "rb").read()
    case(f"photo{i}{os.path.splitext(f)[1]}", data, [(1024, 1024), (448, 448), (300, 77)])
    im = Image.open(f).convert("RGB")
    im.thumbnail((700, 700))
    case(f"photo{i}.webp", save(im, "WEBP", quality=60))
    case(f"photo{i}_l.webp", save(im, "WEBP", lossless=True))
    case(f"photo{i}_p.jpg", save(im, "JPEG", quality=75, progressive=True))
    case(f"photo{i}.gif", save(im.quantize(256), "GIF"))
case("text.txt", b"not a picture at all, only words")
case("empty.png", b"")

open(f"{out}/cases.txt", "w").write("\n".join(cases) + "\n")
print(len(cases), "cases,", sum(c.startswith("throws") for c in cases), "of them refused by Pillow;", sum(seen.values()) >> 20, "MB of pixels")
