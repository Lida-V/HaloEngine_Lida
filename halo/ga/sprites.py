"""Pack ordered transparent Halo render frames into a pixel-art sprite sheet."""
import argparse
from pathlib import Path
from PIL import Image


def pack(paths, size=32, columns=8, colors=24):
    if not paths or not 1 <= columns <= 256 or not 1 <= size <= 1024 or not 2 <= colors <= 255:
        raise ValueError("invalid sprite sheet parameters")
    columns = min(len(paths), columns)
    w,h = columns*size, ((len(paths)+columns-1)//columns)*size
    if w*h > 33554432:
        raise ValueError("sheet exceeds 32 megapixels")
    sheet = Image.new("RGBA",(w,h))
    original = None
    for i,path in enumerate(paths):
        with Image.open(path) as frame:
            if original and frame.size != original:
                raise ValueError("all frames must have the same canvas")
            original = frame.size
            scale = size / max(original)
            dims = tuple(max(1,round(k*scale)) for k in original)
            small = frame.convert("RGBA").resize(dims,Image.Resampling.BOX)
            # Keep the same centre and scale even when a silhouette changes.
            sheet.paste(small, ((i%columns)*size+(size-dims[0])//2,
                                (i//columns)*size+(size-dims[1])//2))
    alpha = sheet.getchannel("A").point(lambda x: 255 if x>=128 else 0)
    result = sheet.convert("RGB").quantize(colors, dither=Image.Dither.NONE).convert("RGBA")
    result.putalpha(alpha)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("frames", nargs="+", type=Path)
    p.add_argument("--size", type=int, default=32)
    p.add_argument("--columns", type=int, default=8)
    p.add_argument("--colors", type=int, default=24)
    a = p.parse_args()
    sheet = pack(a.frames,a.size,a.columns,a.colors)
    with a.output.open("xb") as f:
        sheet.save(f,"PNG")
