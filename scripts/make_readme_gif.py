"""Build the README animation: ground truth vs SG-I2V, full frame + zoom on the two vessels.

Usage:
    python scripts/make_readme_gif.py --gt data/frames --gen outputs/generated/frames --out assets/results.gif
"""
import argparse
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

N_FRAMES = 14
PANEL_W, PANEL_H = 480, 270               # each of the 4 panels (16:9)
ZOOM_CENTRE, ZOOM_W = (400, 365), 224     # zoom window on the vessels, in 1024x576 pixel coordinates
HEADER = 30


def load_font(size):
    for name in ('DejaVuSans-Bold.ttf', 'Arial Bold.ttf', 'arialbd.ttf'):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def zoom_box(img_w, img_h):
    zw, zh = ZOOM_W, ZOOM_W * 9 // 16
    x0 = int(np.clip(ZOOM_CENTRE[0] - zw // 2, 0, img_w - zw))
    y0 = int(np.clip(ZOOM_CENTRE[1] - zh // 2, 0, img_h - zh))
    return x0, y0, x0 + zw, y0 + zh


def compose(gt, gen, idx, font, small):
    sx = PANEL_W / gt.width
    box = zoom_box(gt.width, gt.height)
    canvas = Image.new('RGB', (2 * PANEL_W + 6, 2 * PANEL_H + HEADER + 6 + 24), (18, 18, 18))
    d = ImageDraw.Draw(canvas)
    for col, (img, title, colour) in enumerate([(gt, 'Ground truth', (230, 230, 230)),
                                                (gen, 'SG-I2V (generated)', (120, 190, 255))]):
        x = col * (PANEL_W + 6)
        d.text((x + PANEL_W // 2, HEADER // 2), title, fill=colour, font=font, anchor='mm')
        full = img.resize((PANEL_W, PANEL_H), Image.LANCZOS)
        fd = ImageDraw.Draw(full)
        fd.rectangle([box[0] * sx, box[1] * sx, box[2] * sx, box[3] * sx], outline=(255, 210, 60), width=2)
        canvas.paste(full, (x, HEADER))
        canvas.paste(img.crop(box).resize((PANEL_W, PANEL_H), Image.LANCZOS), (x, HEADER + PANEL_H + 6))
    d.text((canvas.width // 2, canvas.height - 12),
           f'frame {idx + 2}/15  ·  7 fps  ·  generated from frame 1 + GPS trajectories (bottom: zoom on the two vessels)',
           fill=(170, 170, 170), font=small, anchor='mm')
    return canvas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gt', type=Path, required=True, help='ground-truth frames dir (frame_0002..frame_0015 used)')
    ap.add_argument('--gen', type=Path, required=True, help='SG-I2V frames dir (frame_0001..frame_0014 used)')
    ap.add_argument('--out', type=Path, default=Path('assets/results.gif'))
    args = ap.parse_args()

    font, small = load_font(17), load_font(12)
    with tempfile.TemporaryDirectory() as tmp:
        for i in range(N_FRAMES):
            gt = Image.open(args.gt / f'frame_{i + 2:04d}.png').convert('RGB')
            gen = Image.open(args.gen / f'frame_{i + 1:04d}.png').convert('RGB').resize(gt.size)
            compose(gt, gen, i, font, small).save(Path(tmp) / f'c_{i:04d}.png')
        args.out.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', '7', '-i', str(Path(tmp) / 'c_%04d.png'),
                        '-vf', 'split[a][b];[a]palettegen=stats_mode=diff[p];[b][p]paletteuse=dither=sierra2_4a',
                        '-loop', '0', str(args.out)], check=True)
    print(f'Saved {args.out} ({args.out.stat().st_size / 1e6:.1f} MB)')


if __name__ == '__main__':
    main()
