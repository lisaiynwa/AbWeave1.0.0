#!/usr/bin/env python3
from pathlib import Path
import argparse, json
from PIL import Image, ImageChops, ImageFont, ImageDraw

MODELS = ["AbWeave", "DiffAb", "dyMEAN"]
CASES = [
    ("A_typical", "A  8VRA"),
    ("B_challenging", "B  5V6L"),
]

# exact values copied from the audited figure-values output
METRICS = {
    "A_typical": {
        "AbWeave": {"Fnat": 0.8387, "F1": 0.7066, "iRMSD": 1.1884, "Clashes": 0.0},
        "DiffAb":  {"Fnat": 0.6742, "F1": 0.6667, "iRMSD": 1.4622, "Clashes": 0.0},
        "dyMEAN":  {"Fnat": 0.1226, "F1": 0.1868, "iRMSD": 15.3564, "Clashes": 0.0},
    },
    "B_challenging": {
        "AbWeave": {"Fnat": 0.4936, "F1": 0.5179, "iRMSD": 2.2062, "Clashes": 0.0},
        "DiffAb":  {"Fnat": 0.5532, "F1": 0.5634, "iRMSD": 2.3781, "Clashes": 3.8},
        "dyMEAN":  {"Fnat": 0.1468, "F1": 0.1059, "iRMSD": 4.5858, "Clashes": 3.0},
    },
}

def mm_to_px(mm, dpi):
    return int(round(mm / 25.4 * dpi))

def pt_to_px(pt, dpi):
    return int(round(pt * dpi / 72.0))

FONT_FILES = None
FONT_FAMILY = None

def load_font(size_px, bold=False):
    global FONT_FILES, FONT_FAMILY

    if FONT_FILES is None:
        from matplotlib import font_manager as fm

        installed = {f.name for f in fm.fontManager.ttflist}

        for family in ("Arial", "DejaVu Sans", "Liberation Sans"):
            if family not in installed:
                continue

            try:
                regular = fm.findfont(
                    fm.FontProperties(
                        family=family, weight="normal"
                    ),
                    fallback_to_default=False
                )

                bold_file = fm.findfont(
                    fm.FontProperties(
                        family=family, weight="bold"
                    ),
                    fallback_to_default=False
                )

                FONT_FILES = {
                    False: regular,
                    True: bold_file
                }

                FONT_FAMILY = family
                print("[FONT] Selected:", family)
                print("[FONT] Regular:", regular)
                print("[FONT] Bold:", bold_file)
                break

            except ValueError:
                continue

        if FONT_FILES is None:
            raise RuntimeError("No compatible sans-serif font found")

    return ImageFont.truetype(
        FONT_FILES[bool(bold)], size_px
    )

def load_on_white(path):
    with Image.open(path) as im:
        rgba = im.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, "white")
        return Image.alpha_composite(bg, rgba).convert("RGB")

def foreground_bbox(im, threshold=3):
    diff = ImageChops.difference(im, Image.new("RGB", im.size, "white"))
    r, g, b = diff.split()
    mask = ImageChops.lighter(ImageChops.lighter(r, g), b)
    return mask.point(lambda x: 255 if x > threshold else 0).getbbox()

def crop_row(images, pad=8):
    sizes = {im.size for im in images.values()}
    if len(sizes) != 1:
        raise ValueError("Panels in the same row have different dimensions")
    boxes = [foreground_bbox(im) for im in images.values()]
    if any(b is None for b in boxes):
        raise ValueError("Empty panel detected")
    w, h = next(iter(sizes))
    bbox = (
        max(0, min(b[0] for b in boxes)-pad),
        max(0, min(b[1] for b in boxes)-pad),
        min(w, max(b[2] for b in boxes)+pad),
        min(h, max(b[3] for b in boxes)+pad),
    )
    return {m: im.crop(bbox) for m, im in images.items()}, bbox

def fit_to_width(im, width_px):
    w, h = im.size
    scale = width_px / float(w)
    return im.resize((int(round(w*scale)), int(round(h*scale))), Image.LANCZOS)

def text_size(draw, text, font):
    box = draw.textbbox((0, 0), text, font=font)
    return box[2]-box[0], box[3]-box[1]

def find_panel(input_dir: Path, case: str, model: str):
    hits = []
    for p in input_dir.rglob("*.png"):
        s = str(p).lower()
        name = p.name.lower()
        if "combined" in name:
            continue
        if case.lower() in s and model.lower() in s:
            hits.append(p)
    if not hits:
        raise FileNotFoundError(f"Cannot find panel for {case} / {model} under {input_dir}")
    hits = sorted(hits, key=lambda x: (len(str(x)), str(x)))
    return hits[0]

def panel_metric_lines(case, model):
    m = METRICS[case][model]

    return [
        (
            ("Fnat", f"{m['Fnat']:.3f}"),
            ("F1", f"{m['F1']:.3f}")
        ),
        (
            ("iRMSD (Å)", f"{m['iRMSD']:.3f}"),
            ("Clashes", f"{m['Clashes']:.1f}")
        )
    ]

def metric_block_height(font):
    ascent, descent = font.getmetrics()
    line_h = ascent + descent
    gap = max(2, round(font.size * 0.18))
    return 2 * line_h + gap


def draw_centered_lines(
    draw, x_center, y_top, lines, font, fill,
    cell_width=None
):
    # Calculate common column widths across all six panels.
    all_lines = [
        row
        for case, _ in CASES
        for model in MODELS
        for row in panel_metric_lines(case, model)
    ]

    widths = []

    for j in range(2):
        label_w = max(
            draw.textlength(row[j][0], font=font)
            for row in all_lines
        )

        value_w = max(
            draw.textlength(row[j][1], font=font)
            for row in all_lines
        )

        widths.append((
            int(round(label_w)) + 2,
            int(round(value_w)) + 2
        ))

    inner_gap = max(3, round(font.size * 0.40))
    column_gap = max(6, round(font.size * 0.85))

    group_widths = [
        label_w + inner_gap + value_w
        for label_w, value_w in widths
    ]

    total_width = sum(group_widths) + column_gap

    if cell_width is not None and total_width > cell_width:
        raise RuntimeError(
            f"Metric block too wide: "
            f"{total_width} > {cell_width}"
        )

    left = round(x_center - total_width / 2)

    x_label = [
        left,
        left + group_widths[0] + column_gap
    ]

    x_value = [
        x_label[0] + group_widths[0],
        x_label[1] + group_widths[1]
    ]

    ascent, descent = font.getmetrics()
    line_h = ascent + descent
    line_gap = max(2, round(font.size * 0.18))

    for i, row in enumerate(lines):
        y = y_top + i * (line_h + line_gap)

        for j, (label, value) in enumerate(row):

            # All metric names: left aligned
            draw.text(
                (x_label[j], y),
                label,
                font=font,
                fill=fill,
                anchor="lt"
            )

            # All numeric values: right aligned
            draw.text(
                (x_value[j], y),
                value,
                font=font,
                fill=fill,
                anchor="rt"
            )

    return metric_block_height(font)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--dpi", type=int, default=350)
    ap.add_argument("--width-mm", type=float, default=178.0)
    ap.add_argument("--crop-pad", type=int, default=8)
    args = ap.parse_args()

    input_dir = Path(args.input_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    canvas_w = mm_to_px(args.width_mm, args.dpi)

    outer_l = mm_to_px(2.0, args.dpi)
    outer_r = mm_to_px(2.0, args.dpi)
    top_m = mm_to_px(2.0, args.dpi)
    bottom_m = mm_to_px(2.0, args.dpi)
    col_gap = mm_to_px(1.5, args.dpi)
    row_gap = mm_to_px(2.5, args.dpi)

    font_col = load_font(pt_to_px(10, args.dpi), bold=True)
    font_row = load_font(pt_to_px(10, args.dpi), bold=True)
    font_metric = load_font(pt_to_px(8.5, args.dpi), bold=False)

    found = {}
    cropped = {}
    crop_boxes = {}
    for case, _ in CASES:
        found[case] = {}
        imgs = {}
        for model in MODELS:
            p = find_panel(input_dir, case, model)
            found[case][model] = p
            imgs[model] = load_on_white(p)
        cropped[case], crop_boxes[case] = crop_row(imgs, pad=args.crop_pad)

    avail_w = canvas_w - outer_l - outer_r - 2*col_gap
    cell_w = avail_w // 3

    row_rendered = {}
    row_heights = []
    for case, _ in CASES:
        row_rendered[case] = []
        hs = []
        for model in MODELS:
            x = fit_to_width(cropped[case][model], cell_w)
            row_rendered[case].append(x)
            hs.append(x.size[1])
        row_heights.append(max(hs))

    dummy = Image.new("RGB", (10, 10), "white")
    d0 = ImageDraw.Draw(dummy)

    col_h = max(text_size(d0, m, font_col)[1] for m in MODELS)
    row_h = max(text_size(d0, t, font_row)[1] for _, t in CASES)
    metric_block_h = metric_block_height(font_metric)

    canvas_h = (
        top_m +
        col_h +
        mm_to_px(1.6, args.dpi) +
        row_h +
        mm_to_px(1.4, args.dpi) +
        row_heights[0] +
        mm_to_px(1.2, args.dpi) +
        metric_block_h +
        row_gap +
        row_h +
        mm_to_px(1.4, args.dpi) +
        row_heights[1] +
        mm_to_px(1.2, args.dpi) +
        metric_block_h +
        bottom_m
    )

    canvas = Image.new("RGB", (canvas_w, canvas_h), "white")
    draw = ImageDraw.Draw(canvas)

    # column titles
    y = top_m
    for i, model in enumerate(MODELS):
        x0 = outer_l + i*(cell_w + col_gap)
        tw, th = text_size(draw, model, font_col)
        draw.text(
            (
                x0 + cell_w//2,
                y + mm_to_px(1.2, args.dpi)
            ),
            model,
            fill=(0,0,0),
            font=font_col,
            anchor="mt"
        )
    y += col_h + mm_to_px(1.6, args.dpi)

    manifest = {
        "dpi": args.dpi,
        "width_mm": args.width_mm,
        "font_family": FONT_FAMILY,
        "font_sizes_pt": {
            "model": 10,
            "case": 10,
            "metrics": 8.5
        },
        "model_title_offset_mm": 1.2,
        "crop_boxes": {k: list(v) for k, v in crop_boxes.items()},
        "panels": []
    }

    for ridx, (case, row_title) in enumerate(CASES):
        draw.text(
            (outer_l, y),
            row_title,
            fill=(0,0,0),
            font=font_row,
            anchor="lt"
        )
        y += row_h + mm_to_px(1.4, args.dpi)

        rheight = row_heights[ridx]
        for i, model in enumerate(MODELS):
            panel = row_rendered[case][i]
            x0 = outer_l + i*(cell_w + col_gap)
            pw, ph = panel.size
            py = y + (rheight - ph)//2
            canvas.paste(panel, (x0, py))

            lines = panel_metric_lines(case, model)
            metric_y = y + rheight + mm_to_px(1.2, args.dpi)
            draw_centered_lines(
                draw, x0 + cell_w//2, metric_y,
                lines, font_metric, (0,0,0),
                cell_width=cell_w
            )

            manifest["panels"].append({
                "case": case,
                "model": model,
                "source": str(found[case][model]),
                "metric_values": METRICS[case][model],
                "panel_xy": [x0, py],
                "panel_size_px": [pw, ph],
            })

        y += rheight + mm_to_px(1.2, args.dpi) + metric_block_h
        if ridx == 0:
            y += row_gap

    png_path = out_dir / "Fig3_combined_preview.png"
    tif_path = out_dir / "Fig3_combined.tif"
    pdf_path = out_dir / "Fig3_combined.pdf"
    json_path = out_dir / "Fig3_combined_manifest.json"

    canvas.save(png_path, dpi=(args.dpi, args.dpi))
    canvas.save(tif_path, dpi=(args.dpi, args.dpi), compression="tiff_lzw")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(canvas_w / args.dpi, canvas_h / args.dpi), dpi=args.dpi, facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(canvas, interpolation="none", aspect="equal")
    ax.set_axis_off()
    fig.savefig(pdf_path, format="pdf", dpi=args.dpi, facecolor="white", bbox_inches=None, pad_inches=0)
    plt.close(fig)

    json_path.write_text(json.dumps(manifest, indent=2))

    print("[PASS] Combined figure written:")
    print(" PNG :", png_path)
    print(" TIFF:", tif_path)
    print(" PDF :", pdf_path)
    print(" JSON:", json_path)
    print(f"[INFO] Canvas size: {canvas_w} x {canvas_h} px")
    print(f"[INFO] Physical size: {canvas_w/args.dpi*25.4:.2f} mm x {canvas_h/args.dpi*25.4:.2f} mm")

if __name__ == "__main__":
    main()
