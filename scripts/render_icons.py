#!/usr/bin/env python3
"""
Render SVG icons to multi-DPI PNG files for tkinter consumption.

This build-time script converts SVG icons from assets/icons/ to PNG files
at multiple scales (1x, 1.25x, 1.5x, 2x, 3x) in hebrewscribe/ui/icons/.

An icon is rendered at its own base size, scaled: a toolbar icon is a 24 px
square, the queue's file-type marks are 15 px, and the drag grip is taller
than it is wide. BASE_SIZES holds every icon that is not a toolbar square.
"""

import sys
from pathlib import Path

try:
    import cairosvg
except ImportError:
    print(
        "Error: cairosvg is not installed.\n"
        "Install it with: pip install cairosvg\n"
        "On macOS, you may need to install cairo first: brew install cairo"
    )
    sys.exit(1)


# Base width and height in pixels at 100% DPI. A toolbar icon is a 24 px
# square and needs no entry here; the queue's row images are cut to the
# widths the File column is laid out from, so they do.
TOOLBAR_SIZE = (24, 24)
BASE_SIZES = {
    "audio": (15, 15),
    "video": (15, 15),
    "grip": (10, 14),
}

# The scales the icon loader looks for, and the suffix each is filed under.
SCALES = [
    ("_1x", 1.0),
    ("_1_25x", 1.25),
    ("_1_5x", 1.5),
    ("_2x", 2.0),
    ("_3x", 3.0),
]


def main():
    # Define paths
    project_root = Path(__file__).parent.parent
    svg_dir = project_root / "assets" / "icons"
    output_dir = project_root / "hebrewscribe" / "ui" / "icons"

    # Ensure output directory exists
    output_dir.mkdir(parents=True, exist_ok=True)

    # Collect results for summary
    rendered_icons = []

    # Render all SVG files
    svg_files = sorted(svg_dir.glob("*.svg"))

    if not svg_files:
        print(f"Warning: No SVG files found in {svg_dir}")
        return

    for svg_file in svg_files:
        icon_name = svg_file.stem
        base_w, base_h = BASE_SIZES.get(icon_name, TOOLBAR_SIZE)

        for suffix, scale in SCALES:
            output_file = output_dir / f"{icon_name}{suffix}.png"
            width, height = round(base_w * scale), round(base_h * scale)

            try:
                cairosvg.svg2png(
                    url=str(svg_file),
                    write_to=str(output_file),
                    output_width=width,
                    output_height=height,
                )
            except Exception as e:
                print(f"Error rendering {svg_file.name} at "
                      f"{width}x{height}px: {e}")
                sys.exit(1)

        rendered_icons.append((icon_name, base_w, base_h))

    # Print summary
    print(f"Successfully rendered {len(rendered_icons)} icons at "
          f"{len(SCALES)} scales:")
    for icon_name, base_w, base_h in rendered_icons:
        print(f"  - {icon_name} ({base_w}x{base_h} at 100% DPI)")
    print(f"\nOutput directory: {output_dir}")
    print("Scale files: " + ", ".join(suffix for suffix, _ in SCALES))


if __name__ == "__main__":
    main()
