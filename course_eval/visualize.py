"""Visualize verified test images at the corruption insertion point."""

from PIL import Image, ImageDraw, ImageFont

from .common import REPO, read_json, sample_manifest, sha256, write_json
from .corruptions import SEVERITIES
from .preprocessing import CourseTransform


def grids(output, data_root):
    rows = []
    labels = {"gaussian_noise": "Gaussian Noise", "gaussian_blur": "Gaussian Blur",
              "gamma_darkening": "Gamma Darkening", "jpeg_compression": "JPEG Compression"}
    for dataset in ("dtd", "oxford_flowers"):
        _, samples = sample_manifest(dataset, 1, "base")
        # Two different classes from the fixed test manifest.
        first = samples[0]
        second = next(row for row in samples if row["label"] != first["label"])
        for number, row in enumerate((first, second), 1):
            path = data_root / row["image_id"]
            expected = read_json(REPO / "records" / "data_manifest.json")["datasets"][dataset]["images"][row["image_id"]]
            if sha256(path) != expected["sha256"]:
                raise ValueError("Grid source image differs from the archived image")
            with Image.open(path) as image:
                image = image.convert("RGB")
                grid = Image.new("RGB", (4 * 224, 4 * 256 + 38), "white")
                draw = ImageDraw.Draw(grid)
                font = ImageFont.load_default(size=17)
                draw.text((8, 10), f"{dataset} / {row['classname']} / {path.name}", fill="black", font=font)
                for index, corruption in enumerate(SEVERITIES):
                    y = 38 + index * 256
                    clean = CourseTransform(dataset).rgb(image, row["image_id"])
                    grid.paste(Image.fromarray(clean), (0, y + 32))
                    draw.text((7, y + 7), "Clean", fill="black", font=font)
                    for level in (1, 2, 3):
                        rgb = CourseTransform(dataset, corruption, level).rgb(image, row["image_id"])
                        grid.paste(Image.fromarray(rgb), (level * 224, y + 32))
                        strength = SEVERITIES[corruption][level - 1]
                        draw.text((level * 224 + 5, y + 7), f"{labels[corruption]} L{level} ({strength})",
                                  fill="black", font=font)
                destination = output / f"{dataset}_sample{number}.png"
                with destination.open("xb") as stream:
                    grid.save(stream, format="PNG")
            rows.append(dict(dataset=dataset, image_id=row["image_id"], source_sha256=expected["sha256"],
                             grid=destination.name, grid_sha256=sha256(destination)))
    write_json(output / "grids.json", dict(source="Archived seed1 Base test images", images=rows))
