import argparse
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image


WHITE = 242


def slugify(text: str) -> str:
	text = text.strip().lower()
	text = re.sub(r'[^a-z0-9]+', '_', text)
	return text.strip('_') or 'unknown'


def content_bbox(rgb: np.ndarray, margin: int = 8) -> tuple[int, int, int, int]:
	mask = np.any(rgb < WHITE, axis=2)
	rows = np.any(mask, axis=1)
	cols = np.any(mask, axis=0)
	if not rows.any():
		raise ValueError('empty image')

	top, bottom = np.where(rows)[0][[0, -1]]
	left, right = np.where(cols)[0][[0, -1]]
	return (
		max(0, left - margin),
		max(0, top - margin),
		min(rgb.shape[1], right + margin + 1),
		min(rgb.shape[0], bottom + margin + 1),
	)


def grid_cells(
	rgb: np.ndarray,
	rows: int,
	cols: int,
) -> list[tuple[int, int, int, int]]:
	left, top, right, bottom = content_bbox(rgb)
	cell_w = (right - left) / cols
	cell_h = (bottom - top) / rows
	boxes: list[tuple[int, int, int, int]] = []
	for row in range(rows):
		for col in range(cols):
			x0 = int(left + col * cell_w)
			y0 = int(top + row * cell_h)
			x1 = int(left + (col + 1) * cell_w)
			y1 = int(top + (row + 1) * cell_h)
			boxes.append((x0, y0, x1, y1))
	return boxes


def row_white_fraction(row: np.ndarray) -> float:
	return float(np.mean(np.min(row, axis=1) >= WHITE))


def row_is_full_white(row: np.ndarray) -> bool:
	return row_white_fraction(row) >= 0.999


def row_is_text(cell: np.ndarray, y: int) -> bool:
	row = cell[y]
	white = np.min(row, axis=1) >= WHITE
	white_frac = float(white.mean())
	if white_frac < 0.38:
		return False

	r = row[:, 0].astype(np.int16)
	g = row[:, 1].astype(np.int16)
	b = row[:, 2].astype(np.int16)
	bright = np.maximum.reduce([r, g, b])
	chroma = bright - np.minimum.reduce([r, g, b])
	dark = (~white) & (bright <= 130) & (chroma <= 50)
	dark_frac = float(dark.mean())
	if dark_frac < 0.025 or dark_frac > 0.48:
		return False

	w = row.shape[0]
	if float(dark[w // 5:4 * w // 5].mean()) < 0.02:
		return False

	runs = 0
	width = 0
	for value in dark:
		if value:
			width += 1
		elif width >= 2:
			runs += 1
			width = 0
		else:
			width = 0
	if width >= 2:
		runs += 1
	return runs >= 1


def cluster_lines(lines: list[int], gap: int = 12) -> list[list[int]]:
	if not lines:
		return []
	clusters: list[list[int]] = [[lines[0]]]
	for y in lines[1:]:
		if y - clusters[-1][-1] <= gap:
			clusters[-1].append(y)
		else:
			clusters.append([y])
	return clusters


def find_row_text_span(
	rgb: np.ndarray,
	row_boxes: list[tuple[int, int, int, int]],
	min_hits: int,
) -> tuple[int, int] | None:
	if not row_boxes:
		return None

	y0 = min(box[1] for box in row_boxes)
	y1 = max(box[3] for box in row_boxes)
	row_h = y1 - y0
	search_from = y0 + int(row_h * 0.70)
	hits: list[int] = []

	for y in range(search_from, y1):
		count = 0
		for x0, cy0, x1, cy1 in row_boxes:
			cell = rgb[cy0:cy1, x0:x1]
			local_y = y - cy0
			if 0 <= local_y < cell.shape[0] and row_is_text(cell, local_y):
				count += 1
		if count >= min_hits:
			hits.append(y)

	if not hits:
		return None

	cluster = cluster_lines(hits)[-1]
	return cluster[0], cluster[-1] + 1


def split_above_text(cell: np.ndarray, text_top: int) -> int:
	for y in range(text_top - 1, -1, -1):
		if row_is_full_white(cell[y]):
			return y
	return max(0, text_top - 1)


def crop_icon(cell: np.ndarray, bottom: int, padding: int) -> Image.Image:
	icon = cell[:bottom, :, :]
	mask = np.any(icon < WHITE, axis=2)
	rows = np.any(mask, axis=1)
	cols = np.any(mask, axis=0)
	if not rows.any():
		return Image.fromarray(icon)

	top, down = np.where(rows)[0][[0, -1]]
	left, right = np.where(cols)[0][[0, -1]]
	top = max(0, top - padding)
	left = max(0, left - padding)
	down = min(icon.shape[0] - 1, down + padding)
	right = min(icon.shape[1] - 1, right + padding)
	return Image.fromarray(icon[top:down + 1, left:right + 1])


def ocr_label(cell: np.ndarray, text_top: int, text_bottom: int) -> str:
	import pytesseract
	from PIL import ImageOps

	pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
	strip = cell[text_top:text_bottom, :, :]
	gray = ImageOps.grayscale(Image.fromarray(strip))
	gray = gray.point(lambda value: 0 if value < 170 else 255)
	scale = max(4, 1000 // max(gray.width, 1))
	gray = gray.resize((gray.width * scale, max(120, gray.height * scale)))
	text = pytesseract.image_to_string(gray, config='--psm 6 -l eng').strip()
	text = re.sub(r'[^A-Za-z0-9\s\-&]', ' ', text)
	text = re.sub(r'\s+', ' ', text).strip().lower()
	text = text.replace(' & ', ' and ')
	return slugify(text)


def unique_path(folder: Path, stem: str) -> Path:
	path = folder / f'{stem}.png'
	if not path.exists():
		return path
	index = 2
	while (folder / f'{stem}_{index}.png').exists():
		index += 1
	return folder / f'{stem}_{index}.png'


def process_sheet(
	input_path: Path,
	output_dir: Path,
	rows: int,
	cols: int,
	padding: int,
) -> list[Path]:
	rgb = np.array(Image.open(input_path).convert('RGB'))
	boxes = grid_cells(rgb, rows, cols)
	output_dir.mkdir(parents=True, exist_ok=True)

	row_groups: list[list[tuple[int, int, int, int]]] = [[] for _ in range(rows)]
	for index, box in enumerate(boxes):
		row_groups[index // cols].append(box)

	text_spans: list[tuple[int, int] | None] = []
	min_hits = max(3, cols - 1)
	for group in row_groups:
		text_spans.append(find_row_text_span(rgb, group, min_hits=min_hits))

	saved: list[Path] = []
	meta: list[dict] = []
	for index, (x0, y0, x1, y1) in enumerate(boxes):
		cell = rgb[y0:y1, x0:x1]
		grid_row = index // cols
		span = text_spans[grid_row]

		if span is None:
			text_top = int(cell.shape[0] * 0.78)
			text_bottom = cell.shape[0]
		else:
			sheet_top, sheet_bottom = span
			text_top = max(int(cell.shape[0] * 0.68), sheet_top - y0)
			text_bottom = min(cell.shape[0], sheet_bottom - y0)

		icon_bottom = split_above_text(cell, text_top)
		label = ocr_label(cell, text_top, text_bottom)
		stem = label or f'cell_{index + 1:02d}'
		result = crop_icon(cell, icon_bottom, padding)
		out_path = unique_path(output_dir, stem)
		result.save(out_path)
		saved.append(out_path)
		meta.append({
			'index': index,
			'ocr': label or '',
			'file': out_path.name,
		})
		print(
			f'{input_path.name} [{index + 1}/{len(boxes)}] '
			f'-> {out_path.name} ({label or "?"}) '
			f'cut={icon_bottom}/{cell.shape[0]} text={text_top}-{text_bottom}'
		)

	meta_path = output_dir / 'split_meta.json'
	meta_path.write_text(
		json.dumps(meta, ensure_ascii=False, indent=2),
		encoding='utf-8',
	)

	return saved


def main() -> None:
	parser = argparse.ArgumentParser(description='Split sprite sheets by visual text rows and white gaps.')
	parser.add_argument('--file', help='png file in input-dir or absolute path')
	parser.add_argument('--input-dir', default='inputs')
	parser.add_argument('--output-dir', default='outputs')
	parser.add_argument('--rows', type=int, default=3)
	parser.add_argument('--cols', type=int, default=5)
	parser.add_argument('--padding', type=int, default=24)
	parser.add_argument('--clean', action='store_true')
	args = parser.parse_args()

	input_dir = Path(args.input_dir)
	output_dir = Path(args.output_dir)

	if args.file:
		input_path = Path(args.file)
		if not input_path.is_absolute():
			input_path = input_dir / input_path
		files = [input_path]
		if args.output_dir == 'outputs':
			output_dir = Path('outputs') / input_path.stem
	else:
		files = sorted(input_dir.glob('*.png'))

	if args.clean and output_dir.exists():
		for path in output_dir.glob('*.png'):
			path.unlink()

	if not files:
		raise SystemExit('no png files found')

	for input_path in files:
		target = output_dir if args.file else output_dir / input_path.stem
		print(f'processing {input_path.name} -> {target}')
		process_sheet(input_path, target, args.rows, args.cols, args.padding)


if __name__ == '__main__':
	main()
