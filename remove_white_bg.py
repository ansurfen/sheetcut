import argparse
from collections import deque
from pathlib import Path

import numpy as np
from PIL import Image

def sample_border_color(rgb: np.ndarray) -> np.ndarray:
	h, w = rgb.shape[:2]
	border_pixels = np.concatenate([
		rgb[0].reshape(-1, 3),
		rgb[-1].reshape(-1, 3),
		rgb[:, 0].reshape(-1, 3),
		rgb[:, -1].reshape(-1, 3),
	])
	return np.median(border_pixels, axis=0)


def flood_fill_background(rgb: np.ndarray, tolerance: int, min_brightness: int = 238) -> np.ndarray:
	h, w = rgb.shape[:2]
	ref = sample_border_color(rgb)
	bg_mask = np.zeros((h, w), dtype=bool)
	queue: deque[tuple[int, int]] = deque()

	def matches(y: int, x: int) -> bool:
		pixel = rgb[y, x]
		if int(np.min(pixel)) < min_brightness:
			return False
		diff = np.abs(pixel.astype(np.int16) - ref.astype(np.int16))
		return bool(np.all(diff <= tolerance))

	for x in range(w):
		if matches(0, x):
			queue.append((0, x))
		if matches(h - 1, x):
			queue.append((h - 1, x))
	for y in range(h):
		if matches(y, 0):
			queue.append((y, 0))
		if matches(y, w - 1):
			queue.append((y, w - 1))

	while queue:
		y, x = queue.popleft()
		if bg_mask[y, x]:
			continue
		if not matches(y, x):
			continue
		bg_mask[y, x] = True
		if y > 0:
			queue.append((y - 1, x))
		if y + 1 < h:
			queue.append((y + 1, x))
		if x > 0:
			queue.append((y, x - 1))
		if x + 1 < w:
			queue.append((y, x + 1))

	return bg_mask


def remove_edge_fringe(rgb: np.ndarray, bg_mask: np.ndarray, tolerance: int, passes: int = 6) -> np.ndarray:
	ref = sample_border_color(rgb)
	diff = np.max(np.abs(rgb.astype(np.int16) - ref.astype(np.int16)), axis=2)
	bright = np.min(rgb, axis=2) >= 190

	for _ in range(passes):
		padded = np.pad(bg_mask, 1, mode='constant', constant_values=False)
		touches_bg = (
			padded[:-2, 1:-1] | padded[2:, 1:-1] |
			padded[1:-1, :-2] | padded[1:-1, 2:]
		) & ~bg_mask

		fringe = touches_bg & bright & (diff <= tolerance + 18)
		if not fringe.any():
			break
		bg_mask = bg_mask | fringe

	return bg_mask


def build_alpha(bg_mask: np.ndarray) -> np.ndarray:
	alpha = np.full(bg_mask.shape, 255, dtype=np.uint8)
	alpha[bg_mask] = 0
	return alpha


def crop_to_content(rgba: Image.Image) -> Image.Image:
	alpha = np.array(rgba.getchannel('A'))
	rows = np.any(alpha > 0, axis=1)
	cols = np.any(alpha > 0, axis=0)

	if not rows.any() or not cols.any():
		raise ValueError('image has no visible content after background removal')

	top, bottom = np.where(rows)[0][[0, -1]]
	left, right = np.where(cols)[0][[0, -1]]
	return rgba.crop((left, top, right + 1, bottom + 1))


def remove_background(image: Image.Image, tolerance: int) -> Image.Image:
	rgb = np.array(image.convert('RGB'))
	bg_mask = flood_fill_background(rgb, tolerance)
	bg_mask = remove_edge_fringe(rgb, bg_mask, tolerance)
	alpha = build_alpha(bg_mask)
	rgba = np.dstack([rgb, alpha])
	return Image.fromarray(rgba)


def process(input_path: Path, output_path: Path, tolerance: int, crop_only: bool) -> None:
	image = Image.open(input_path)
	if crop_only:
		result = crop_to_content(image.convert('RGBA'))
	else:
		result = remove_background(image, tolerance)
		result = crop_to_content(result)
	result.save(output_path)
	print(f'Saved: {output_path} ({result.size[0]}x{result.size[1]})')


def main() -> None:
	parser = argparse.ArgumentParser(description='Remove connected background and crop to content.')
	parser.add_argument('input', nargs='?', default='bcfac509-c9dc-4c29-b1d5-cec6a67f9986.png')
	parser.add_argument('-o', '--output', help='output path (default: <input>_nobg.png)')
	parser.add_argument('--input-dir', help='process all PNG files in a directory')
	parser.add_argument('--output-dir', help='output directory for batch mode')
	parser.add_argument('-t', '--tolerance', type=int, default=35, help='background color tolerance per channel')
	parser.add_argument('--crop-only', action='store_true', help='only crop transparent padding from an existing PNG')
	args = parser.parse_args()

	if args.input_dir:
		input_dir = Path(args.input_dir)
		output_dir = Path(args.output_dir or 'output')
		output_dir.mkdir(parents=True, exist_ok=True)
		files = sorted(input_dir.glob('*.png'))
		if not files:
			raise SystemExit(f'no png files found in {input_dir}')
		for input_path in files:
			output_path = output_dir / input_path.name
			process(input_path, output_path, args.tolerance, args.crop_only)
		return

	input_path = Path(args.input)
	if args.output:
		output_path = Path(args.output)
	elif args.crop_only:
		output_path = input_path.with_name(f'{input_path.stem}_cropped{input_path.suffix}')
	else:
		output_path = input_path.with_name(f'{input_path.stem}_nobg.png')
	process(input_path, output_path, args.tolerance, args.crop_only)


if __name__ == '__main__':
	main()
