"""OpenCV image preprocessing pipeline for handwritten exam sheets.

Implements deterministic, zero-ML-cost cleanup before OCR/VLM inference:
1. Optional header masking (privacy guard for student names/roll numbers)
2. Document edge detection & 4-point perspective warp (with deskew fallback)
3. Illumination & shadow normalization without erasing faint blue ballpoint ink
4. Light ruled-line suppression
5. Resolution standardization into the VLM-friendly 300-1000 px range

Usage (CLI):
    python preprocess.py --input raw_pages/ --output cleaned_pages/
    python preprocess.py --input page1.jpg --output page1_clean.png --mask-header 0.10
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Union

import cv2
import numpy as np
from PIL import Image

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def load_bgr(image_input: Union[str, Path, Image.Image, np.ndarray]) -> np.ndarray:
    """Load an image from a path, PIL Image, or ndarray into BGR uint8 format."""
    if isinstance(image_input, (str, Path)):
        img = cv2.imread(str(image_input), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"Could not read image: {image_input}")
        return img
    if isinstance(image_input, Image.Image):
        rgb = np.array(image_input.convert("RGB"))
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    if isinstance(image_input, np.ndarray):
        if image_input.ndim == 2:
            return cv2.cvtColor(image_input, cv2.COLOR_GRAY2BGR)
        return image_input.copy()
    raise TypeError(f"Unsupported image type: {type(image_input)}")


def mask_top_header(bgr: np.ndarray, header_ratio: float = 0.0) -> np.ndarray:
    """Mask the top fraction of a sheet to strip student PII before external APIs."""
    if header_ratio <= 0.0:
        return bgr
    ratio = min(max(header_ratio, 0.0), 0.5)
    out = bgr.copy()
    cutoff = int(out.shape[0] * ratio)
    if cutoff > 0:
        out[:cutoff, :] = 255
    return out


def _order_quad_points(pts: np.ndarray) -> np.ndarray:
    """Order 4 points as: top-left, top-right, bottom-right, bottom-left."""
    rect = np.zeros((4, 2), dtype="float32")
    sums = pts.sum(axis=1)
    diffs = np.diff(pts, axis=1)
    rect[0] = pts[np.argmin(sums)]
    rect[2] = pts[np.argmax(sums)]
    rect[1] = pts[np.argmin(diffs)]
    rect[3] = pts[np.argmax(diffs)]
    return rect


def _quad_angles_valid(rect: np.ndarray, min_deg: float = 55.0, max_deg: float = 125.0) -> bool:
    """Return True if all 4 interior angles of the ordered quad look rectangular."""
    for i in range(4):
        p0 = rect[i]
        p1 = rect[(i - 1) % 4]
        p2 = rect[(i + 1) % 4]
        v1 = p1 - p0
        v2 = p2 - p0
        denom = float(np.linalg.norm(v1) * np.linalg.norm(v2))
        if denom < 1e-6:
            return False
        cos_theta = float(np.clip(np.dot(v1, v2) / denom, -1.0, 1.0))
        angle = float(np.degrees(np.arccos(cos_theta)))
        if angle < min_deg or angle > max_deg:
            return False
    return True


def perspective_warp_document(
    bgr: np.ndarray,
    min_area_ratio: float = 0.50,
) -> tuple[np.ndarray, bool]:
    """Detect a clear outer 4-corner sheet boundary and warp to a top-down view.

    Uses morphological closing on a downscaled copy so internal handwriting and
    ruled lines are ignored. Only warps when a strictly convex, nearly-rectangular
    page boundary covering >= 50% of the image is found; otherwise returns as-is
    so text near margins is never accidentally cropped.
    """
    h, w = bgr.shape[:2]
    scale = min(1.0, 600.0 / float(max(h, w)))
    small = (
        cv2.resize(bgr, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
        if scale < 1.0
        else bgr
    )
    sh, sw = small.shape[:2]

    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    closed = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
    blurred = cv2.GaussianBlur(closed, (7, 7), 0)
    edges = cv2.Canny(blurred, 40, 130)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return bgr, False

    img_area = float(sh * sw)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:5]

    for contour in contours:
        area = cv2.contourArea(contour)
        if area < img_area * min_area_ratio:
            continue
        peri = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.025 * peri, True)
        if len(approx) != 4 or not cv2.isContourConvex(approx):
            continue

        rect_small = _order_quad_points(approx.reshape(4, 2).astype("float32"))
        if not _quad_angles_valid(rect_small):
            continue

        rect = rect_small / scale
        tl, tr, br, bl = rect
        max_w = max(int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl))), 1)
        max_h = max(int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl))), 1)
        aspect = max_w / float(max_h)
        if aspect < 0.4 or aspect > 2.5:
            continue

        dst = np.array(
            [[0, 0], [max_w - 1, 0], [max_w - 1, max_h - 1], [0, max_h - 1]],
            dtype="float32",
        )
        matrix = cv2.getPerspectiveTransform(rect, dst)
        warped = cv2.warpPerspective(
            bgr, matrix, (max_w, max_h), flags=cv2.INTER_CUBIC, borderValue=(255, 255, 255)
        )
        return warped, True

    return bgr, False


def deskew_image(bgr: np.ndarray, max_skew_deg: float = 15.0) -> np.ndarray:
    """Correct small page tilt using dominant text/line angles via Hough lines."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    inverted = cv2.bitwise_not(gray)
    thresh = cv2.threshold(inverted, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]

    # Connect characters horizontally into line bands so line angles dominate.
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 3))
    connected = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

    lines = cv2.HoughLinesP(
        connected,
        rho=1,
        theta=np.pi / 180.0,
        threshold=80,
        minLineLength=max(40, bgr.shape[1] // 8),
        maxLineGap=20,
    )

    angles: list[float] = []
    if lines is not None:
        for line in lines[:, 0, :]:
            x1, y1, x2, y2 = line
            dx = x2 - x1
            dy = y2 - y1
            if dx == 0:
                continue
            angle = float(np.degrees(np.arctan2(dy, dx)))
            if abs(angle) <= max_skew_deg:
                angles.append(angle)

    if not angles:
        return bgr

    median_angle = float(np.median(angles))
    if abs(median_angle) < 0.35:
        return bgr

    h, w = bgr.shape[:2]
    center = (w / 2.0, h / 2.0)
    rot_matrix = cv2.getRotationMatrix2D(center, median_angle, 1.0)
    return cv2.warpAffine(
        bgr,
        rot_matrix,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )


def remove_shadows(bgr: np.ndarray) -> np.ndarray:
    """Smoothly normalize uneven lighting/shadows without creating blotches or amplifying bleed-through.

    Estimates the paper illumination field on an 8x-downsampled image using morphological
    closing + wide Gaussian blur (so thin ink vanishes cleanly without circular ring artifacts),
    then divides by the upsampled background and softly lifts paper white.
    """
    h, w = bgr.shape[:2]
    sw = max(64, w // 8)
    sh = max(64, h // 8)
    small = cv2.resize(bgr, (sw, sh), interpolation=cv2.INTER_AREA)

    close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    bg_small = cv2.morphologyEx(small, cv2.MORPH_CLOSE, close_k)
    sigma = max(5.0, min(sw, sh) / 10.0)
    bg_small = cv2.GaussianBlur(bg_small, (0, 0), sigmaX=sigma, sigmaY=sigma)
    bg = cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)

    normalized = (bgr.astype(np.float32) / np.maximum(bg, 15.0)) * 245.0
    normalized = np.clip(normalized, 0.0, 255.0)

    # Gentle global paper-white lift (avoids local tile CLAHE blotches & back-page bleed-through).
    gray_est = cv2.cvtColor(normalized.astype(np.uint8), cv2.COLOR_BGR2GRAY)
    paper_level = float(np.percentile(gray_est, 85))
    if paper_level > 140.0:
        lift = 250.0 / paper_level
        normalized = np.clip(normalized * lift, 0.0, 255.0)

    return normalized.astype(np.uint8)


def suppress_ruled_lines(bgr: np.ndarray) -> np.ndarray:
    """Gently attenuate thin horizontal notebook ruled lines without breaking ink strokes."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    inv = 255 - gray

    line_len = max(45, bgr.shape[1] // 5)
    horiz_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (line_len, 1))
    detected_lines = cv2.morphologyEx(inv, cv2.MORPH_OPEN, horiz_kernel)

    vert_check = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 5))
    thick_ink = cv2.morphologyEx(inv, cv2.MORPH_OPEN, vert_check)
    pure_lines = cv2.subtract(detected_lines, thick_ink)

    mask = pure_lines > 30
    if not np.any(mask):
        return bgr
    out = bgr.copy()
    soft_bg = cv2.medianBlur(bgr, 9)
    out[mask] = soft_bg[mask]
    return out


def resize_to_bounds(
    bgr: np.ndarray,
    min_dim: int = 384,
    max_dim: int = 1024,
) -> np.ndarray:
    """Resize longest/shortest edge into [min_dim, max_dim] preserving aspect ratio."""
    h, w = bgr.shape[:2]
    longest = max(h, w)
    shortest = min(h, w)

    scale = 1.0
    if longest > max_dim:
        scale = max_dim / float(longest)
    elif shortest < min_dim:
        scale = min_dim / float(shortest)

    if abs(scale - 1.0) < 1e-3:
        return bgr

    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    return cv2.resize(bgr, (new_w, new_h), interpolation=interp)


def preprocess_array(
    image_input: Union[str, Path, Image.Image, np.ndarray],
    *,
    warp: bool = True,
    deskew: bool = True,
    denoise_shadows: bool = True,
    remove_lines: bool = False,
    min_dim: int = 384,
    max_dim: int = 1024,
    header_mask_ratio: float = 0.0,
) -> np.ndarray:
    """Run the full deterministic OpenCV cleanup pipeline and return a BGR array."""
    img = load_bgr(image_input)
    if header_mask_ratio > 0.0:
        img = mask_top_header(img, header_mask_ratio)
    if warp:
        img, _ = perspective_warp_document(img)
    if deskew:
        img = deskew_image(img)
    if denoise_shadows:
        img = remove_shadows(img)
    if remove_lines:
        img = suppress_ruled_lines(img)
    img = resize_to_bounds(img, min_dim=min_dim, max_dim=max_dim)
    return img


def preprocess_image(
    image_input: Union[str, Path, Image.Image, np.ndarray],
    **kwargs,
) -> Image.Image:
    """Run OpenCV preprocessing and return an RGB PIL Image ready for HF/VLM models."""
    cleaned_bgr = preprocess_array(image_input, **kwargs)
    rgb = cv2.cvtColor(cleaned_bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def _process_path(input_path: Path, output_path: Path, **kwargs) -> int:
    if input_path.is_file():
        output_path.parent.mkdir(parents=True, exist_ok=True)
        cleaned = preprocess_array(input_path, **kwargs)
        cv2.imwrite(str(output_path), cleaned)
        return 1

    if not input_path.is_dir():
        raise FileNotFoundError(f"Input path does not exist: {input_path}")

    output_path.mkdir(parents=True, exist_ok=True)
    count = 0
    for file_path in sorted(input_path.iterdir()):
        if file_path.is_file() and file_path.suffix.lower() in IMAGE_EXTENSIONS:
            cleaned = preprocess_array(file_path, **kwargs)
            dest = output_path / f"{file_path.stem}.png"
            cv2.imwrite(str(dest), cleaned)
            count += 1
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description="OpenCV cleanup for handwritten exam sheets.")
    parser.add_argument("--input", required=True, help="Input image file or directory.")
    parser.add_argument("--output", required=True, help="Output image file or directory.")
    parser.add_argument("--no-warp", action="store_true", help="Disable 4-point page warp.")
    parser.add_argument("--no-deskew", action="store_true", help="Disable tilt deskewing.")
    parser.add_argument("--no-shadows", action="store_true", help="Disable shadow normalization.")
    parser.add_argument(
        "--remove-lines",
        action="store_true",
        help="Enable gentle ruled-line attenuation (off by default for VLMs).",
    )
    parser.add_argument("--min-dim", type=int, default=384, help="Minimum edge size in px.")
    parser.add_argument("--max-dim", type=int, default=1024, help="Maximum edge size in px.")
    parser.add_argument(
        "--mask-header",
        type=float,
        default=0.0,
        help="Fraction of top sheet height to mask for PII privacy (e.g. 0.10).",
    )
    args = parser.parse_args()

    processed = _process_path(
        Path(args.input),
        Path(args.output),
        warp=not args.no_warp,
        deskew=not args.no_deskew,
        denoise_shadows=not args.no_shadows,
        remove_lines=args.remove_lines,
        min_dim=args.min_dim,
        max_dim=args.max_dim,
        header_mask_ratio=args.mask_header,
    )
    print(f"Preprocessed {processed} image(s) -> {args.output}")


if __name__ == "__main__":
    main()
