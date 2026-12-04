# solvers.py
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from vlm_client import VLMClient

try:
    from preprocessing import preprocess_for_ocr
except ImportError:
    def preprocess_for_ocr(img: Image.Image) -> Image.Image:
        return img.convert("RGB")

DEBUG_DIR = Path("debug_runs")
DEBUG_DIR.mkdir(exist_ok=True)


def _get_font(size: int = 20):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def annotate_grid(img: Image.Image, rows: int = 3, cols: int = 3) -> Image.Image:
    """Deseneaza linii si etichete mari 1..(rows*cols) in coltul stanga-sus al fiecarei celule."""
    annotated = img.convert("RGB").copy()
    draw = ImageDraw.Draw(annotated)
    w, h = annotated.size
    cw, ch = w / float(cols), h / float(rows)
    font = _get_font(max(16, int(min(cw, ch) * 0.22)))

    for c in range(1, cols):
        draw.line([(int(c * cw), 0), (int(c * cw), h)], fill=(255, 255, 0), width=3)
    for r in range(1, rows):
        draw.line([(0, int(r * ch)), (w, int(r * ch))], fill=(255, 255, 0), width=3)

    idx = 1
    for r in range(rows):
        for c in range(cols):
            x0, y0 = int(c * cw) + 4, int(r * ch) + 4
            box_w = 34 if idx >= 10 else 26
            draw.rectangle([x0, y0, x0 + box_w, y0 + 28], fill=(0, 0, 0), outline=(255, 255, 0), width=2)
            draw.text((x0 + 6, y0 + 3), str(idx), fill=(255, 255, 0), font=font)
            idx += 1
    return annotated


def annotate_grid_center(img: Image.Image, rows: int = 4, cols: int = 4) -> Image.Image:
    """Deseneaza liniile grilei si numarul celulei chiar in CENTRUL fiecarui patrat."""
    annotated = img.convert("RGB").copy()
    draw = ImageDraw.Draw(annotated)
    w, h = annotated.size
    cw, ch = w / float(cols), h / float(rows)
    font = _get_font(max(18, int(min(cw, ch) * 0.28)))

    for c in range(1, cols):
        draw.line([(int(c * cw), 0), (int(c * cw), h)], fill=(0, 255, 0), width=3)
    for r in range(1, rows):
        draw.line([(0, int(r * ch)), (w, int(r * ch))], fill=(0, 255, 0), width=3)

    idx = 1
    for r in range(rows):
        for c in range(cols):
            cx, cy = int((c + 0.5) * cw), int((r + 0.5) * ch)
            draw.rectangle([cx - 18, cy - 16, cx + 18, cy + 16], fill=(0, 0, 0), outline=(0, 255, 0), width=2)
            draw.text((cx - (11 if idx >= 10 else 6), cy - 10), str(idx), fill=(255, 255, 0), font=font)
            idx += 1
    return annotated


def _crop_grid_tiles(img: Image.Image, rows: int = 3, cols: int = 3) -> list[tuple[int, Image.Image]]:
    """Imparte orice grila (3x3, 4x4, etc.) in imagini individuale numerotate 1..(rows*cols)."""
    w, h = img.size
    cw, ch = w / float(cols), h / float(rows)
    tiles = []
    idx = 1
    for r in range(rows):
        for c in range(cols):
            box = (int(c * cw), int(r * ch), int((c + 1) * cw), int((r + 1) * ch))
            tiles.append((idx, img.crop(box)))
            idx += 1
    return tiles


def _denoise_if_noisy(tile_img: Image.Image, threshold: float = 10.0) -> Image.Image:
    """Detecteaza zgomotul adversarial de pe un tile si il curata cu OpenCV."""
    arr = np.array(tile_img.convert("RGB"))
    med = cv2.medianBlur(arr, 3)
    noise_score = float(np.mean(np.abs(arr.astype(np.float32) - med.astype(np.float32))))
    if noise_score > threshold:
        cleaned = cv2.fastNlMeansDenoisingColored(arr, None, 12, 12, 7, 21)
        return Image.fromarray(cleaned)
    return tile_img


def solve_grid_rotation(img: Image.Image, rows: int = 3, cols: int = 3) -> dict:
    """Reasambleaza o grila 3x3 rotita (90 deg/click) potrivind marginile adiacente cu OpenCV."""
    tiles = _crop_grid_tiles(img, rows=rows, cols=cols)
    pad = 6
    rot_edges = []
    for _, tile in tiles:
        arr = np.array(tile.convert("RGB"), dtype=np.float32)
        variants = []
        for k in range(4):
            r_arr = np.rot90(arr, -k)
            top = r_arr[pad, pad:-pad]
            bottom = r_arr[-pad - 1, pad:-pad]
            left = r_arr[pad:-pad, pad]
            right = r_arr[pad:-pad, -pad - 1]
            t_res = cv2.resize(top.reshape(1, -1, 3), (32, 1)).reshape(32, 3)
            b_res = cv2.resize(bottom.reshape(1, -1, 3), (32, 1)).reshape(32, 3)
            l_res = cv2.resize(left.reshape(-1, 1, 3), (1, 32)).reshape(32, 3)
            r_res = cv2.resize(right.reshape(-1, 1, 3), (1, 32)).reshape(32, 3)
            variants.append((t_res, r_res, b_res, l_res))
        rot_edges.append(variants)

    h_cost = np.zeros((9, 9, 4, 4), dtype=np.float32)
    v_cost = np.zeros((9, 9, 4, 4), dtype=np.float32)
    for i in range(9):
        for j in range(9):
            if i == j:
                continue
            for ki in range(4):
                for kj in range(4):
                    h_cost[i, j, ki, kj] = np.mean(np.abs(rot_edges[i][ki][1] - rot_edges[j][kj][3]))
                    v_cost[i, j, ki, kj] = np.mean(np.abs(rot_edges[i][ki][2] - rot_edges[j][kj][0]))

    best_score = float("inf")
    best_rots = [0] * 9
    cur = [0] * 9

    def dfs(pos: int, score: float) -> None:
        nonlocal best_score, best_rots
        if score >= best_score:
            return
        if pos == 9:
            best_score = score
            best_rots = cur.copy()
            return
        r, c = divmod(pos, 3)
        for k in range(4):
            add = 0.0
            if c > 0:
                add += h_cost[pos - 1, pos, cur[pos - 1], k]
            if r > 0:
                add += v_cost[pos - 3, pos, cur[pos - 3], k]
            if score + add < best_score:
                cur[pos] = k
                dfs(pos + 1, score + add)

    dfs(0, 0.0)

    cells = []
    for idx, k in enumerate(best_rots, start=1):
        cells.extend([idx] * k)
    return {"cells": cells, "rows": 3, "cols": 3, "rotations": best_rots, "method": "opencv_edge_matching"}


def _is_single_continuous_image(img: Image.Image, label: str, rows: int, cols: int, vlm: VLMClient) -> bool:
    """Identifica daca grila este O SINGURA poza taiata in bucati sau poze independente."""
    if rows >= 4 or cols >= 4:
        return True
    prompt = (
        f"Look at this {rows}x{cols} grid. Is it ONE single continuous photograph split into {rows * cols} squares, "
        "or separate unrelated photos in each square?\n"
        'Return ONLY valid JSON: {"single_continuous_photo": true/false}'
    )
    res = vlm.ask_image(img, prompt, max_tokens=30)
    return str(res.get("single_continuous_photo", False)).lower() == "true"


def _parse_vlm_bbox(raw_box: list, w: int, h: int) -> tuple[float, float, float, float] | None:
    """Converteste bbox-ul VLM in pixeli reali (indiferent daca VLM a folosit 0..1, 0..1000 sau pixeli)."""
    if not (isinstance(raw_box, list) and len(raw_box) == 4):
        return None
    vals = [float(v) for v in raw_box]
    if max(vals) <= 1.0:
        return vals[0] * w, vals[1] * h, vals[2] * w, vals[3] * h
    if max(vals) > max(w, h) or (w <= 600 and h <= 600 and max(vals) > 460):
        return vals[0] * w / 1000.0, vals[1] * h / 1000.0, vals[2] * w / 1000.0, vals[3] * h / 1000.0
    return vals[0], vals[1], vals[2], vals[3]


def solve_click(
    img: Image.Image,
    label: str,
    instruction: str,
    vlm: VLMClient,
    grid_size: tuple[int, int] | None = None,
) -> dict:
    """Solver inteligent: separa grilele cu poze individuale de grilele dintr-o singura poza."""
    if (
        "reassemble" in instruction.lower()
        or "intersection" in instruction.lower()
        or "jigsaw" in label.lower()
    ):
        return solve_grid_rotation(img, rows=3, cols=3)

    rows, cols = grid_size if grid_size else (3, 3)

    if grid_size is not None or "3x3" in label or "grid" in label:
        if grid_size is None and any(k in instruction.lower() for k in ("stop sign", "crosswalk", "hydrant", "traffic light")):
            rows, cols = 4, 4

        is_single_photo = _is_single_continuous_image(img, label, rows, cols, vlm)

        # RAMURA A: O singura poza taiata in bucati -> localizam obiectul pe poza intreaga, apoi luam celulele
        if is_single_photo:
            w, h = img.size
            prompt = (
                f"Target object to locate: {instruction}.\n"
                f"Look at this entire continuous image (width={w}, height={h} pixels). Ignore the thin white grid lines.\n"
                "Find the bounding box [x1, y1, x2, y2] in PIXELS around the target object itself "
                "(for a Stop Sign, include the entire red octagonal sign board from top edge to bottom edge, "
                "but EXCLUDE the thin metal pole underneath).\n"
                'Return ONLY valid JSON: {"object_found": true/false, "bbox_px": [x1, y1, x2, y2]}'
            )
            res = vlm.ask_image(img, prompt, max_tokens=80)
            if str(res.get("object_found", True)).lower() == "false":
                return {"cells": [], "rows": rows, "cols": cols, "mode": "single_photo_bbox"}

            parsed = _parse_vlm_bbox(res.get("bbox_px"), w, h)
            if not parsed:
                return {"cells": [], "rows": rows, "cols": cols, "mode": "single_photo_bbox"}

            x1, y1, x2, y2 = parsed
            dbg = img.convert("RGB").copy()
            ImageDraw.Draw(dbg).rectangle([x1, y1, x2, y2], outline=(0, 255, 0), width=4)
            dbg.save(DEBUG_DIR / "last_detected_object.png")

            cw, ch = w / float(cols), h / float(rows)
            cells = []
            idx = 1
            for r in range(rows):
                for c in range(cols):
                    cx1, cy1, cx2, cy2 = c * cw, r * ch, (c + 1) * cw, (r + 1) * ch
                    ix1, iy1 = max(x1, cx1), max(y1, cy1)
                    ix2, iy2 = min(x2, cx2), min(y2, cy2)
                    if (ix2 - ix1) > 0 and (iy2 - iy1) > 0 and ((ix2 - ix1) * (iy2 - iy1)) > 0.04 * (cw * ch):
                        cells.append(idx)
                    idx += 1
            return {
                "cells": cells,
                "rows": rows,
                "cols": cols,
                "mode": "single_photo_bbox",
                "bbox_px": [round(x1), round(y1), round(x2), round(y2)],
            }

        # RAMURA B: Mai multe poze separate (ex: 3x3 cu masini, legume etc.) -> analiza per-tile in paralel
        tiles = _crop_grid_tiles(img, rows=rows, cols=cols)

        def describe_tile(item: tuple[int, Image.Image]) -> tuple[int, str]:
            idx, tile_img = item
            clean_tile = _denoise_if_noisy(tile_img)
            prompt = (
                "Identify the exact main subject in this photo in 1 short sentence. "
                "Specify if it is a real food/plant, a fruit, a vegetable, a vehicle, or a plastic toy/cartoon character. "
                'Return ONLY valid JSON: {"scene": "<description>"}'
            )
            res = vlm.ask_image(clean_tile, prompt, max_tokens=70)
            return idx, str(res.get("scene") or res.get("raw", ""))

        with ThreadPoolExecutor(max_workers=9) as pool:
            descriptions = dict(pool.map(describe_tile, tiles))

        desc_block = "\n".join(f"{i}: {descriptions[i]}" for i in range(1, rows * cols + 1))
        match_prompt = (
            f"CAPTCHA instruction: {instruction}\n\n"
            f"Descriptions of the {rows * cols} grid tiles:\n{desc_block}\n\n"
            f"Select all tile numbers (1 to {rows * cols}) that match '{instruction}' in everyday culinary/common sense "
            "(for example: carrots, onions, eggplants, tomatoes, corn, broccoli, peppers are vegetables; "
            "bananas, grapes, apples, avocados are fruits; plastic toys like Mr. Potato Head are NOT real vegetables; "
            "a bus or motorcycle is NOT a car).\n"
            'Return ONLY valid JSON: {"cells": [<int>]}'
        )
        match_res = vlm.ask_text(match_prompt, max_tokens=80)
        raw_cells = match_res.get("cells", [])
        cells = [int(c) for c in raw_cells if str(c).isdigit() and 1 <= int(c) <= rows * cols]
        return {"cells": sorted(set(cells)), "rows": rows, "cols": cols, "mode": "per_tile_independent", "per_cell": descriptions}

    # 3. Click pe coordonate libere (litere, forme, culori, ordine)
    w, h = img.size
    prompt = (
        f"CAPTCHA type: {label}. Instruction: {instruction}\n"
        f"Image dimensions: width={w}, height={h}. "
        "Locate the target elements to click in the required order and give their center pixel coordinates (x, y). "
        'Return ONLY valid JSON: {"points": [[<x>, <y>]]}'
    )
    return vlm.ask_image(img, prompt, max_tokens=300)


def _isolate_dark_text(img: Image.Image) -> tuple[Image.Image | None, int]:
    """Sterge liniile colorate din fundal (pastreaza doar cerneala inchisa) si numara caracterele.

    Returneaza (imagine curatata, nr. caractere) sau (None, 0) daca imaginea nu are text inchis pe fond deschis.
    """
    arr = np.array(img.convert("RGB"))
    h, w = arr.shape[:2]
    brightest = arr.max(axis=2)
    ink = (brightest < 90).astype(np.uint8) * 255
    ink = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    coverage = float(ink.mean()) / 255.0
    if not 0.03 <= coverage <= 0.6:
        return None, 0

    n, _, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    chars = sum(
        1 for i in range(1, n)
        if stats[i, cv2.CC_STAT_HEIGHT] > 0.3 * h and stats[i, cv2.CC_STAT_AREA] > 0.004 * h * w
    )

    soft = np.clip((brightest.astype(np.float32) - 60.0) / 80.0, 0.0, 1.0) * 255.0
    soft = cv2.GaussianBlur(soft.astype(np.uint8), (3, 3), 0)
    return Image.fromarray(soft).convert("RGB"), chars


_CONFUSABLE = {
    "O": "D0QCU", "D": "O0BP", "0": "ODQ", "Q": "O0G", "C": "GO", "G": "C6Q", "U": "VO",
    "S": "5Z8", "Z": "S27", "5": "S", "2": "Z", "8": "BS", "B": "8DRE", "3": "B8",
    "I": "L1TJ", "L": "I1", "1": "IL7", "T": "I7F", "7": "T1Z", "J": "I",
    "F": "EPT", "E": "FB", "P": "RFD", "R": "PKA", "K": "RX", "X": "KY", "Y": "VX", "V": "UYW",
    "N": "MHW", "M": "NW", "W": "MNV", "H": "NAM", "A": "RH4", "4": "A", "6": "GB", "9": "GQ",
}


def _rank_by_votes(answers: list[str], length: int, limit: int = 30) -> list[str]:
    """Voteaza fiecare pozitie separat si intoarce combinatiile in ordinea probabilitatii."""
    same_len = [a for a in answers if len(a) == length]
    beams: list[tuple[str, float]] = [("", 1.0)]
    for i in range(length):
        votes: dict[str, float] = {}
        for a in same_len:
            votes[a[i]] = votes.get(a[i], 0.0) + 1.0
        weights = dict(votes)
        for ch, v in votes.items():
            for rank, alt in enumerate(_CONFUSABLE.get(ch, "")):
                weights[alt] = weights.get(alt, 0.0) + 0.3 * v / (rank + 1)
        total = sum(weights.values())
        beams = [(t + ch, p * w / total) for t, p in beams for ch, w in weights.items()]
        beams = sorted(beams, key=lambda x: -x[1])[:limit * 5]
    return [t for t, _ in beams[:limit]]


def solve_normal(
    img: Image.Image,
    label: str,
    vlm: VLMClient,
    frames: list[Image.Image] | None = None,
) -> dict:
    """Solver pentru text distorsionat si aritmetica."""
    if "arithmetic" in label:
        prompt = (
            "Read the math expression in this CAPTCHA image and compute the exact integer result. "
            'Return ONLY valid JSON matching schema: {"expression": "<str>", "answer": "<int_str>"}'
        )
        return vlm.ask_image(preprocess_for_ocr(img), prompt)

    frames = frames or [img]
    isolated = [_isolate_dark_text(f) for f in frames]
    counts = [n for _, n in isolated if 3 <= n <= 12]
    n_chars = max(set(counts), key=counts.count) if counts else 0

    def make_prompt(amount: str) -> str:
        return (
            f"This CAPTCHA image shows {amount} wavy UPPERCASE letters or digits, not a real word. "
            "Transcribe them left to right. Ignore colored lines and corner icons. "
            'Return ONLY valid JSON: {"answer": "<str>"}'
        )

    plain = make_prompt("a random sequence of")
    variants: list[tuple[Image.Image, str]] = []
    for frame, (soft, _) in zip(frames, isolated):
        for im in (frame, soft):
            if im is None:
                continue
            variants.append((im, plain))
            if n_chars:
                variants.append((im, make_prompt(f"exactly {n_chars}")))

    def read(item: tuple[Image.Image, str]) -> str:
        try:
            res = vlm.ask_image(item[0], item[1], max_tokens=60)
        except Exception as e:
            print(f"  [!] Citire VLM esuata: {e}")
            return ""
        return re.sub(r"[^A-Z0-9]", "", str(res.get("answer", "")).upper())

    with ThreadPoolExecutor(max_workers=min(16, len(variants))) as pool:
        answers = [a for a in pool.map(read, variants) if a]
    if not answers:
        return {"answer": "", "candidates": []}

    lengths = [len(a) for a in answers]
    length = n_chars if n_chars in lengths else max(set(lengths), key=lengths.count)
    candidates = _rank_by_votes(answers, length)
    return {"answer": candidates[0], "candidates": candidates, "n_chars": n_chars, "readings": answers}


def solve_slider_opencv(bg_img: Image.Image, piece_img: Image.Image) -> int:
    """Gaseste offset-ul X exact in pixeli folosind Canny edges + template matching."""
    bg = cv2.cvtColor(np.array(bg_img.convert("RGB")), cv2.COLOR_RGB2GRAY)
    piece = cv2.cvtColor(np.array(piece_img.convert("RGB")), cv2.COLOR_RGB2GRAY)

    bg_edges = cv2.Canny(bg, 100, 200)
    piece_edges = cv2.Canny(piece, 100, 200)

    res = cv2.matchTemplate(bg_edges, piece_edges, cv2.TM_CCOEFF_NORMED)
    _, _, _, max_loc = cv2.minMaxLoc(res)
    return int(max_loc[0])


def solve_slider_vlm(img: Image.Image, vlm: VLMClient) -> dict:
    """Fallback VLM cand nu avem piesa separata de fundal (ex: alignment sliders)."""
    w, h = img.size
    prompt = (
        f"This image is {w}x{h} pixels and shows a slider/alignment CAPTCHA. "
        "Estimate the horizontal distance in pixels (dx) needed to align the piece with the gap. "
        'Return ONLY valid JSON matching schema: {"dx": <int>}'
    )
    return vlm.ask_image(img, prompt)


def solve_rotate(img: Image.Image, vlm: VLMClient) -> dict:
    """Estimeaza unghiul (0..360 grade) necesar pentru a indrepta obiectul in pozitie verticala."""
    prompt = (
        "This image shows a rotation CAPTCHA. Estimate how many degrees clockwise (0 to 360) "
        "the inner object must be rotated to stand upright, and slider_ratio = angle_deg / 360. "
        'Return ONLY valid JSON matching schema: {"angle_deg": <int>, "slider_ratio": <float>}'
    )
    return vlm.ask_image(img, prompt)


def solve_text_only(page_text: str, vlm: VLMClient) -> dict:
    """Solver pentru cele 2 clase pur text (commonsense reasoning, text-based arithmetic)."""
    prompt = (
        "Read the CAPTCHA question from the page text below and provide the short exact answer.\n"
        f"PAGE TEXT:\n{page_text[:1500]}\n\n"
        'Return ONLY valid JSON matching schema: {"answer": "<str>"}'
    )
    return vlm.ask_text(prompt)