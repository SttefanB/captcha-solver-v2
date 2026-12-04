# solvers.py
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import time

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

# True daca un click pe tile il roteste in sens ORAR. Daca pe site se roteste antiorar, pune False.
CLICK_ROTATES_CLOCKWISE = True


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


def _find_tile_boxes(img: Image.Image, rows: int = 3, cols: int = 3) -> list[tuple[int, int, int, int]] | None:
    """Taie tile-urile exact pe continut (fara liniile albe dintre ele). None daca nu gaseste grila."""
    arr = np.array(img.convert("RGB"))
    white = arr.min(axis=2) > 235

    def spans(profile: np.ndarray, n: int):
        content = profile < 0.9
        out, start = [], None
        for i, v in enumerate(content):
            if v and start is None:
                start = i
            elif not v and start is not None:
                out.append((start, i))
                start = None
        if start is not None:
            out.append((start, len(content)))
        out = [s for s in out if s[1] - s[0] > 20]
        return out if len(out) == n else None

    xs = spans(white.mean(axis=0), cols)
    ys = spans(white.mean(axis=1), rows)
    if xs is None or ys is None:
        return None
    return [(x0, y0, x1, y1) for (y0, y1) in ys for (x0, x1) in xs]


def _debug_reassembled(tiles: list[tuple[int, Image.Image]], rots: list[int], rows: int = 3, cols: int = 3) -> None:
    """Salveaza imaginea reasamblata dupa rotatiile calculate."""
    w, h = tiles[0][1].size
    out = Image.new("RGB", (w * cols, h * rows), (255, 255, 255))
    for (idx, t), k in zip(tiles, rots):
        r, c = divmod(idx - 1, cols)
        rotated = t.rotate(-90 * k if CLICK_ROTATES_CLOCKWISE else 90 * k, expand=True).resize((w, h))
        out.paste(rotated, (c * w, r * h))
    out.save(DEBUG_DIR / "reassembled.png")


def solve_grid_rotation(img: Image.Image, rows: int = 3, cols: int = 3) -> dict:
    """Reasambleaza o grila 3x3 rotita (90 deg/click) potrivind marginile si gradientul cu OpenCV."""
    boxes = _find_tile_boxes(img, rows, cols)
    if boxes:
        tiles = [(i + 1, img.crop(b)) for i, b in enumerate(boxes)]
        pad = 2
    else:
        tiles = _crop_grid_tiles(img, rows=rows, cols=cols)
        pad = 8

    def norm_edge(e):
        return cv2.resize(e.reshape(1, -1, 3), (32, 1)).reshape(32, 3)

    rot_edges = []
    for _, tile in tiles:
        arr = np.array(tile.convert("RGB"), dtype=np.float32)
        variants = []
        for k in range(4):
            r_arr = np.rot90(arr, -k if CLICK_ROTATES_CLOCKWISE else k)
            top_out, top_in = r_arr[pad, pad:-pad], r_arr[pad + 2, pad:-pad]
            bot_out, bot_in = r_arr[-pad - 1, pad:-pad], r_arr[-pad - 3, pad:-pad]
            left_out, left_in = r_arr[pad:-pad, pad], r_arr[pad:-pad, pad + 2]
            right_out, right_in = r_arr[pad:-pad, -pad - 1], r_arr[pad:-pad, -pad - 3]

            variants.append((
                (norm_edge(top_out), norm_edge(top_in)),
                (norm_edge(right_out), norm_edge(right_in)),
                (norm_edge(bot_out), norm_edge(bot_in)),
                (norm_edge(left_out), norm_edge(left_in)),
            ))
        rot_edges.append(variants)

    h_cost = np.zeros((9, 9, 4, 4), dtype=np.float32)
    v_cost = np.zeros((9, 9, 4, 4), dtype=np.float32)
    for i in range(9):
        for j in range(9):
            if i == j:
                continue
            for ki in range(4):
                for kj in range(4):
                    r_out, r_in = rot_edges[i][ki][1]
                    l_out, l_in = rot_edges[j][kj][3]
                    h_cost[i, j, ki, kj] = (
                        np.mean(np.abs(r_out - l_out))
                        + 0.4 * np.mean(np.abs((r_out - r_in) - (l_in - l_out)))
                    )
                    b_out, b_in = rot_edges[i][ki][2]
                    t_out, t_in = rot_edges[j][kj][0]
                    v_cost[i, j, ki, kj] = (
                        np.mean(np.abs(b_out - t_out))
                        + 0.4 * np.mean(np.abs((b_out - b_in) - (t_in - t_out)))
                    )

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

    try:
        _debug_reassembled(tiles, best_rots, rows, cols)
    except Exception as e:
        print(f"  [!] Debug reassembled esuat: {e}")

    rounds = [[idx for idx, k in enumerate(best_rots, start=1) if k >= rnd] for rnd in range(1, 4)]
    cells = [idx for rnd in rounds for idx in rnd]
    return {
        "cells": cells,
        "rounds": rounds,
        "rows": 3,
        "cols": 3,
        "rotations": best_rots,
        "score": float(best_score),
        "method": "opencv_edge_matching",
    }


def apply_rotations(tile_locators: list, rotations: list[int], click_gap: float = 0.05, anim_s: float = 0.8) -> None:
    """Da click pe tile-uri pe runde si asteapta animatia CSS dupa fiecare runda."""
    for rnd in range(1, 4):
        clicked = False
        for idx, k in enumerate(rotations):
            if k >= rnd:
                tile_locators[idx].click()
                clicked = True
                time.sleep(click_gap)
        if clicked:
            time.sleep(anim_s)


def solve_rotation_loop(tile_locators: list, grab_grid, max_attempts: int = 3) -> bool:
    """Rezolva, aplica, face screenshot nou si verifica; repeta daca au ramas rotatii de facut."""
    for attempt in range(max_attempts):
        res = solve_grid_rotation(grab_grid())
        print(f"  [rot] incercarea {attempt + 1}: rotatii={res['rotations']}")
        if not any(res["rotations"]):
            return True
        apply_rotations(tile_locators, res["rotations"])
    res = solve_grid_rotation(grab_grid())
    return not any(res["rotations"])


_TTT_LINES = [
    (0, 1, 2), (3, 4, 5), (6, 7, 8),  # randuri
    (0, 3, 6), (1, 4, 7), (2, 5, 8),  # coloane
    (0, 4, 8), (2, 4, 6),             # diagonale
]


def _ttt_winner(board: list[str]) -> str | None:
    for a, b, c in _TTT_LINES:
        if board[a] != "." and board[a] == board[b] == board[c]:
            return board[a]
    return None


def _ttt_count_threats(board: list[str], player: str) -> int:
    """Numara cate linii au 2 piese ale lui `player` si 1 spatiu liber (furca = >= 2)."""
    threats = 0
    for a, b, c in _TTT_LINES:
        vals = [board[a], board[b], board[c]]
        if vals.count(player) == 2 and vals.count(".") == 1:
            threats += 1
    return threats


def _ttt_minimax(board: list[str], is_max: bool, me: str, opp: str, depth: int) -> int:
    w = _ttt_winner(board)
    if w == me:
        return 100 - depth
    if w == opp:
        return depth - 100
    if "." not in board:
        return 0

    if is_max:
        best = -999
        for i in range(9):
            if board[i] == ".":
                board[i] = me
                best = max(best, _ttt_minimax(board, False, me, opp, depth + 1))
                board[i] = "."
        return best
    else:
        best = 999
        for i in range(9):
            if board[i] == ".":
                board[i] = opp
                best = min(best, _ttt_minimax(board, True, me, opp, depth + 1))
                board[i] = "."
        return best


def _is_tic_tac_toe_board(img: Image.Image) -> bool:
    """Detecteaza vizual tabla de X si 0 din neal.fun (fundal gri deschis + cerc rosu / X albastru)."""
    arr = np.array(img.convert("RGB"), dtype=np.float32)
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    gray_bg = (np.abs(r - g) < 10) & (np.abs(g - b) < 10) & (r > 215) & (r < 252)
    red_o = (r > 180) & (g < 80) & (b < 80)
    blue_x = (b > 170) & (r < 90)
    return float(np.mean(gray_bg)) > 0.70 and (float(np.mean(red_o)) > 0.002 or float(np.mean(blue_x)) > 0.002)


def solve_tic_tac_toe(img: Image.Image) -> dict:
    """Citeste tabla 3x3 de Tic Tac Toe cu OpenCV si alege mutarea optima pentru a castiga."""
    tiles = _crop_grid_tiles(img, rows=3, cols=3)
    board = ["."] * 9
    for idx, tile in tiles:
        arr = np.array(tile.convert("RGB"), dtype=np.float32)
        h, w = arr.shape[:2]
        # Ignoram marginile exterioare ale celulei ca sa evitam liniile grilei
        inner = arr[int(h * 0.15):int(h * 0.85), int(w * 0.15):int(w * 0.85)]
        r, g, b = inner[:, :, 0], inner[:, :, 1], inner[:, :, 2]
        red_px = int(np.sum((r > 170) & (g < 90) & (b < 90)))
        blue_px = int(np.sum((b > 160) & (r < 100)))
        if red_px > 25 and red_px >= blue_px:
            board[idx - 1] = "O"
        elif blue_px > 25:
            board[idx - 1] = "X"

    # Pe neal.fun botul pune O (rosu), iar noi suntem X (albastru). Daca noi am pus deja O, inversam automat.
    n_x, n_o = board.count("X"), board.count("O")
    me, opp = ("O", "X") if n_x > n_o else ("X", "O")

    if _ttt_winner(board) == me or "." not in board:
        return {"cells": [], "rows": 3, "cols": 3, "board": board, "method": "tic_tac_toe_minimax"}

    empty_cells = [i for i in range(9) if board[i] == "."]

    # 1. Daca putem castiga imediat dintr-o mutare, o facem!
    for i in empty_cells:
        board[i] = me
        if _ttt_winner(board) == me:
            board[i] = "."
            return {"cells": [i + 1], "rows": 3, "cols": 3, "board": board, "move": i + 1, "method": "tic_tac_toe_win"}
        board[i] = "."

    # 2. Daca adversarul castiga la mutarea urmatoare, il blocam obligatoriu!
    for i in empty_cells:
        board[i] = opp
        if _ttt_winner(board) == opp:
            board[i] = "."
            return {"cells": [i + 1], "rows": 3, "cols": 3, "board": board, "move": i + 1, "method": "tic_tac_toe_block"}
        board[i] = "."

    # 3. Altfel alegem mutarea cu cel mai bun scor Minimax + bonus pentru furca (2 amenintari) si colturi
    corners = {0, 2, 6, 8}
    best_move = empty_cells[0]
    best_val = -99999
    for i in empty_cells:
        board[i] = me
        mm_score = _ttt_minimax(board, False, me, opp, 0)
        threats = _ttt_count_threats(board, me)
        # Bonus pentru creare furca (fork) si ocupare colturi (strategia care bate AI-ul neal.fun)
        heuristic = mm_score * 10 + threats * 15 + (4 if i == 4 else (3 if i in corners else 0))
        board[i] = "."
        if heuristic > best_val:
            best_val = heuristic
            best_move = i

    return {
        "cells": [best_move + 1],
        "rows": 3,
        "cols": 3,
        "board": board,
        "me": me,
        "move": best_move + 1,
        "method": "tic_tac_toe_minimax",
    }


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
    """Solver inteligent: separa Tic Tac Toe, grilele de rotatie, poza unica si pozele independente."""
    rows, cols = grid_size if grid_size else (3, 3)
    instr_low = (instruction or "").lower()

    # 0. Tic Tac Toe (Level 6: XOXO) - detectat dupa text sau vizual prin OpenCV
    if (
        "tic tac" in instr_low
        or "xoxo" in instr_low
        or (rows == 3 and cols == 3 and _is_tic_tac_toe_board(img))
    ):
        return solve_tic_tac_toe(img)

    # 1. Grila de rotatie (Level 5: Reassemble the Intersection)
    is_rotation_grid = (
        "reassemble" in instr_low
        or "intersection" in instr_low
        or "rotate" in instr_low
        or "jigsaw" in label.lower()
    )

    if not is_rotation_grid and rows == 3 and cols == 3 and not instr_low.strip():
        chk = vlm.ask_image(
            img,
            'Is this a 3x3 grid of rotated aerial road/intersection tiles that need to be rotated to connect? Return ONLY JSON: {"is_rot": true/false}',
            max_tokens=20,
        )
        is_rotation_grid = str(chk.get("is_rot", False)).lower() == "true"

    if is_rotation_grid:
        return solve_grid_rotation(img, rows=3, cols=3)

    if grid_size is not None or "3x3" in label or "grid" in label:
        if grid_size is None and any(k in instr_low for k in ("stop sign", "crosswalk", "hydrant", "traffic light")):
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
    """Sterge liniile colorate din fundal (pastreaza doar cerneala inchisa) si numara caracterele."""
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