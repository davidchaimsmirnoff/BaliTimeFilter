"""ZenFilter v3 — female faces + nudity, with TILED nudity detection.

Why tiling: NudeNet shrinks its input to 320x320. On a full 1920x1080 screen,
small thumbnails become a few pixels and are undetectable. Splitting the screen
into overlapping tiles and scanning each one separately fixes this.

Files needed next to this script: det_10g.onnx, genderage.onnx
Install:  python -m pip install onnxruntime dxcam opencv-python numpy nudenet
Run:      py index.py
"""
import dxcam, cv2, threading, time, ctypes
import tkinter as tk
import numpy as np
import onnxruntime as ort
import os
from nudenet import NudeDetector

BASE = os.path.dirname(os.path.abspath(__file__))

# ---------------- Tuning ----------------
NSFW_BLOCK_CLASSES = {
    "FEMALE_GENITALIA_EXPOSED",
    "FEMALE_GENITALIA_COVERED",
    "FEMALE_BREAST_EXPOSED",
    "FEMALE_BREAST_COVERED",
    "BUTTOCKS_EXPOSED",
    "BUTTOCKS_COVERED",
    "ANUS_EXPOSED",
    "ANUS_COVERED",
    "MALE_GENITALIA_EXPOSED",
    "BELLY_EXPOSED",
}
NSFW_CONF = 0.25          # lower = more aggressive
NSFW_EXPAND = 2.5         # nudity blocks enlarged this much (covers whole thumbnail)
FACE_EXPAND = 1.6
TILE_COLS = 3             # 3x2 grid of tiles; use 4x3 for even smaller thumbnails
TILE_ROWS = 2
TILE_OVERLAP = 0.15       # 15% overlap so nothing hides on a seam
PERSIST_PASSES = 8        # passes a block survives without re-detection
                          # (passes are slower in v3, ~1s each, so 8 ~= 8 seconds)

# ---------------- SCRFD face detector ----------------
def distance2bbox(points, distance):
    x1 = points[:, 0] - distance[:, 0]
    y1 = points[:, 1] - distance[:, 1]
    x2 = points[:, 0] + distance[:, 2]
    y2 = points[:, 1] + distance[:, 3]
    return np.stack([x1, y1, x2, y2], axis=-1)

class FaceDetector:
    def __init__(self, path, conf=0.5):
        self.sess = ort.InferenceSession(path, providers=['CPUExecutionProvider'])
        self.input_name = self.sess.get_inputs()[0].name
        self.conf = conf
        self.size = 640
        self.strides = [8, 16, 32]
        self.cache = {}

    def detect(self, img):
        h, w = img.shape[:2]
        scale = self.size / max(h, w)
        nh, nw = int(h * scale), int(w * scale)
        det_img = np.zeros((self.size, self.size, 3), dtype=np.uint8)
        det_img[:nh, :nw] = cv2.resize(img, (nw, nh))
        blob = cv2.dnn.blobFromImage(det_img, 1.0 / 128, (self.size, self.size),
                                     (127.5, 127.5, 127.5), swapRB=True)
        outs = self.sess.run(None, {self.input_name: blob})
        all_scores, all_boxes = [], []
        for idx, stride in enumerate(self.strides):
            scores = outs[idx].reshape(-1)
            bbox_preds = outs[idx + 3].reshape(-1, 4) * stride
            hh = ww = self.size // stride
            key = (hh, ww, stride)
            if key not in self.cache:
                ac = np.stack(np.mgrid[:hh, :ww][::-1], axis=-1).astype(np.float32)
                ac = (ac * stride).reshape(-1, 2)
                ac = np.stack([ac] * 2, axis=1).reshape(-1, 2)
                self.cache[key] = ac
            ac = self.cache[key]
            pos = np.where(scores >= self.conf)[0]
            boxes = distance2bbox(ac, bbox_preds)
            all_scores.append(scores[pos])
            all_boxes.append(boxes[pos])
        scores = np.concatenate(all_scores)
        boxes = np.concatenate(all_boxes) / scale
        if len(scores) == 0:
            return []
        idxs = cv2.dnn.NMSBoxes(
            [[float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])] for b in boxes],
            scores.tolist(), self.conf, 0.4)
        return [boxes[i] for i in np.array(idxs).flatten()]

# ---------------- Gender classifier ----------------
class GenderClassifier:
    def __init__(self, path):
        self.sess = ort.InferenceSession(path, providers=['CPUExecutionProvider'])

    def is_female(self, frame, box):
        x1, y1, x2, y2 = box
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        half = max(x2 - x1, y2 - y1) * 0.75
        h, w = frame.shape[:2]
        a = int(max(0, cx - half)); b = int(max(0, cy - half))
        c = int(min(w, cx + half));  d = int(min(h, cy + half))
        crop = frame[b:d, a:c]
        if crop.size == 0:
            return False
        blob = cv2.dnn.blobFromImage(cv2.resize(crop, (96, 96)), 1.0, (96, 96),
                                     (0, 0, 0), swapRB=True)
        pred = self.sess.run(None, {'data': blob})[0][0]
        return int(np.argmax(pred[:2])) == 0

# ---------------- Tiled NSFW detection ----------------
def make_tiles(w, h):
    """Return list of (x0, y0, x1, y1) tile rectangles with overlap."""
    tiles = []
    tw = w / TILE_COLS
    th = h / TILE_ROWS
    ox = tw * TILE_OVERLAP
    oy = th * TILE_OVERLAP
    for r in range(TILE_ROWS):
        for c in range(TILE_COLS):
            x0 = max(0, int(c * tw - ox))
            y0 = max(0, int(r * th - oy))
            x1 = min(w, int((c + 1) * tw + ox))
            y1 = min(h, int((r + 1) * th + oy))
            tiles.append((x0, y0, x1, y1))
    return tiles

def detect_nsfw_tiled(nude_det, frame):
    """Run NudeNet per tile, return boxes in full-frame coordinates."""
    h, w = frame.shape[:2]
    boxes = []
    tile_rects = make_tiles(w, h)
    tile_imgs = [np.ascontiguousarray(frame[y0:y1, x0:x1]) for (x0, y0, x1, y1) in tile_rects]
    try:
        results = nude_det.detect_batch(tile_imgs)   # batched if supported
    except Exception:
        results = [nude_det.detect(t) for t in tile_imgs]
    for (x0, y0, _, _), dets in zip(tile_rects, results):
        for d in dets:
            if d["class"] in NSFW_BLOCK_CLASSES and d["score"] >= NSFW_CONF:
                x, y, bw, bh = d["box"]
                boxes.append((x0 + x, y0 + y, x0 + x + bw, y0 + y + bh))
    return boxes

# ---------------- Load models ----------------
face_det = FaceDetector(os.path.join(BASE, "det_10g.onnx"))
gender = GenderClassifier(os.path.join(BASE, "genderage.onnx"))
nude_det = NudeDetector()
print("Models loaded: face + gender + nudity (tiled).")

# ---------------- Capture + tracking ----------------
camera = dxcam.create(output_color="BGR")
camera.start(target_fps=30)

latest_boxes = []
tracked = []
lock = threading.Lock()

def iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter == 0:
        return 0
    return inter / ((ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter)

def expand_box(box, frame_shape, factor):
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    hw = (x2 - x1) / 2 * factor
    hh = (y2 - y1) / 2 * factor
    h, w = frame_shape[:2]
    return (int(max(0, cx - hw)), int(max(0, cy - hh)),
            int(min(w, cx + hw)), int(min(h, cy + hh)))

def detect_loop():
    global latest_boxes, tracked
    n = 0
    while True:
        frame = camera.get_latest_frame()
        if frame is None:
            time.sleep(0.01)
            continue
        n += 1
        t0 = time.time()

        block_boxes = []

        # 1) Female faces (full frame — SCRFD handles small faces fine)
        try:
            for box in face_det.detect(frame):
                if gender.is_female(frame, box):
                    block_boxes.append(expand_box(box, frame.shape, FACE_EXPAND))
        except Exception as e:
            print("face det error:", e)

        # 2) Nudity — tiled so small thumbnails are detectable
        n_nsfw = 0
        try:
            nsfw_boxes = detect_nsfw_tiled(nude_det, frame)
            n_nsfw = len(nsfw_boxes)
            for nb in nsfw_boxes:
                block_boxes.append(expand_box(nb, frame.shape, NSFW_EXPAND))
        except Exception as e:
            print("nsfw det error:", e)

        latency = (time.time() - t0) * 1000

        # temporal persistence
        for t in tracked:
            t["ttl"] -= 1
        for nb in block_boxes:
            for t in tracked:
                if iou(nb, t["box"]) > 0.3:
                    t["box"] = nb
                    t["ttl"] = PERSIST_PASSES
                    break
            else:
                tracked.append({"box": nb, "ttl": PERSIST_PASSES})
        tracked = [t for t in tracked if t["ttl"] > 0]

        with lock:
            latest_boxes = [t["box"] for t in tracked]

        print(f"pass {n} | nsfw hits: {n_nsfw} | total blocks: {len(tracked)} | {latency:.0f}ms")

threading.Thread(target=detect_loop, daemon=True).start()

# ---------------- Overlay ----------------
root = tk.Tk()
root.attributes('-fullscreen', True)
root.attributes('-topmost', True)
root.overrideredirect(True)
root.configure(bg='black')
root.attributes('-transparentcolor', 'black')

screen_w = root.winfo_screenwidth()
screen_h = root.winfo_screenheight()

canvas = tk.Canvas(root, width=screen_w, height=screen_h,
                   bg='black', highlightthickness=0)
canvas.pack(fill=tk.BOTH, expand=True)

root.update_idletasks()
hwnd = ctypes.windll.user32.GetParent(root.winfo_id())
GWL_EXSTYLE = -20
style = ctypes.windll.user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
ctypes.windll.user32.SetWindowLongW(hwnd, GWL_EXSTYLE,
                                    style | 0x00080000 | 0x00000020)

def draw_overlay():
    canvas.delete("all")
    with lock:
        boxes = list(latest_boxes)
    b = 4
    canvas.create_rectangle(b, b, screen_w - b, screen_h - b,
                            outline='#00ff00', width=b)
    for (x1, y1, x2, y2) in boxes:
        canvas.create_rectangle(x1, y1, x2, y2, fill='#0a0a0a', outline='#0a0a0a')
    root.after(33, draw_overlay)

print("ZenFilter v3 running — tiled nudity + face detection. Ctrl+C to quit.")
draw_overlay()
root.mainloop()
print("Shutdown.")