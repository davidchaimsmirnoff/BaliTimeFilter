"""ZenFilter — blocks female faces on screen in real time.
Models: det_10g.onnx (SCRFD face detection) + genderage.onnx (InsightFace gender)
Put both .onnx files in the same folder as this script.

Install:  python -m pip install onnxruntime dxcam opencv-python numpy
Run:      py index.py
"""
import dxcam, cv2, threading, time, ctypes
import tkinter as tk
import numpy as np
import onnxruntime as ort
import os

BASE = os.path.dirname(os.path.abspath(__file__))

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
        """Crop face with 1.5x margin (square), resize 96x96, classify."""
        x1, y1, x2, y2 = box
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        half = max(x2 - x1, y2 - y1) * 0.75  # 1.5x box, half-size
        h, w = frame.shape[:2]
        a = int(max(0, cx - half)); b = int(max(0, cy - half))
        c = int(min(w, cx + half));  d = int(min(h, cy + half))
        crop = frame[b:d, a:c]
        if crop.size == 0:
            return False
        blob = cv2.dnn.blobFromImage(cv2.resize(crop, (96, 96)), 1.0, (96, 96),
                                     (0, 0, 0), swapRB=True)
        pred = self.sess.run(None, {'data': blob})[0][0]
        return int(np.argmax(pred[:2])) == 0  # 0 = female, 1 = male

detector = FaceDetector(os.path.join(BASE, "det_10g.onnx"))
gender = GenderClassifier(os.path.join(BASE, "genderage.onnx"))
print("Models loaded.")

# ---------------- Capture + tracking ----------------
camera = dxcam.create(output_color="BGR")
camera.start(target_fps=30)

latest_boxes = []
tracked = []
PERSIST_FRAMES = 30      # detection-loop iterations a block survives without re-detection
BLOCK_EXPAND = 3.0       # how much bigger the block is than the face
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

def expand_box(box, frame_shape):
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    hw = (x2 - x1) / 2 * BLOCK_EXPAND
    hh = (y2 - y1) / 2 * BLOCK_EXPAND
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
        faces = detector.detect(frame)
        female_boxes = []
        for box in faces:
            if gender.is_female(frame, box):
                female_boxes.append(expand_box(box, frame.shape))
        latency = (time.time() - t0) * 1000

        for t in tracked:
            t["ttl"] -= 1
        for nb in female_boxes:
            for t in tracked:
                if iou(nb, t["box"]) > 0.3:
                    t["box"] = nb
                    t["ttl"] = PERSIST_FRAMES
                    break
            else:
                tracked.append({"box": nb, "ttl": PERSIST_FRAMES})
        tracked = [t for t in tracked if t["ttl"] > 0]

        with lock:
            latest_boxes = [t["box"] for t in tracked]

        if n % 10 == 0:
            print(f"pass {n} | faces: {len(faces)} | female: {len(female_boxes)} | blocked: {len(tracked)} | {latency:.0f}ms")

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
                                    style | 0x00080000 | 0x00000020)  # LAYERED | TRANSPARENT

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

print("ZenFilter running — real gender model. Ctrl+C in terminal to quit.")
draw_overlay()
root.mainloop()
print("Shutdown.")