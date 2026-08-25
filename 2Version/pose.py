"""Pose skeleton visualizer — RAW mode.
Draws a live keypoint skeleton over every person detected on screen.
No blocking, no gender, no filtering. Just: how many bodies can we map?

Install:  python -m pip install ultralytics dxcam opencv-python numpy
Run:      py pose_viz.py
"""
import dxcam, threading, time, ctypes
import tkinter as tk
import numpy as np
from ultralytics import YOLO

# ---------------- Tuning ----------------
IMG_SIZE = 1920      # inference resolution. Higher = detects smaller thumbnails.
                     # 1920 = full res (max recall), 1280 = faster, 640 = fastest
POSE_CONF = 0.20     # low threshold = catch as many people as possible
KPT_CONF = 0.30      # per-keypoint confidence to draw it
MODEL = "yolov8n-pose.pt"   # try "yolov8s-pose.pt" for better accuracy, still fast on A4500

# COCO skeleton: pairs of keypoint indices to connect with lines
# 0 nose 1 Leye 2 Reye 3 Lear 4 Rear 5 Lsho 6 Rsho 7 Lelb 8 Relb
# 9 Lwri 10 Rwri 11 Lhip 12 Rhip 13 Lkne 14 Rkne 15 Lank 16 Rank
SKELETON = [
    (0, 1), (0, 2), (1, 3), (2, 4),          # head
    (5, 6),                                   # shoulders
    (5, 7), (7, 9), (6, 8), (8, 10),          # arms
    (5, 11), (6, 12), (11, 12),               # torso
    (11, 13), (13, 15), (12, 14), (14, 16),   # legs
]

model = YOLO(MODEL)
model.to("cuda")
print(f"Pose model on GPU. Inference size: {IMG_SIZE}")

camera = dxcam.create(output_color="BGR")
camera.start(target_fps=30)

latest_people = []   # list of (keypoints_xy, keypoints_conf, box)
lock = threading.Lock()

def detect_loop():
    global latest_people
    n = 0
    fps_t = time.time()
    while True:
        frame = camera.get_latest_frame()
        if frame is None:
            time.sleep(0.005)
            continue
        n += 1
        t0 = time.time()
        results = model(frame, conf=POSE_CONF, imgsz=IMG_SIZE, verbose=False)
        people = []
        for r in results:
            if r.keypoints is None or r.boxes is None:
                continue
            kxy = r.keypoints.xy.cpu().numpy()
            kcf = r.keypoints.conf
            kcf = kcf.cpu().numpy() if kcf is not None else np.ones(kxy.shape[:2])
            bxs = r.boxes.xyxy.cpu().numpy()
            for i in range(len(bxs)):
                people.append((kxy[i], kcf[i], bxs[i]))
        with lock:
            latest_people = people
        if n % 30 == 0:
            dt = (time.time() - t0) * 1000
            fps = 30 / (time.time() - fps_t)
            fps_t = time.time()
            print(f"pass {n} | people detected: {len(people)} | inference {dt:.0f}ms | ~{fps:.0f} fps")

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
        people = list(latest_people)

    # status corner
    canvas.create_text(120, 20, text=f"bodies: {len(people)}",
                       fill='#00ff00', font=('Consolas', 14, 'bold'))

    for kxy, kcf, box in people:
        # faint bounding box
        x1, y1, x2, y2 = [int(v) for v in box]
        canvas.create_rectangle(x1, y1, x2, y2, outline='#004400', width=1)

        # skeleton lines
        for a, b in SKELETON:
            if kcf[a] > KPT_CONF and kcf[b] > KPT_CONF:
                canvas.create_line(int(kxy[a][0]), int(kxy[a][1]),
                                   int(kxy[b][0]), int(kxy[b][1]),
                                   fill='#00ff00', width=2)

        # keypoint dots
        for j in range(17):
            if kcf[j] > KPT_CONF:
                x, y = int(kxy[j][0]), int(kxy[j][1])
                r = 3
                color = '#ff3333' if j < 5 else '#00ccff'   # head red, body cyan
                canvas.create_oval(x - r, y - r, x + r, y + r,
                                   fill=color, outline=color)

    root.after(33, draw_overlay)

print("Pose visualizer running. Ctrl+C to quit.")
draw_overlay()
root.mainloop()
print("Shutdown.")