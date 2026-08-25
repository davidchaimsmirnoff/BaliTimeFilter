




"""Pose skeleton visualizer — RAW mode + Control GUI.
Draws a live keypoint skeleton over every person detected on screen.
Separate control window lets you toggle black box overlays.

Install:  python -m pip install ultralytics dxcam opencv-python numpy
Run:      py pose_viz_enhanced.py
"""
import dxcam, threading, time, ctypes
import tkinter as tk
from tkinter import ttk
import numpy as np
from ultralytics import YOLO

# ---------------- Tuning ----------------
IMG_SIZE = 1920      # inference resolution. Higher = detects smaller thumbnails.
                     # 1920 = full res (max recall), 1280 = faster, 640 = fastest
POSE_CONF = 0.20     # low threshold = catch as many people as possible
KPT_CONF = 0.30      # per-keypoint confidence to draw it
MODEL = "yolov8n-pose.pt"   # try "yolov8s-pose.pt" for better accuracy
MASK_HOLD_SECONDS = 2.0     # keep filled masks briefly when detection flickers
MASK_SMOOTHING = 0.35        # lower = steadier boxes, higher = quicker box movement

# COCO skeleton: pairs of keypoint indices to connect with lines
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
stable_masks = []    # list of {'box': np.array, 'last_seen': float}
lock = threading.Lock()

# Control state (shared with GUI)
control_state = {
    'show_black_boxes': False,
    'fill_black_boxes': False,
}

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

# ---------------- Control GUI ----------------
def create_control_window():
    """Create the separate control GUI window"""
    ctrl_window = tk.Tk()
    ctrl_window.title("Pose Visualizer Controls")
    ctrl_window.geometry("380x280")
    ctrl_window.resizable(False, False)
    
    # Style
    ctrl_window.configure(bg='#2b2b2b')
    style = ttk.Style()
    style.theme_use('clam')
    style.configure('TFrame', background='#2b2b2b')
    style.configure('TLabel', background='#2b2b2b', foreground='#ffffff', font=('Segoe UI', 10))
    style.configure('TCheckbutton', background='#2b2b2b', foreground='#ffffff', font=('Segoe UI', 10))
    style.configure('TButton', font=('Segoe UI', 10))
    
    main_frame = ttk.Frame(ctrl_window, padding="20")
    main_frame.pack(fill=tk.BOTH, expand=True)
    
    # Title
    title = ttk.Label(main_frame, text="Pose Visualizer", font=('Segoe UI', 14, 'bold'))
    title.pack(pady=(0, 20))
    
    # Status
    status_frame = ttk.Frame(main_frame)
    status_frame.pack(fill=tk.X, pady=10)
    ttk.Label(status_frame, text="Status:").pack(side=tk.LEFT)
    status_var = tk.StringVar(value="Running...")
    status_label = ttk.Label(status_frame, text="0 people", foreground='#00ff00')
    status_label.pack(side=tk.LEFT, padx=(10, 0))
    
    # Black box toggle
    bb_var = tk.BooleanVar(value=False)
    bb_checkbox = ttk.Checkbutton(
        main_frame,
        text="Show Black Box Overlays",
        variable=bb_var,
        command=lambda: control_state.update({'show_black_boxes': bb_var.get()})
    )
    bb_checkbox.pack(fill=tk.X, pady=8, padx=5, anchor='w')
    
    # Fill black box toggle
    fill_var = tk.BooleanVar(value=False)
    fill_checkbox = ttk.Checkbutton(
        main_frame,
        text="Fill in Overlay with BLACK",
        variable=fill_var,
        command=lambda: control_state.update({'fill_black_boxes': fill_var.get()})
    )
    fill_checkbox.pack(fill=tk.X, pady=8, padx=5, anchor='w')
    
    # Info
    info_text = """Overlays will cover the
bounding box of each
detected person."""
    info_label = ttk.Label(main_frame, text=info_text, font=('Segoe UI', 9), foreground='#aaaaaa')
    info_label.pack(pady=(15, 0))
    
    # Quit button
    quit_btn = ttk.Button(main_frame, text="Quit All", command=quit_all)
    quit_btn.pack(pady=20)
    
    def update_status():
        with lock:
            people_count = len(latest_people)
        status_label.config(text=f"{people_count} people detected")
        ctrl_window.after(100, update_status)
    
    update_status()
    
    return ctrl_window

def quit_all():
    """Close everything gracefully"""
    print("Shutting down...")
    camera.stop()
    root.quit()
    ctrl_window.quit()
    import sys
    sys.exit(0)

# Create control window first
ctrl_window = create_control_window()

# ---------------- Overlay ----------------
root = tk.Tk()
root.attributes('-fullscreen', True)
root.attributes('-topmost', True)
root.overrideredirect(True)
TRANSPARENT_COLOR = '#ff00ff'
root.configure(bg=TRANSPARENT_COLOR)
root.attributes('-transparentcolor', TRANSPARENT_COLOR)

screen_w = root.winfo_screenwidth()
screen_h = root.winfo_screenheight()

canvas = tk.Canvas(root, width=screen_w, height=screen_h,
                   bg=TRANSPARENT_COLOR, highlightthickness=0)
canvas.pack(fill=tk.BOTH, expand=True)

root.update_idletasks()
hwnd = ctypes.windll.user32.GetParent(root.winfo_id())
GWL_EXSTYLE = -20
style_val = ctypes.windll.user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
ctypes.windll.user32.SetWindowLongW(hwnd, GWL_EXSTYLE,
                                    style_val | 0x00080000 | 0x00000020)

def box_iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union else 0

def update_stable_masks(people):
    global stable_masks
    now = time.time()
    updated = []
    used = set()

    for _, _, raw_box in people:
        box = np.array(raw_box, dtype=float)
        best_i = None
        best_score = 0
        for i, mask in enumerate(stable_masks):
            if i in used:
                continue
            score = box_iou(mask['box'], box)
            if score > best_score:
                best_i = i
                best_score = score

        if best_i is not None and best_score > 0.20:
            old_box = stable_masks[best_i]['box']
            box = old_box + ((box - old_box) * MASK_SMOOTHING)
            used.add(best_i)

        updated.append({'box': box, 'last_seen': now})

    for i, mask in enumerate(stable_masks):
        if i not in used and now - mask['last_seen'] <= MASK_HOLD_SECONDS:
            updated.append(mask)

    stable_masks = updated
    return [mask['box'] for mask in stable_masks]

def draw_overlay():
    canvas.delete("all")
    with lock:
        people = list(latest_people)
    
    show_black_boxes = control_state.get('show_black_boxes', False)
    fill_black_boxes = control_state.get('fill_black_boxes', False)
    mask_boxes = update_stable_masks(people) if fill_black_boxes else []

    # Green border around screen
    border_width = 3
    canvas.create_rectangle(border_width, border_width, 
                           screen_w - border_width, screen_h - border_width,
                           outline='#00ff00', width=border_width)

    # status corner
    canvas.create_text(120, 20, text=f"bodies: {len(people)}",
                       fill='#00ff00', font=('Consolas', 14, 'bold'))
    
    # Indicator if black boxes are on
    if show_black_boxes:
        status_text = "[BLACK BOXES ON]"
        if fill_black_boxes:
            status_text += " [FILLED]"
        canvas.create_text(120, 50, text=status_text,
                           fill='#ffff00', font=('Consolas', 10, 'bold'))

    for kxy, kcf, box in people:
        x1, y1, x2, y2 = [int(v) for v in box]
        
        # Black box overlay (if enabled)
        if show_black_boxes:
            if not fill_black_boxes:
                # Outlined black box only
                canvas.create_rectangle(x1, y1, x2, y2, outline='black', width=2)
        else:
            # Faint bounding box (original behavior)
            canvas.create_rectangle(x1, y1, x2, y2, outline='#004400', width=1)

        # Skeleton lines
        for a, b in SKELETON:
            if kcf[a] > KPT_CONF and kcf[b] > KPT_CONF:
                canvas.create_line(int(kxy[a][0]), int(kxy[a][1]),
                                   int(kxy[b][0]), int(kxy[b][1]),
                                   fill='#00ff00', width=2)

        # Keypoint dots
        for j in range(17):
            if kcf[j] > KPT_CONF:
                x, y = int(kxy[j][0]), int(kxy[j][1])
                r = 3
                color = '#ff3333' if j < 5 else '#00ccff'   # head red, body cyan
                canvas.create_oval(x - r, y - r, x + r, y + r,
                                   fill=color, outline=color)

    if show_black_boxes and fill_black_boxes:
        for box in mask_boxes:
            x1, y1, x2, y2 = [int(v) for v in box]
            canvas.create_rectangle(x1, y1, x2, y2, fill='black', outline='black')

    root.after(33, draw_overlay)

print("Pose visualizer running. Ctrl+C to quit.")
print("Use the Control window to toggle black box overlays.")
draw_overlay()

# Run both windows
def run_windows():
    try:
        # Create a root that manages both windows
        root.after(100, lambda: None)  # Start overlay updates
        root.mainloop()
    except:
        pass
    finally:
        try:
            ctrl_window.quit()
        except:
            pass

root.mainloop()
