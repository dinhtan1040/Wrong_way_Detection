import json
import os
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path
import tkinter as tk
from tkinter import filedialog
import torch
import cv2
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
DETECT_SCRIPT = BASE_DIR / "06_detect_wrong_way.py"
WEIGHTS_PATH = BASE_DIR / "weights" / "Visdrone_Finetuned.pt"
WEIGHTS_URL = "https://github.com/dinhtan1040/Wrong_way_detection/releases/download/V1.0/Visdrone_Finetuned.pt"

def get_device():
    if torch.cuda.is_available():
        print(f"Đang dùng GPU: {torch.cuda.get_device_name(0)}")
        return "0"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        print("Đang dùng GPU: Apple MPS")
        return "mps"
    print("Không có GPU khả dụng, chuyển sang chạy CPU.")
    return "cpu"
    
def ensure_weights():
    WEIGHTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    if WEIGHTS_PATH.exists() and WEIGHTS_PATH.stat().st_size > 10_000_000:
        return
    if WEIGHTS_PATH.exists():
        WEIGHTS_PATH.unlink()
    print("Đang tải trọng số mô hình từ GitHub Release (chỉ tải 1 lần đầu)...")
    urllib.request.urlretrieve(WEIGHTS_URL, str(WEIGHTS_PATH))
    print("Tải trọng số hoàn tất!")


def pick_video_file():
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    path = filedialog.askopenfilename(
        title="Chọn video giao thông cần kiểm tra",
        filetypes=[("Video files", "*.mp4 *.avi *.mov *.mkv"), ("All files", "*.*")],
    )
    root.destroy()
    return path


def draw_lanes_interactive(video_path, max_side=700):
    cap = cv2.VideoCapture(video_path)
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        raise RuntimeError(f"Không đọc được video: {video_path}")

    H, W = frame.shape[:2]
    scale = min(1.0, max_side / max(H, W))
    base = cv2.resize(frame, None, fx=scale, fy=scale) if scale < 1 else frame.copy()

    lanes = []
    state = {"mode": "poly", "poly": [], "poly_done": None, "dir": []}

    def on_mouse(event, x, y, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        ox, oy = int(x / scale), int(y / scale)
        if state["mode"] == "poly":
            state["poly"].append([ox, oy])
        else:
            state["dir"].append([ox, oy])
            if len(state["dir"]) == 2:
                (x0, y0), (x1, y1) = state["dir"]
                lanes.append({
                    "name": f"lane{len(lanes) + 1}",
                    "polygon": state["poly_done"],
                    "direction": [x1 - x0, y1 - y0],
                })
                state.update(mode="poly", poly=[], poly_done=None, dir=[])

    def s(pt):
        return int(pt[0] * scale), int(pt[1] * scale)

    def render():
        img = base.copy()
        for l in lanes:
            pts = np.array([s(p) for p in l["polygon"]], np.int32)
            cv2.polylines(img, [pts], True, (0, 255, 0), 2)
            c = pts.mean(0).astype(int)
            d = np.array(l["direction"], float)
            d = d / (np.linalg.norm(d) + 1e-9) * 80
            cv2.arrowedLine(img, tuple(c), (int(c[0] + d[0]), int(c[1] + d[1])), (0, 255, 255), 3, tipLength=0.3)
            cv2.putText(img, l["name"], tuple(c), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        pts = [s(p) for p in state["poly"]]
        if pts:
            cv2.polylines(img, [np.array(pts, np.int32)], state["mode"] == "dir", (0, 200, 255), 2)
            for p in pts:
                cv2.circle(img, p, 4, (0, 0, 255), -1)
        for p in state["dir"]:
            cv2.circle(img, s(p), 6, (255, 0, 0), -1)

        msg = (
            "Click bao quanh lan -> Enter chot | 's': Chay | 'z': Undo"
            if state["mode"] == "poly"
            else "Click 2 diem theo CHIEU DI DUNG (A -> B)"
        )
        cv2.putText(img, msg, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3)
        cv2.putText(img, msg, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        return img

    win = "Ve lan duong (Enter=Chot da giac, s=Chay phat hien, z=Undo, q=Huy)"
    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_mouse)

    confirmed = False
    while True:
        cv2.imshow(win, render())
        k = cv2.waitKey(30) & 0xFF
        if k == 13 and state["mode"] == "poly" and len(state["poly"]) >= 3:
            state["poly_done"], state["mode"] = state["poly"][:], "dir"
        elif k == ord("z"):
            if state["mode"] == "dir" and state["dir"]:
                state["dir"].pop()
            elif state["mode"] == "dir":
                state["mode"] = "poly"
            elif state["poly"]:
                state["poly"].pop()
            elif lanes:
                lanes.pop()
        elif k == ord("s") and len(lanes) > 0:
            confirmed = True
            break
        elif k in (ord("q"), 27):
            break

    cv2.destroyAllWindows()
    if not confirmed:
        return None
    return {"frame_size": [W, H], "lanes": lanes, "params": {}}


def main():
    ensure_weights()
    video_path = pick_video_file()
    if not video_path:
        print("Đã hủy chọn video.")
        return

    cfg = draw_lanes_interactive(video_path)
    if not cfg:
        print("Chưa lưu làn đường nào, dừng chương trình.")
        return

    out_dir = BASE_DIR / "outputs" / Path(video_path).stem
    out_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False, encoding="utf-8") as tmp_cfg:
        json.dump(cfg, tmp_cfg, indent=2)
        cfg_path = tmp_cfg.name

    device = get_device()
    try:
        print(f"Đang xử lý nhận diện trên {len(cfg['lanes'])} làn đường...")
        env = {**os.environ, "PYTHONUTF8": "1"}
        cmd = [
            sys.executable, str(DETECT_SCRIPT),
            "--video", video_path,
            "--config", cfg_path,
            "--weights", str(WEIGHTS_PATH),
            "--out", str(out_dir),
            "--no-person",
            "--conf", "0.4",
            "--new-conf", "0.32",
            "--dup-iomin", "0.7",
            "--max-box-frac", "0.30",
            "--coast-s", "0.2",
            "--coast-static-s", "0.5",
            "--min-viol-s", "0.5",
            "--no-show",
            "--device", device,
        ]
        subprocess.run(cmd, cwd=str(BASE_DIR), env=env, check=True)
    finally:
        if os.path.exists(cfg_path):
            os.remove(cfg_path)

    print(f"Hoàn tất! Kết quả được lưu tại: {out_dir}")
    if sys.platform == "win32":
        os.startfile(str(out_dir))


if __name__ == "__main__":
    main()
