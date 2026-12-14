"""量子一号 Pro 相机实时预览。按 Q 或 Esc 退出。"""

import argparse
from threading import Event, Thread
from time import monotonic

from common import connect_robot, decode_image


MAIN_CAMERAS = (
    ("Head RGB", "head_camera", "get_rgb_image"),
    ("Head depth", "head_camera", "get_depth_image"),
    ("Left wrist", "left_arm_camera", "get_raw_image"),
    ("Right wrist", "right_arm_camera", "get_raw_image"),
)
EXTRA_CAMERAS = (
    ("Head left eye", "head_camera", "get_left_eye_image"),
    ("Head right eye", "head_camera", "get_right_eye_image"),
    ("Left elbow", "left_arm_camera", "get_elbow_image"),
    ("Right elbow", "right_arm_camera", "get_elbow_image"),
)
WIDTH, HEIGHT = 380, 245
RPC_TIMEOUT = 1.0


def poll_camera(robot, source, latest, stop):
    label, camera, method = source
    read = getattr(getattr(robot, camera, None), method, None)
    if read is None:
        latest[label] = (None, "Unavailable in this SDK", 0)
        return

    last_error = None
    while not stop.is_set():
        try:
            message = read(timeout=RPC_TIMEOUT)
            frame = decode_image(message) if message and message.data else None
            if frame is None:
                latest[label] = (None, "No image", 0)
                stop.wait(0.5)
                continue
            latest[label] = (frame, "Live", monotonic())
            last_error = None
            stop.wait(0.15)
        except Exception as error:
            latest[label] = (None, "Read failed; retrying", 0)
            if type(error) is not last_error:
                print(f"[{label}] {error}", flush=True)
                last_error = type(error)
            stop.wait(1.0)


def render_tile(label, sample):
    import cv2
    import numpy as np

    frame, status, received = sample
    tile = np.full((HEIGHT, WIDTH, 3), (30, 30, 30), dtype=np.uint8)
    if frame is not None and monotonic() - received > 2.0:
        frame, status = None, "Waiting for a fresh frame"

    if frame is not None:
        if label == "Head depth":
            # Use a fixed display scale to avoid brightness changes between frames.
            # Display raw values only; this preview does not measure distance.
            if frame.ndim == 2:
                scaled = np.clip(frame.astype(np.float32) * (255.0 / 2000), 0, 255)
                colors = cv2.applyColorMap(255 - scaled.astype(np.uint8), cv2.COLORMAP_TURBO)
                colors[frame == 0] = 0
                frame = colors
                status = "Live (depth colorized)"
            else:
                frame, status = None, "Unexpected depth format"
        if frame is not None:
            height, width = frame.shape[:2]
            scale = min(WIDTH / width, (HEIGHT - 34) / height)
            image = cv2.resize(frame, (max(1, int(width * scale)), max(1, int(height * scale))))
            height, width = image.shape[:2]
            x, y = (WIDTH - width) // 2, 34 + (HEIGHT - 34 - height) // 2
            tile[y : y + height, x : x + width] = image

    cv2.putText(tile, f"{label}  |  {status}", (10, 22), cv2.FONT_HERSHEY_SIMPLEX,
                0.48, (225, 225, 225), 1, cv2.LINE_AA)
    return tile


def show_cameras(robot, sources):
    import cv2

    window = "Quanta X1 Pro Live Cameras - Q / Esc to exit"
    stop = Event()
    latest = {label: (None, "Waiting for image", 0) for label, _, _ in sources}
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    workers = [Thread(target=poll_camera, args=(robot, source, latest, stop), daemon=True)
               for source in sources]
    try:
        for worker in workers:
            worker.start()
        while True:
            tiles = [render_tile(label, latest[label]) for label, _, _ in sources]
            rows = [cv2.hconcat(tiles[i : i + 2]) for i in range(0, len(tiles), 2)]
            cv2.imshow(window, cv2.vconcat(rows))
            if cv2.waitKey(80) & 0xFF in (ord("q"), ord("Q"), 27):
                break
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        stop.set()
        cv2.destroyAllWindows()
        for worker in workers:
            if worker.is_alive():
                worker.join(timeout=RPC_TIMEOUT + 0.5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", default="192.168.10.1:50051", help="机器人 SDK 地址")
    parser.add_argument("--all", action="store_true", help="同时尝试头部双目和左右肘部相机")
    args = parser.parse_args()
    try:
        robot = connect_robot(args.server)
        show_cameras(robot, MAIN_CAMERAS + EXTRA_CAMERAS if args.all else MAIN_CAMERAS)
    except KeyboardInterrupt:
        return
    except Exception as error:
        parser.exit(1, f"无法启动相机预览 ({args.server}): {error}\n")


if __name__ == "__main__":
    main()
