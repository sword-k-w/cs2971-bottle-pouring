"""Record one teleoperation episode without blocking on image writes."""

import json
from datetime import datetime
from pathlib import Path
from queue import Empty, Full, Queue
from tempfile import mkdtemp
from threading import Event, Lock, Thread
from time import monotonic_ns, time_ns

import cv2


def clock():
    return {"host_ns": time_ns(), "monotonic_ns": monotonic_ns()}


def sdk_stamp(message):
    stamp = getattr(getattr(message, "header", None), "stamp", None)
    if stamp is None or not (stamp.sec or stamp.nanosec):
        return None
    return stamp.sec * 1_000_000_000 + stamp.nanosec


class Episode:
    def __init__(self, instruction, demo):
        parent = Path(__file__).resolve().parents[1] / "data" / "episodes"
        if demo:
            parent = parent / "demo"
        parent.mkdir(parents=True, exist_ok=True)
        self.path = Path(mkdtemp(prefix=datetime.now().strftime("%Y%m%d_%H%M%S-"), dir=parent))
        self.start = clock()
        self.events = Queue()
        self.images = Queue(maxsize=48)
        self.finished = Event()
        self.lock = Lock()
        self.dropped = 0
        self.counts = {}
        self.error = None
        self.inflight = 0
        self.writer_done = False
        self.result = "recording"
        self.manifest = {"schema_version": 1, "instruction": instruction, "demo": demo,
                         "started": self.start, "result": self.result}
        self.save_manifest()
        self.thread = Thread(target=self.write, daemon=True)
        self.thread.start()

    def save_manifest(self):
        temporary = self.path / ".manifest.tmp"
        temporary.write_text(json.dumps(self.manifest, ensure_ascii=False, indent=2))
        temporary.replace(self.path / "manifest.json")

    def add(self, stream, item):
        with self.lock:
            if self.result == "recording" and self.error is None:
                self.events.put((stream, item))

    def image(self, camera, frame, jpeg, captured):
        with self.lock:
            if self.result != "recording" or self.error or captured["monotonic_ns"] < self.start["monotonic_ns"]:
                return
            try:
                self.images.put_nowait((camera, frame, jpeg, captured))
            except Full:
                self.dropped += 1

    def begin_action(self):
        with self.lock:
            self.inflight += 1

    def end_action(self, action):
        with self.lock:
            self.events.put(("actions", action))
            self.inflight -= 1

    def finish(self, result):
        with self.lock:
            self.result = result
            self.manifest.update(result=result, ended=clock())
            self.finished.set()
            if self.writer_done:
                self.persist_manifest()

    def persist_manifest(self):
        self.manifest.update(counts=self.counts, dropped_images=self.dropped, write_error=self.error)
        try:
            self.save_manifest()
        except OSError as exc:
            self.error = str(exc)

    def state(self):
        with self.lock:
            return {"directory": str(self.path), "result": self.result, "finished": not self.thread.is_alive(),
                    "error": self.error, "dropped": self.dropped}

    def write(self):
        handles = {}
        try:
            while True:
                try:
                    stream, row = self.events.get_nowait()
                except Empty:
                    try:
                        name, frame, jpeg, row = self.images.get(timeout=.1)
                    except Empty:
                        with self.lock:
                            if (self.finished.is_set() and not self.inflight
                                    and self.events.empty() and self.images.empty()):
                                break
                        continue
                    directory = self.path / name
                    directory.mkdir(exist_ok=True)
                    suffix = ".jpg" if jpeg is not None else ".png"
                    image = directory / (str(row["monotonic_ns"]) + suffix)
                    if jpeg is not None:
                        image.write_bytes(jpeg)
                    elif not cv2.imwrite(str(image), frame):
                        raise OSError(f"无法保存 {name} 帧")
                    row = {**row, "camera": name, "file": str(image.relative_to(self.path))}
                    stream = "frames"
                    self.counts[name] = self.counts.get(name, 0) + 1
                if stream not in handles:
                    handles[stream] = (self.path / (stream + ".jsonl")).open("w", buffering=1)
                handles[stream].write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                self.counts[stream] = self.counts.get(stream, 0) + 1
        except (OSError, ValueError, cv2.error) as exc:
            with self.lock:
                self.error = str(exc)
        finally:
            for handle in handles.values():
                handle.close()
            with self.lock:
                self.persist_manifest()
                self.writer_done = True
