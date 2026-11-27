"""Interactive calibration in screen coordinates, with results in original pixels."""

import tkinter as tk

import cv2


class CalibrationWindow:
    def __init__(self, image):
        try:
            self.root = tk.Tk()
        except tk.TclError as exc:
            raise RuntimeError("Interactive calibration requires a graphical desktop.") from exc
        self.root.title("Cylinder calibration")
        self.root.resizable(False, False)
        self.height, self.width = image.shape[:2]
        scale = min(1, (self.root.winfo_screenwidth() - 48) / self.width,
                    (self.root.winfo_screenheight() - 180) / self.height)
        self.w = max(1, round(self.width * scale))
        self.h = max(1, round(self.height * scale))
        self.image = image
        self.viewport = (0, 0, self.width, self.height)
        self.title = tk.Label(self.root, font=("TkDefaultFont", 18, "bold"), anchor="w")
        self.title.pack(fill="x", padx=10, pady=(6, 0))
        self.help = tk.Label(self.root, font=("TkDefaultFont", 12), anchor="w")
        self.help.pack(fill="x", padx=10, pady=(0, 6))
        self.canvas = tk.Canvas(self.root, width=self.w, height=self.h, cursor="crosshair",
                                borderwidth=0, highlightthickness=0)
        self.canvas.pack()
        self.picture = self.canvas.create_image(0, 0, anchor="nw")
        self.refresh()
        for event in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
            self.canvas.bind(event, self.zoom)
        self.canvas.bind("<ButtonPress-1>", self.press)
        self.canvas.bind("<B1-Motion>", self.drag)
        self.canvas.bind("<ButtonRelease-1>", self.release)
        self.action = tk.StringVar(master=self.root)
        for key in ("<Return>", "<KP_Enter>", "<space>"):
            self.root.bind(key, self.confirm)
        self.root.bind("<Escape>", lambda _: self.action.set("cancel"))
        self.root.protocol("WM_DELETE_WINDOW", lambda: self.action.set("cancel"))

    def select(self, title, *, box):
        self.box = box
        self.start = self.end = None
        self.complete = False
        self.title.config(text=title)
        self.help.config(text=("Drag a box or click two opposite corners." if box
                               else "Click the centre of the tick line.")
                         + "   Wheel: zoom   Enter: confirm   Esc: cancel")
        self.canvas.delete("mark")
        self.canvas.focus_set()
        self.root.wait_variable(self.action)
        if self.action.get() == "cancel":
            raise ValueError("Calibration cancelled.")
        x, y = self.start
        if not box:
            return y
        x2, y2 = self.end
        return min(x, x2), min(y, y2), abs(x2-x)+1, abs(y2-y)+1

    def original(self, point):
        # Map the first and last displayed pixels to the endpoints of the source.
        x, y = point
        left, top, width, height = self.viewport
        return (left + round(x * (width-1) / max(1, self.w-1)),
                top + round(y * (height-1) / max(1, self.h-1)))

    def review(self, title, image):
        """Let the operator inspect prepared templates and accept or cancel publication."""
        self.image = image
        self.viewport = (0, 0, self.width, self.height)
        self.box = False
        self.start = self.end = None
        self.complete = True
        self.canvas.delete("mark")
        self.title.config(text=title)
        self.help.config(text="Wheel: zoom   Enter: save confirmed calibration   Esc: cancel")
        self.refresh()
        self.canvas.focus_set()
        self.root.wait_variable(self.action)
        if self.action.get() == "cancel":
            raise ValueError("Calibration cancelled.")

    def refresh(self):
        x, y, w, h = self.viewport
        crop = self.image[y:y+h, x:x+w]
        preview = cv2.resize(crop, (self.w, self.h), interpolation=(
            cv2.INTER_AREA if w > self.w else cv2.INTER_NEAREST))
        self.photo = tk.PhotoImage(master=self.root, format="PPM",
                                   data=cv2.imencode(".ppm", preview)[1].tobytes())
        self.canvas.itemconfigure(self.picture, image=self.photo)

    def zoom(self, event):
        x, y = self.position(event)
        _, _, w, h = self.viewport
        inward = getattr(event, "num", None) == 4 or getattr(event, "delta", 0) > 0
        factor = 1/1.5 if inward else 1.5
        scale = min(1, max(1/min(self.w, self.h), w/self.width*factor))
        w, h = max(2, round(self.width*scale)), max(2, round(self.height*scale))
        left = min(self.width-w, max(0, x-round(event.x*(w-1)/max(1,self.w-1))))
        top = min(self.height-h, max(0, y-round(event.y*(h-1)/max(1,self.h-1))))
        self.viewport = left, top, w, h
        self.refresh()
        if self.start is not None:
            self.draw()

    def screen(self, point):
        left, top, w, h = self.viewport
        return (round((point[0]-left)*(self.w-1)/max(1,w-1)),
                round((point[1]-top)*(self.h-1)/max(1,h-1)))

    def position(self, event):
        return self.original((max(0, min(event.x, self.w-1)), max(0, min(event.y, self.h-1))))

    def press(self, event):
        point = self.position(event)
        if self.start is None or self.complete or not self.box:
            self.start = point
        self.end = point
        self.complete = not self.box
        self.draw()

    def drag(self, event):
        if self.box and self.start is not None:
            self.end = self.position(event)
            self.draw()

    def release(self, event):
        if self.box and self.start is not None:
            self.drag(event)
            self.complete = self.start[0] != self.end[0] and self.start[1] != self.end[1]

    def confirm(self, _):
        if self.complete:
            self.action.set("accept")

    def draw(self):
        self.canvas.delete("mark")
        x, y = self.screen(self.start)
        if self.box and self.end != self.start:
            self.canvas.create_rectangle(x, y, *self.screen(self.end), outline="black", width=4, tags="mark")
            self.canvas.create_rectangle(x, y, *self.screen(self.end), outline="yellow", width=2, tags="mark")
        else:
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                self.canvas.create_line(x+2*dx, y+2*dy, x+6*dx, y+6*dy,
                                        fill="yellow", width=2, tags="mark")
