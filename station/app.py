import argparse
import math
import threading
import time
import tkinter as tk
from tkinter import filedialog, font, ttk

import cv2 as cv
import numpy as np

try:
    from station_core import Station, Refusal, demo_before as sample_first, demo_after as sample_last
except Exception:
    Station = None
    Refusal = ValueError


PAPER = "#EFF3F4"
WHITE = "#FFFFFF"
INK = "#122C38"
DIM = "#49626F"
LINE = "#CAD8DD"
TEAL = "#00685F"
PALE = "#DBF2ED"
AMBER = "#80400A"
VIEW = "#112530"
LIMIT = 45
CASES = ("row match","row change","row swap","complete", "duplicate", "wrong slot", "uncover all", "row duplicate", "row partial", "ambiguous")
CASE_NAMES = ("A   /   Original row", "B   /   Replaced label", "C   /   Swapped cards",
              "One slot: complete kit", "One slot: duplicate label", "One slot: wrong reveal", "One slot: all uncovered",
              "Whole row: duplicate", "Whole row: partial reveal", "One slot: difficult writing")
SOURCES = ("Simulation", "Camera", "Photos")

def demo_before(case):
    if case=="row change":return sample_first("row duplicate")
    if case=="row swap":
        frame,ids=sample_first("row match")
        left,right=frame[:,414:558].copy(),frame[:,570:714].copy()
        frame[:249,414:558]=right[:249]
        frame[:249,570:714]=left[:249]
        return frame,ids
    return sample_first(case)

def demo_after(case,slot):
    return sample_last("row match" if case in ("row change","row swap") else case,slot)

def side_by_side(first,second):
    stack=[]
    for name,f in (("01   FIRST VIEW",first),("02   FINAL VIEW",second)):
        strip=np.full((349,816,3),(48,37,17),dtype='u1')
        cv.putText(strip,name,(8,33),cv.FONT_HERSHEY_SIMPLEX,.83,(224,240,216),2,cv.LINE_AA)
        strip[49:]=f
        stack.append(strip)
    return np.vstack(stack)


def require_frame(frame):
    if (not isinstance(frame, np.ndarray) or frame.dtype != np.uint8 or
            frame.ndim != 3 or frame.shape[2] != 3 or min(frame.shape[:2]) < 1):
        raise Refusal("No readable image. Check the carrier by hand.")
    return frame


class Live:
    def __init__(self, index):
        self.index = index
        self.stop = threading.Event()
        self.latest = None
        self.error = None
        self.opened = time.monotonic()
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        cap = None
        try:
            cap = cv.VideoCapture(self.index)
            if not cap.isOpened():
                self.error = "Camera unavailable. Check the connection and permissions."
                return
            cap.set(cv.CAP_PROP_BUFFERSIZE, 1)
            cap.set(cv.CAP_PROP_FRAME_WIDTH,1280)
            cap.set(cv.CAP_PROP_FRAME_HEIGHT,720)
            serial = 0
            while not self.stop.is_set():
                started = time.monotonic()
                ok, frame = cap.read()
                if not ok or frame is None:
                    self.error = "Lost the camera image. Check the kit by hand."
                    break
                serial += 1
                if serial > 3 and not self.stop.is_set():
                    self.latest = (serial, started, frame)
        except Exception:
            self.error = "The camera stopped. Check the kit by hand."
        finally:
            if cap is not None:
                cap.release()

    def close(self):
        self.stop.set()
        self.latest = None


class App:
    def __init__(self, root, camera=0, device=None, pilot=False):
        self.root = root
        self.font = font.nametofont("TkDefaultFont", root=root).actual("family")
        self.index = camera
        self.device = device
        self.pilot = pilot
        self.feed = self.pending = self.machine = self.photo = None
        self.frame = self.first = None
        self.source = 0
        self.phase = "setup"
        self.after_id = None
        root.title("KitCheck  |  Label review")
        root.configure(bg=PAPER)
        root.geometry("1080x680")
        root.minsize(864, 576)
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.bind("<Escape>", self.escape)
        root.report_callback_exception = self.callback_error
        self.ids = tk.StringVar()
        self._layout()
        self.new()
        self.tick()

    def _layout(self):
        family = self.font
        def label(parent, text="", size=10, color=INK, bold=False, **kw):
            return tk.Label(parent, text=text, font=(family, size, "bold" if bold else "normal"),
                            fg=color, bg=parent["bg"], anchor="w", justify="left", **kw)

        def button(parent, text, command, full=False):
            return tk.Button(parent, text=text, command=command, relief="flat", bd=0,
                             highlightthickness=2, highlightcolor="#DD8B12",
                             highlightbackground=parent["bg"], cursor="hand2",
                             font=(family, 11 if full else 10, "bold"),
                             bg=TEAL if full else PAPER, fg=WHITE if full else INK,
                             activebackground="#004B47" if full else LINE,
                             activeforeground=WHITE if full else INK,
                             disabledforeground="#6A7B83", pady=10 if full else 6)

        head = tk.Frame(self.root, bg=INK, padx=24, pady=13)
        head.pack(fill="x")
        mark = tk.Canvas(head, height=32, width=32, bg=INK, highlightthickness=0)
        mark.pack(side="left", padx=(0, 12))
        for i in range(4):
            x, y = 2 + (i % 2) * 16, 2 + (i // 2) * 16
            mark.create_rectangle(x, y, x+12, y+12, fill="#70D5BE" if i==2 else WHITE, width=0)
        label(head, "KitCheck", 17, WHITE, True).pack(side="left")
        label(head, "  /  Label review", 11, "#B9D0DA").pack(side="left")
        label(head, ("DX-RT candidate" if self.device else "CPU") + "    /    Offline    /    No images saved", 10, "#CDDFE6", True).pack(side="right")
        foot = tk.Frame(self.root, bg=PAPER, padx=22, pady=12)
        foot.pack(side="bottom", fill="x")
        label(foot, "Advisory only. Always verify labels and contents by hand.", 10, DIM, True).pack(side="left")
        label(foot, "Esc  /  End session", 10, DIM).pack(side="right")
        body = tk.Frame(self.root, bg=PAPER)
        body.pack(expand=True, fill="both", padx=20, pady=(18, 0))
        body.columnconfigure(0, weight=1)
        body.rowconfigure(0, weight=1)
        left = tk.Frame(body, bg=WHITE)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 16))
        viewhead = tk.Frame(left, bg=WHITE, padx=16, pady=13)
        viewhead.pack(fill="x")
        self.source_text = label(viewhead, size=10, bold=True)
        self.source_text.pack(side="left")
        self.clock = label(viewhead, size=11, color=AMBER, bold=True)
        self.clock.pack(side="right")
        self.view = tk.Canvas(left, bg=VIEW, highlightthickness=0, width=1, height=1)
        self.view.pack(fill="both", expand=True)
        self.view.bind("<Configure>", lambda _: self.paint())
        positions = tk.Frame(left, bg=WHITE)
        positions.pack(fill="x", padx=12, pady=(12, 2))
        self.slots = []
        for j in range(4):
            positions.columnconfigure(j, weight=1, uniform="slot")
            item = label(positions, "Slot " + str(j+1), 11, DIM, True, pady=9)
            item.configure(anchor="center")
            item.grid(row=0, column=j, sticky="ew", padx=3)
            self.slots.append(item)
        self.caption = label(left, size=10, color=DIM)
        self.caption.pack(pady=(6, 13), padx=12)

        panel = tk.Frame(body, bg=WHITE, width=358)
        panel.grid(row=0, column=1, sticky="ns")
        panel.pack_propagate(False)
        self.primary = button(panel, "", self.press, True)
        self.secondary = button(panel, "", self.cancel)
        self.secondary.pack(side="bottom", fill="x", padx=18, pady=(3, 13))
        self.primary.pack(side="bottom", fill="x", padx=18)
        self.tabs = []
        tabs = tk.Frame(panel, bg=WHITE)
        tabs.pack(fill="x", padx=17, pady=(15, 12))
        for j, name in enumerate(SOURCES):
            tabs.columnconfigure(j, weight=1, uniform="tab")
            tab = button(tabs, name, lambda i=j: self.choose(i))
            tab.grid(row=0, column=j, sticky="ew")
            self.tabs.append(tab)
        self.stage = label(panel, size=10, color=TEAL, bold=True)
        self.stage.pack(fill="x", padx=20)
        self.heading = label(panel, size=17, bold=True, wraplength=315)
        self.heading.pack(fill="x", padx=20, pady=(4, 6))
        self.note = label(panel, size=11, color=DIM, wraplength=313)
        self.note.pack(fill="x", padx=20)
        self.case_box = tk.Frame(panel, bg=WHITE)
        label(self.case_box, "Example", 10, DIM, True).pack(fill="x")
        self.case = ttk.Combobox(self.case_box, values=CASE_NAMES, state="readonly",
                                 font=(family, 11), height=7)
        self.case.current(0)
        self.case.pack(fill="x", ipady=4, pady=(3, 0))
        self.case.bind("<<ComboboxSelected>>", lambda _: self.new())
        self.mode_box = tk.Frame(panel, bg=WHITE)
        label(self.mode_box, "Choose before the first view", 10, DIM, True).pack(fill="x")
        self.mode = ttk.Combobox(self.mode_box, values=("One slot", "Whole row", "Already visible"), state="readonly",
                                 font=(family, 11), height=3)
        self.mode.current(0)
        self.mode.pack(fill="x", ipady=4, pady=(3, 0))
        self.roster_box = tk.Frame(panel, bg=WHITE)
        label(self.roster_box, "Expected IDs  /  four different digits", 10, DIM, True).pack(fill="x")
        self.entry = tk.Entry(self.roster_box, textvariable=self.ids, font=(family, 18, "bold"),
                              justify="center", relief="flat", fg=INK, bg=PAPER, readonlybackground=PAPER,
                              highlightthickness=1, highlightbackground=LINE, highlightcolor=TEAL)
        self.entry.pack(fill="x", ipady=6, pady=(3, 0))

    def paint(self, frame=None):
        if frame is not None:
            self.frame = require_frame(frame)
        self.view.delete("all")
        self.photo = None
        w, h = self.view.winfo_width(), self.view.winfo_height()
        if min(w,h) < 4:
            return
        if self.frame is None:
            message = "Camera off" if self.source == 1 else "No image"
            if self.feed:
                message = "Opening camera..."
            self.view.create_text(w//2, h//2, text=message, fill="#B6CCD5", font=(self.font, 14, "bold"))
            return
        fh, fw = self.frame.shape[:2]
        scale = min(w/fw, h/fh)
        target = (max(1, int(fw*scale)), max(1, int(fh*scale)))
        thumb = cv.resize(self.frame, target, interpolation=cv.INTER_AREA if scale<1 else cv.INTER_LINEAR)
        ok, ppm = cv.imencode(".ppm", thumb)
        if not ok:
            raise Refusal("Could not display this image.")
        self.photo = tk.PhotoImage(master=self.root, data=ppm.tobytes(), format="PPM")
        self.view.create_image(w//2, h//2, image=self.photo)

    def stop_feed(self):
        if self.feed:
            self.feed.close()
        self.feed = self.pending = None
        self.serial = 0

    def release(self):
        self.stop_feed()
        self.first = None
        self.deadline = None
        if self.machine is not None:
            try:
                self.machine.reset()
            except Exception:
                self.machine = None
                return False
        return True

    def choose(self, source):
        if self.phase != "setup" or self.pending:
            return
        if source != self.source:
            self.source = source
            self.new()

    def new(self):
        self.phase = "setup"
        self.score = None
        self.refused = self.suggested = False
        self.unexpected = None
        self.frame = None
        self.slot = None
        self.ids.set("")
        self.clock.configure(text="")
        self.case_box.pack_forget()
        self.mode_box.pack_forget()
        self.roster_box.pack_forget()
        self.source_text.configure(text=("SIMULATION  /  Not live", "CAMERA  /  Off", "PHOTO REHEARSAL  /  Not live")[self.source],
                                   fg=AMBER if self.source != 1 else DIM)
        self.caption.configure(text="Positions are counted from the left.")
        for item in self.slots:
            item.configure(bg=PAPER, fg=DIM)
        self.paint()
        self.stage.configure(text="01   /   PREPARE", fg=TEAL)
        self.heading.configure(text="Check the list", fg=INK)
        self.note.configure(text=(
            "Try A, B and C. All three end with the same picture. What changed between views?",
            "Enter the job card digits. Turn on the camera only when the kit is ready.",
            "Use two photos of the full strip. Files cannot prove when the images were taken."
        )[self.source])
        if self.source == 0:
            self.case_box.pack(fill="x", padx=20, pady=(11, 0))
        else:
            self.mode_box.pack(fill="x", padx=20, pady=(11, 0))
        self.roster_box.pack(fill="x", padx=20, pady=(12, 0))
        if not self.release():
            self.manual("The reader could not reset. Check manually.")
            return
        try:
            if Station is None:
                raise Refusal("Reader unavailable. Check the local installation.")
            if self.machine is None:
                if self.device:
                    from board import checked_station
                    self.machine = checked_station(self.device)
                else:
                    self.machine = Station()
            if self.source == 0:
                self.example = CASES[self.case.current()]
                frame, ids = demo_before(self.example)
                self.ids.set(ids)
                self.paint(frame)
            self.controls()
        except Exception as exc:
            self.failed(exc)

    def controls(self):
        editable = self.phase == "setup" and not self.pending
        for i, tab in enumerate(self.tabs):
            tab.configure(state="normal" if editable else "disabled",
                          bg=PALE if i==self.source else PAPER,
                          fg=TEAL if i==self.source else DIM,
                          disabledforeground=TEAL if i==self.source else DIM)
        self.entry.configure(state="normal" if editable and self.source else "readonly")
        self.case.configure(state="readonly" if editable else "disabled")
        self.mode.configure(state="readonly" if editable else "disabled")
        if self.phase == "done":
            self.primary.configure(text="New session", state="normal")
            self.secondary.configure(text="Close station", state="normal")
            return
        if self.phase == "setup":
            text = ("Read first view", "Capture first view" if self.feed else "Turn camera on",
                    "Choose first photo")[self.source]
        else:
            text = ("Show second view", "Capture second view", "Choose second photo")[self.source]
        waiting = bool(self.pending or (self.feed and not self.serial))
        self.primary.configure(text="Capturing..." if self.pending else text,
                               state="disabled" if waiting else "normal")
        self.secondary.configure(text="End and check manually", state="normal")

    def press(self):
        try:
            if self.phase == "done":
                self.new()
                return
            if self.pending:
                return
            self.check_time()
            ids = self.ids.get()
            if not (ids.isascii() and ids.isdigit() and len(ids)==len(set(ids))==4):
                raise Refusal("The list needs four different digits from 0 to 9.")
            if self.source == 1:
                if not self.feed:
                    self.feed = Live(self.index)
                    self.source_text.configure(text="CAMERA  /  Starting")
                    self.note.configure(text="Keep all four labels in view. Hold the carrier still, with the left edge on the left.")
                    self.paint()
                elif self.serial:
                    self.pending = (self.serial+3, time.monotonic(), ids)
                self.controls()
                return
            if self.source == 2:
                phase = self.phase
                path = filedialog.askopenfilename(parent=self.root, title="Choose a full four-label strip",
                                                  filetypes=[("Photographs", "*.jpg *.jpeg *.png *.bmp")])
                if self.phase != phase:
                    return
                self.check_time()
                if not path:
                    raise Refusal("No photo selected. The session has ended.")
                frame = cv.imread(path, cv.IMREAD_COLOR)
            else:
                frame = self.frame if self.phase == "setup" else demo_after(self.example, self.slot)
            self.consume(frame, ids)
        except Exception as exc:
            self.failed(exc)

    def consume(self, frame, ids):
        if self.phase not in ("setup", "second"):
            return
        self.check_time()
        require_frame(frame)
        self.paint(frame)
        if self.phase == "setup":
            if self.source and self.mode.current()==2:
                suggested, score = self.machine.visible(frame, ids)
                self.score = float(score)
                self.end(bool(suggested), "There is not enough evidence for a label match.")
                return
            self.first = frame.copy()
            self.frozen_ids = ids
            self.whole = self.example.startswith("row") if not self.source else self.mode.current()==1
            slot = self.machine.start(frame, ids, whole=self.whole)
            if isinstance(slot, bool) or not isinstance(slot, (int, np.integer)) or slot not in ((0,) if self.whole else (1,2,3,4)):
                raise Refusal("The requested position was not readable.")
            self.slot = int(slot)
            self.phase = "second"
            self.deadline = time.monotonic()+LIMIT
            self.stage.configure(text="02   /   ONE MORE VIEW")
            self.clock.configure(text="45 s left")
            self.heading.configure(text="Uncover all four" if self.whole else f"Uncover slot {self.slot}")
            self.note.configure(text="Lift the common cover. Keep all four trays in place and show the whole row again." if self.whole else
                                "Count from the left. Keep all four trays in place. Uncover only the marked slot, then show the entire strip again.")
            self.caption.configure(text="All four labels should be clear." if self.whole else f"Only slot {self.slot} should be uncovered.")
            for i in range(4) if self.whole else [self.slot-1]:
                self.slots[i].configure(bg=TEAL, fg=WHITE)
            self.controls()
        elif self.phase == "second":
            if ids != self.frozen_ids or np.array_equal(frame, self.first):
                raise Refusal("The list changed or the same image was used twice.")
            if self.source==0:
                self.paint(side_by_side(self.first,frame))
            suggested, score = self.machine.finish(frame, ids)
            self.check_time()
            if not isinstance(suggested, (bool, np.bool_)) or not 0 <= float(score) <= 1:
                raise Refusal("The reader could not verify this view.")
            self.score = float(score)
            self.end(bool(suggested), "There is not enough evidence for a label match.")

    def check_time(self):
        if self.phase == "second" and time.monotonic() >= self.deadline:
            raise Refusal("The 45 seconds expired. Start over with the full kit.")

    def tick(self):
        try:
            self.check_time()
            now = time.monotonic()
            if self.phase == "second":
                self.clock.configure(text=f"{math.ceil(self.deadline-now)} s left")
            if self.feed:
                live = self.feed.latest
                if self.feed.error:
                    raise Refusal(self.feed.error)
                if live is None and now-self.feed.opened > 7:
                    raise Refusal("No camera image arrived.")
                if self.pending and now-self.pending[1] > 4:
                    raise Refusal("No fresh camera image arrived.")
                if live is not None:
                    serial, started, frame = live
                    if now-started > 2:
                        raise Refusal("The camera image is stale.")
                    if self.serial != serial:
                        first = self.serial == 0
                        self.serial = serial
                        if first:
                            self.source_text.configure(text="CAMERA  /  Live", fg=TEAL)
                            self.controls()
                        if self.pending and serial >= self.pending[0] and started > self.pending[1]:
                            ids = self.pending[2]
                            self.pending = None
                            self.consume(frame, ids)
                        else:
                            self.paint(frame)
        except Exception as exc:
            self.failed(exc)
        self.after_id = self.root.after(65, self.tick)

    def callback_error(self, _kind, exc, _tb):
        self.failed(exc)

    def failed(self, exc):
        if not isinstance(exc, Refusal):
            self.unexpected = type(exc).__name__
        self.manual(str(exc) if isinstance(exc, Refusal) else "Reader unavailable. Use a manual check.")

    def manual(self, reason):
        self.refused = True
        self.end(False, reason)

    def end(self, suggested, reason):
        self.phase = "done"
        if not self.release():
            suggested = False
            self.refused = True
            self.unexpected = "reset failure"
            reason = "The reader could not reset. Check manually."
        self.suggested = suggested
        if self.pilot and self.source and not self.refused and self.score is not None:
            print(f"Pilot | {SOURCES[self.source]} | {self.mode.get()} | model score {self.score!r}",flush=True)
        elif self.pilot and self.source:
            print(f"Pilot | {SOURCES[self.source]} | {self.mode.get()} | REJECT",flush=True)
        if self.source == 1:
            self.source_text.configure(text="CAMERA  /  Off", fg=DIM)
            self.frame = None
            self.paint()
        self.clock.configure(text="")
        self.stage.configure(text="03   /   SESSION CLOSED", fg=DIM)
        self.heading.configure(text="Possible label match" if suggested else "Manual check",
                               fg=TEAL if suggested else AMBER)
        self.note.configure(text=("The labels appear consistent with the list. This does not verify the contents."
                                  if suggested else reason[:160]))
        self.caption.configure(text="Check the labels and contents by hand.")
        self.case_box.pack_forget()
        self.mode_box.pack_forget()
        self.controls()

    def cancel(self):
        if self.phase == "done":
            self.close()
        else:
            self.manual("The session was stopped. Check the full kit by hand.")

    def escape(self, _event):
        if self.phase != "done":
            self.cancel()

    def close(self):
        if self.after_id is not None:
            self.root.after_cancel(self.after_id)
        self.release()
        self.root.destroy()


def smoke(app):
    root = app.root
    root.update()
    for i, name in enumerate(CASES):
        app.case.current(i)
        app.new()
        root.update()
        if app.phase != "setup":
            raise RuntimeError(app.note["text"])
        app.primary.invoke()
        root.update()
        if app.phase != "second" or app.slot not in ((0,) if name.startswith("row") else (1,2,3,4)):
            raise RuntimeError(f"{name}: {app.note['text']}")
        prompt = app.slot
        app.primary.invoke()
        root.update()
        if app.phase != "done" or app.first is not None or app.feed:
            raise RuntimeError("Session did not close")
        print(f"{name} | requested {prompt or 'whole row'} |", app.heading["text"], "|", app.note["text"], flush=True)
        if app.unexpected:
            raise RuntimeError(f"Unexpected reader error: {app.unexpected}")
        if name in ("wrong slot", "uncover all", "row partial","row change","row swap") and not app.refused:
            raise RuntimeError(f"{name} must be refused.")
        if name not in ("complete","row match") and app.suggested:
            raise RuntimeError(f"Unsafe suggestion in simulated {name}")
        if name in ("complete","row match") and not app.suggested:
            raise RuntimeError("Known development control not recognized")
    for name in ("row change","row swap"):
        assert np.array_equal(demo_after("row match",0),demo_after(name,0))
        assert not np.array_equal(demo_before("row match")[0],demo_before(name)[0])
    app.case.current(0)
    app.new()
    app.primary.invoke()
    if app.phase != "second":
        raise RuntimeError("Could not start timeout exercise")
    app.deadline = time.monotonic()-1
    app.primary.invoke()
    root.update()
    if app.phase != "done" or not app.refused or app.suggested:
        raise RuntimeError("Expired session was not refused")
    app.new()
    app.primary.invoke()
    if app.phase != "second":
        raise RuntimeError("Could not start repeated-frame exercise")
    try:
        app.consume(app.first.copy(), app.ids.get())
    except Refusal as exc:
        app.failed(exc)
    if app.phase != "done" or not app.refused or app.suggested:
        raise RuntimeError("The repeated frame was not refused")
    print("Timeout and repeated frame: manual check. Simulated UI smoke complete.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="run simulated examples and exit")
    parser.add_argument("--camera", type=int, default=0, help="local camera index")
    parser.add_argument("--dxnn", help="local compiled model; requires DX-RT and parity, no automatic CPU fallback")
    parser.add_argument("--pilot",action="store_true",help="print score or REJECT for camera/photo trials; no images or IDs")
    args = parser.parse_args()
    root = tk.Tk()
    app = App(root, args.camera, args.dxnn, args.pilot)
    if args.smoke:
        try:
            smoke(app)
        finally:
            app.close()
    else:
        root.mainloop()


if __name__ == "__main__":
    main()
