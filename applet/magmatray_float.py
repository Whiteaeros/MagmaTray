#!/usr/bin/python3
"""
magmatray_float.py — Frameless, transparent, always-on-top, click-through
floating lava lamp window for Cinnamon X11.

Reads live RGBA frames from $XDG_RUNTIME_DIR/magmatray/ (written by
magmatray@whiteaeros applet) so all 3 modes (Classic, Fluid SPH, Excessive GPU CFD)
stay 100% in sync with the taskbar lamp.

Default mode: pure click-through ghost (empty X11 input shape).
Unlocked mode: left-drag to move, scroll wheel to resize, right-click to re-lock.
"""

import json
import os
import signal
import struct
import time

import cairo
import gi
import numpy as np

gi.require_version("Gtk", "3.0")
gi.require_version("Gdk", "3.0")
from gi.repository import Gdk, GLib, Gtk

def _runtime_dir():
    base = os.environ.get("XDG_RUNTIME_DIR")
    d = os.path.join(base, "magmatray") if (base and base.startswith("/")) else f"/tmp/magmatray-{os.getuid()}"
    os.makedirs(d, mode=0o700, exist_ok=True)
    return d

RUN_DIR = _runtime_dir()
FRAME_SHM = os.path.join(RUN_DIR, "frame.bin")
CFD3D_SHM = os.path.join(RUN_DIR, "3d.bin")
CTRL_JSON = os.path.join(RUN_DIR, "ctrl.json")
LOCK_REQ = os.path.join(RUN_DIR, "lock-req")
POS_STATE = os.path.expanduser("~/.config/magmatray-float.json")
FRAME_MAGIC = 0x4652414D  # 'FRAM'
CFD3D_MAGIC = 0x33444C56  # '3DLV'

BASE_W = 140
BASE_H = 200


class FloatingLavaLamp(Gtk.Window):
    def __init__(self):
        super().__init__(type=Gtk.WindowType.TOPLEVEL)
        self.set_title("MagmaTray")
        self.set_decorated(False)
        self.set_app_paintable(True)
        self.set_skip_taskbar_hint(True)
        self.set_skip_pager_hint(True)
        self.set_keep_above(True)
        self.set_accept_focus(False)
        self.set_resizable(False)
        self.set_type_hint(Gdk.WindowTypeHint.UTILITY)

        screen = self.get_screen()
        visual = screen.get_rgba_visual()
        if visual is not None and screen.is_composited():
            self.set_visual(visual)

        # Load saved position & scale (default: bottom-right corner above panel)
        self.scale = 1.40
        self.pos_x = None
        self.pos_y = None
        self._load_pos()

        self.unlocked = False
        self.dragging = False
        self.drag_off_x = 0
        self.drag_off_y = 0
        self.opacity = 1.0
        self.layer = "above"  # "above" (always on top) or "below" (pinned on desktop behind windows)

        self.last_seq = -1
        self.bgra = None
        self.surface = None
        self.surf_w = BASE_W
        self.surf_h = BASE_H
        self.cur_mode = "fluid"

        self.last_hb = -1
        self.last_hb_time = time.monotonic()
        self.ctrl_div = 0

        self.darea = Gtk.DrawingArea()
        self.darea.connect("draw", self._on_draw)
        self.add(self.darea)

        self.add_events(
            Gdk.EventMask.BUTTON_PRESS_MASK
            | Gdk.EventMask.BUTTON_RELEASE_MASK
            | Gdk.EventMask.POINTER_MOTION_MASK
            | Gdk.EventMask.SCROLL_MASK
        )
        self.connect("button-press-event", self._on_button_press)
        self.connect("button-release-event", self._on_button_release)
        self.connect("motion-notify-event", self._on_motion)
        self.connect("scroll-event", self._on_scroll)
        self.connect("realize", self._on_realize)
        self.connect("destroy", Gtk.main_quit)

        self._apply_size()
        self.show_all()
        self.stick()

        if self.pos_x is not None and self.pos_y is not None:
            self.move(int(self.pos_x), int(self.pos_y))
        else:
            # Default cleanly near bottom-right above the 40px taskbar
            geom = self._primary_geom()
            w, h = self._cur_size()
            self.pos_x = geom.x + geom.width - w - 24
            self.pos_y = geom.y + geom.height - h - 56
            self.move(int(self.pos_x), int(self.pos_y))

        GLib.timeout_add(33, self._on_tick)

    def _primary_geom(self):
        disp = Gdk.Display.get_default()
        mon = disp.get_primary_monitor() or disp.get_monitor(0)
        return mon.get_geometry()

    def _cur_size(self):
        return (int(round(BASE_W * self.scale)), int(round(BASE_H * self.scale)))

    def _apply_size(self):
        w, h = self._cur_size()
        self.set_size_request(w, h)
        self.resize(w, h)
        self._apply_click_through()

    def _load_pos(self):
        try:
            if os.path.exists(POS_STATE):
                with open(POS_STATE, "r", encoding="utf-8") as f:
                    d = json.load(f)
                if isinstance(d.get("scale"), (int, float)):
                    self.scale = max(0.65, min(3.0, float(d["scale"])))
                if isinstance(d.get("x"), (int, float)) and isinstance(d.get("y"), (int, float)):
                    self.pos_x = int(d["x"])
                    self.pos_y = int(d["y"])
        except Exception:
            pass

    def _save_pos(self):
        try:
            x, y = self.get_position()
            self.pos_x, self.pos_y = x, y
            with open(POS_STATE, "w", encoding="utf-8") as f:
                json.dump({"x": int(x), "y": int(y), "scale": round(self.scale, 3)}, f)
        except Exception:
            pass

    def _on_realize(self, _widget):
        self._apply_click_through()

    def _apply_click_through(self):
        gdk_win = self.get_window()
        if gdk_win is None:
            return
        if self.unlocked:
            # Capture mouse over full window bounds for dragging & scroll-resizing
            w, h = self._cur_size()
            rect = cairo.RectangleInt(0, 0, w, h)
            gdk_win.input_shape_combine_region(cairo.Region(rect), 0, 0)
            self.set_accept_focus(True)
            self.set_keep_below(False)
            self.set_keep_above(True)
        else:
            # Pure ghost mode: empty input region passes ALL clicks/hover/scroll through
            gdk_win.input_shape_combine_region(cairo.Region(), 0, 0)
            self.set_accept_focus(False)
            if self.layer == "below":
                self.set_keep_above(False)
                self.set_keep_below(True)
            else:
                self.set_keep_below(False)
                self.set_keep_above(True)

    def _set_unlocked(self, val):
        val = bool(val)
        if val != self.unlocked:
            self.unlocked = val
            self.dragging = False
            self._apply_click_through()
            self.darea.queue_draw()

    def _on_button_press(self, _w, ev):
        if not self.unlocked:
            return False
        if ev.button == 1:
            self.dragging = True
            wx, wy = self.get_position()
            self.drag_off_x = ev.x_root - wx
            self.drag_off_y = ev.y_root - wy
            return True
        if ev.button == 3:
            # Right-click re-locks immediately into click-through mode
            self._save_pos()
            self._set_unlocked(False)
            try:
                with open(LOCK_REQ, "w", encoding="utf-8") as f:
                    f.write(str(time.time()))
            except Exception:
                pass
            return True
        return False

    def _on_button_release(self, _w, ev):
        if ev.button == 1 and self.dragging:
            self.dragging = False
            self._save_pos()
            return True
        return False

    def _on_motion(self, _w, ev):
        if self.unlocked and self.dragging:
            nx = int(ev.x_root - self.drag_off_x)
            ny = int(ev.y_root - self.drag_off_y)
            self.move(nx, ny)
            return True
        return False

    def _on_scroll(self, _w, ev):
        if not self.unlocked:
            return False
        step = 0.08 if ev.direction == Gdk.ScrollDirection.UP else -0.08
        if ev.direction == Gdk.ScrollDirection.SMOOTH:
            ok, _dx, dy = ev.get_scroll_deltas()
            if ok:
                step = -dy * 0.08
        new_scale = max(0.65, min(3.0, self.scale + step))
        if abs(new_scale - self.scale) > 0.001:
            old_w, old_h = self._cur_size()
            wx, wy = self.get_position()
            self.scale = new_scale
            new_w, new_h = self._cur_size()
            self._apply_size()
            # Keep center anchored while scaling
            self.move(int(wx - (new_w - old_w) * 0.5), int(wy - (new_h - old_h) * 0.5))
            self._save_pos()
            self.darea.queue_draw()
        return True

    def _read_frame(self):
        # In 3D CFD mode, read native 210x300 directly from lavalamp_cfd3d SHM (zero Cinnamon load!)
        if self.cur_mode == "cfd3d":
            try:
                with open(CFD3D_SHM, "rb") as f:
                    raw = f.read()
            except Exception:
                return False
            if len(raw) < 64:
                return False
            magic, _ver, w, h, seq = struct.unpack_from("<IIIII", raw, 0)
            if magic != CFD3D_MAGIC or w < 28 or h < 40 or len(raw) < 64 + w * h * 4:
                return False
            off = 64
        else:
            try:
                with open(FRAME_SHM, "rb") as f:
                    raw = f.read()
            except Exception:
                return False
            if len(raw) < 16:
                return False
            magic, w, h, seq = struct.unpack_from("<IIII", raw, 0)
            if magic != FRAME_MAGIC or w < 28 or h < 40 or len(raw) < 16 + w * h * 4:
                return False
            off = 16

        if seq == self.last_seq and self.surface is not None:
            return False
        self.last_seq = seq
        self.surf_w = w
        self.surf_h = h

        rgba = np.frombuffer(raw, dtype=np.uint8, count=w * h * 4, offset=off).reshape((h, w, 4))
        if self.bgra is None or self.bgra.shape != (h, w, 4):
            self.bgra = np.empty((h, w, 4), dtype=np.uint8)

        # Premultiply alpha + swap R/B for Cairo FORMAT_ARGB32 (little-endian BGRA)
        a = rgba[..., 3:4].astype(np.uint16)
        self.bgra[..., 0] = ((rgba[..., 2:3].astype(np.uint16) * a + 127) // 255).astype(np.uint8)[..., 0]
        self.bgra[..., 1] = ((rgba[..., 1:2].astype(np.uint16) * a + 127) // 255).astype(np.uint8)[..., 0]
        self.bgra[..., 2] = ((rgba[..., 0:1].astype(np.uint16) * a + 127) // 255).astype(np.uint8)[..., 0]
        self.bgra[..., 3] = rgba[..., 3]

        self.surface = cairo.ImageSurface.create_for_data(
            self.bgra, cairo.FORMAT_ARGB32, w, h, w * 4
        )
        return True

    def _poll_ctrl(self):
        try:
            with open(CTRL_JSON, "r", encoding="utf-8") as f:
                d = json.load(f)
            hb = int(d.get("hb", 0))
            if hb != self.last_hb:
                self.last_hb = hb
                self.last_hb_time = time.monotonic()
            if not d.get("floatEnabled", False):
                Gtk.main_quit()
                return
            m = d.get("mode", "fluid")
            if m != self.cur_mode:
                self.cur_mode = m
                self.last_seq = -1
            self._set_unlocked(bool(d.get("floatUnlocked", False)))
            op = d.get("floatOpacity", 1.0)
            if isinstance(op, (int, float)):
                op = max(0.20, min(1.0, float(op)))
                if abs(op - self.opacity) > 0.005:
                    self.opacity = op
                    self.darea.queue_draw()
            lay = "below" if d.get("floatLayer") == "below" else "above"
            if lay != self.layer:
                self.layer = lay
                self._apply_click_through()
        except Exception:
            pass

        if time.monotonic() - self.last_hb_time > 18.0:
            Gtk.main_quit()

    def _on_tick(self):
        if (self.ctrl_div % 3) == 0:
            self._poll_ctrl()
        self.ctrl_div += 1

        if self._read_frame():
            self.darea.queue_draw()
        return True

    def _on_draw(self, widget, cr):
        # Clear to full transparency
        cr.set_operator(cairo.OPERATOR_SOURCE)
        cr.set_source_rgba(0.0, 0.0, 0.0, 0.0)
        cr.paint()
        cr.set_operator(cairo.OPERATOR_OVER)

        w = widget.get_allocated_width()
        h = widget.get_allocated_height()

        if self.surface is not None:
            cr.save()
            cr.scale(w / float(self.surf_w), h / float(self.surf_h))
            pat = cairo.SurfacePattern(self.surface)
            pat.set_filter(cairo.FILTER_BILINEAR)
            cr.set_source(pat)
            # In 3D mode, per-pixel glass-only alpha is already raymarched (solid cap, base & wax!)
            if self.cur_mode == "cfd3d":
                cr.paint()
            else:
                cr.paint_with_alpha(self.opacity)
            cr.restore()

        if self.unlocked:
            # Subtle move/resize affordance only while unlocked
            cr.save()
            cr.set_source_rgba(0.78, 0.45, 1.0, 0.72)
            cr.set_line_width(1.5)
            cr.set_dash([5.0, 4.0])
            cr.rectangle(2.0, 2.0, w - 4.0, h - 4.0)
            cr.stroke()

            # Compact hint pill at top
            cr.set_dash([])
            cr.set_source_rgba(0.09, 0.07, 0.12, 0.82)
            cr.rectangle(4.0, 4.0, w - 8.0, 18.0)
            cr.fill()
            cr.set_source_rgba(0.95, 0.92, 1.0, 0.95)
            cr.select_font_face("Sans", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_NORMAL)
            cr.set_font_size(9.5)
            msg = "Drag · Scroll · R-click lock"
            ext = cr.text_extents(msg)
            cr.move_to(max(6.0, (w - ext.width) * 0.5), 16.0)
            cr.show_text(msg)
            cr.restore()
        return False


def main():
    signal.signal(signal.SIGTERM, lambda *_: Gtk.main_quit())
    signal.signal(signal.SIGINT, lambda *_: Gtk.main_quit())
    FloatingLavaLamp()
    Gtk.main()


if __name__ == "__main__":
    main()
