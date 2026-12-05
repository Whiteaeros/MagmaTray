#!/usr/bin/env python3
"""
magmatray_theme.py — Native GTK3 Theme Manager for MagmaTray.
Create, rename, edit, duplicate, delete, or reset any number of Wax + Liquid
themes with instant live preview on the running desktop lamp.
"""

import copy
import json
import os
import sys

import gi
gi.require_version("Gtk", "3.0")
gi.require_version("Gdk", "3.0")
from gi.repository import Gtk, Gdk, GLib

def _runtime_dir():
    base = os.environ.get("XDG_RUNTIME_DIR")
    d = os.path.join(base, "magmatray") if (base and base.startswith("/")) else f"/tmp/magmatray-{os.getuid()}"
    os.makedirs(d, mode=0o700, exist_ok=True)
    return d

STATE_PATH = os.path.expanduser("~/.config/magmatray.json")
THEME_REQ = os.path.join(_runtime_dir(), "theme-req")

METAL_FINISHES = [
    ("silver", "Brushed Silver"),
    ("black",  "Matte Black"),
    ("brass",  "Vintage Brass"),
    ("copper", "Brushed Copper"),
]

GLITTER_STYLES = [
    ("silver",     "Silver",               "custom",     "#eef3ff"),
    ("gold",       "Gold",                 "custom",     "#ffd45a"),
    ("copper",     "Copper",               "custom",     "#f0945d"),
    ("iridescent", "Iridescent (rainbow)", "iridescent", "#eef3ff"),
    ("custom",     "Custom color",         "custom",     None),
]

DEFAULT_THEMES = [
    {"id": "amethyst", "name": "Amethyst",     "waxHex": "#ec46f5", "liqHex": "#6c24c6"},
    {"id": "sunset",   "name": "Sunset Gold",  "waxHex": "#ff9a1f", "liqHex": "#341876"},
    {"id": "emerald",  "name": "Emerald Neon", "waxHex": "#39f59b", "liqHex": "#0e4c5e"},
    {"id": "ruby",     "name": "Ruby Ember",   "waxHex": "#ff2e4c", "liqHex": "#4e1034"},
    {"id": "glacier",  "name": "Glacier",      "waxHex": "#38e8ff", "liqHex": "#123694"},
]


def hex_to_rgba(hx):
    c = Gdk.RGBA()
    if not c.parse(hx or "#ec46f5"):
        c.parse("#ec46f5")
    return c


def rgba_to_hex(rgba):
    r = max(0, min(255, int(round(rgba.red * 255))))
    g = max(0, min(255, int(round(rgba.green * 255))))
    b = max(0, min(255, int(round(rgba.blue * 255))))
    return f"#{r:02x}{g:02x}{b:02x}"


def load_themes():
    themes = copy.deepcopy(DEFAULT_THEMES)
    active_idx = 0
    metal = "silver"
    glitter_mode = "custom"
    glitter_hex = "#eef3ff"
    glitter_size = 0.28
    if os.path.exists(STATE_PATH):
        try:
            st = json.load(open(STATE_PATH))
            if isinstance(st.get("metalFinish"), str):
                metal = st["metalFinish"]
            if st.get("glitterMode") in ("custom", "iridescent"):
                glitter_mode = st["glitterMode"]
            if isinstance(st.get("glitterHex"), str) and len(st["glitterHex"].strip()) == 7:
                glitter_hex = st["glitterHex"].strip().lower()
            if isinstance(st.get("glitterSize"), (int, float)):
                glitter_size = max(0.0, min(1.0, float(st["glitterSize"])))
            if isinstance(st.get("themes"), list) and len(st["themes"]) > 0:
                cleaned = []
                for idx, t in enumerate(st["themes"]):
                    if isinstance(t, dict) and isinstance(t.get("waxHex"), str) and isinstance(t.get("liqHex"), str):
                        cleaned.append({
                            "id": str(t.get("id") or f"theme-{idx}"),
                            "name": str(t.get("name") or f"Theme {idx + 1}"),
                            "waxHex": t["waxHex"],
                            "liqHex": t["liqHex"],
                        })
                if cleaned:
                    themes = cleaned
            pal_id = st.get("palette")
            if isinstance(pal_id, str):
                for i, t in enumerate(themes):
                    if t["id"] == pal_id:
                        active_idx = i
                        break
            elif isinstance(st.get("themeIdx"), int) and 0 <= st["themeIdx"] < len(themes):
                active_idx = st["themeIdx"]
        except Exception:
            pass
    return themes, active_idx, metal, glitter_mode, glitter_hex, glitter_size


class ThemeManager(Gtk.Window):
    def __init__(self):
        super().__init__(title="MagmaTray — Theme Manager")
        self.set_default_size(530, 430)
        self.set_border_width(14)
        self.set_position(Gtk.WindowPosition.CENTER)

        self.themes, self.active_idx, self.metal, self.glitter_mode, self.glitter_hex, self.glitter_size = load_themes()
        self._updating_ui = False
        self._next_uid = 1

        root = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=10)
        self.add(root)

        split = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=14)
        root.pack_start(split, True, True, 0)

        # Left column: scrollable list of themes + Add/Delete buttons
        left = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        left.set_size_request(195, -1)
        split.pack_start(left, False, True, 0)

        l_hdr = Gtk.Label(label="<b>Themes</b>", use_markup=True)
        l_hdr.set_xalign(0.0)
        left.pack_start(l_hdr, False, False, 0)

        scroll = Gtk.ScrolledWindow()
        scroll.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        scroll.set_shadow_type(Gtk.ShadowType.IN)
        self.listbox = Gtk.ListBox()
        self.listbox.set_selection_mode(Gtk.SelectionMode.SINGLE)
        self.listbox.connect("row-selected", self._on_row_selected)
        scroll.add(self.listbox)
        left.pack_start(scroll, True, True, 0)

        list_btns = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        btn_add = Gtk.Button(label="+ New")
        btn_add.connect("clicked", self._on_add)
        self.btn_del = Gtk.Button(label="Delete")
        self.btn_del.connect("clicked", self._on_delete)
        list_btns.pack_start(btn_add, True, True, 0)
        list_btns.pack_start(self.btn_del, True, True, 0)
        left.pack_start(list_btns, False, False, 0)

        # Right column: live editor for selected theme
        right = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=10)
        split.pack_start(right, True, True, 0)

        r_hdr = Gtk.Label(label="<b>Edit Selected Theme</b>  (updates lamp live)", use_markup=True)
        r_hdr.set_xalign(0.0)
        right.pack_start(r_hdr, False, False, 0)

        grid = Gtk.Grid(column_spacing=10, row_spacing=10)
        right.pack_start(grid, False, False, 4)

        lbl_n = Gtk.Label(label="Name:")
        lbl_n.set_xalign(0.0)
        self.entry_name = Gtk.Entry()
        self.entry_name.connect("changed", self._on_name_changed)
        grid.attach(lbl_n, 0, 0, 1, 1)
        grid.attach(self.entry_name, 1, 0, 2, 1)

        lbl_w = Gtk.Label(label="Wax color:")
        lbl_w.set_xalign(0.0)
        self.btn_wax = Gtk.ColorButton()
        self.btn_wax.set_title("Choose Wax Color")
        self.btn_wax.connect("color-set", self._on_color_pick)
        self.entry_wax = Gtk.Entry()
        self.entry_wax.set_width_chars(9)
        self.entry_wax.connect("activate", self._on_hex_entry)
        grid.attach(lbl_w, 0, 1, 1, 1)
        grid.attach(self.btn_wax, 1, 1, 1, 1)
        grid.attach(self.entry_wax, 2, 1, 1, 1)

        lbl_l = Gtk.Label(label="Liquid color:")
        lbl_l.set_xalign(0.0)
        self.btn_liq = Gtk.ColorButton()
        self.btn_liq.set_title("Choose Liquid Color")
        self.btn_liq.connect("color-set", self._on_color_pick)
        self.entry_liq = Gtk.Entry()
        self.entry_liq.set_width_chars(9)
        self.entry_liq.connect("activate", self._on_hex_entry)
        grid.attach(lbl_l, 0, 2, 1, 1)
        grid.attach(self.btn_liq, 1, 2, 1, 1)
        grid.attach(self.entry_liq, 2, 2, 1, 1)

        lbl_m = Gtk.Label(label="Cap & base:")
        lbl_m.set_xalign(0.0)
        self.combo_metal = Gtk.ComboBoxText()
        active_m = 0
        for idx, (mid, mlabel) in enumerate(METAL_FINISHES):
            self.combo_metal.append(mid, mlabel)
            if mid == self.metal:
                active_m = idx
        self.combo_metal.set_active(active_m)
        self.combo_metal.connect("changed", self._on_metal_changed)
        grid.attach(lbl_m, 0, 3, 1, 1)
        grid.attach(self.combo_metal, 1, 3, 2, 1)

        lbl_gs = Gtk.Label(label="Glitter style:")
        lbl_gs.set_xalign(0.0)
        self.combo_glit = Gtk.ComboBoxText()
        for gid, glabel, _gmode, _ghex in GLITTER_STYLES:
            self.combo_glit.append(gid, glabel)
        self.combo_glit.connect("changed", self._on_glitter_style_changed)
        grid.attach(lbl_gs, 0, 4, 1, 1)
        grid.attach(self.combo_glit, 1, 4, 2, 1)

        lbl_gc = Gtk.Label(label="Glitter color:")
        lbl_gc.set_xalign(0.0)
        self.btn_glit = Gtk.ColorButton()
        self.btn_glit.set_title("Choose Glitter Color")
        self.btn_glit.connect("color-set", self._on_glitter_color_pick)
        self.entry_glit = Gtk.Entry()
        self.entry_glit.set_width_chars(9)
        self.entry_glit.connect("activate", self._on_glitter_hex_entry)
        grid.attach(lbl_gc, 0, 5, 1, 1)
        grid.attach(self.btn_glit, 1, 5, 1, 1)
        grid.attach(self.entry_glit, 2, 5, 1, 1)

        lbl_gz = Gtk.Label(label="Flake size:")
        lbl_gz.set_xalign(0.0)
        self.scale_glit_size = Gtk.Scale.new_with_range(Gtk.Orientation.HORIZONTAL, 0.0, 1.0, 0.05)
        self.scale_glit_size.set_draw_value(False)
        self.scale_glit_size.set_hexpand(True)
        self.scale_glit_size.set_value(self.glitter_size)
        self.scale_glit_size.connect("value-changed", self._on_glitter_size_changed)
        grid.attach(lbl_gz, 0, 6, 1, 1)
        grid.attach(self.scale_glit_size, 1, 6, 2, 1)

        tip = Gtk.Label(label="Tip: Edit or replace any built-in theme, or click + New to add your own.")
        tip.set_xalign(0.0)
        tip.set_line_wrap(True)
        tip.get_style_context().add_class("dim-label")
        right.pack_start(tip, False, False, 4)

        # Bottom action bar
        bot = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        btn_reset = Gtk.Button(label="Restore defaults")
        btn_reset.connect("clicked", self._on_reset_defaults)
        btn_done = Gtk.Button(label="Done")
        btn_done.get_style_context().add_class("suggested-action")
        btn_done.connect("clicked", lambda *_: Gtk.main_quit())
        bot.pack_start(btn_reset, False, False, 0)
        bot.pack_end(btn_done, False, False, 0)
        root.pack_end(bot, False, False, 0)

        self.connect("destroy", Gtk.main_quit)
        self._rebuild_list()

    def _emit_live(self):
        payload = json.dumps({
            "themes": self.themes,
            "activeIdx": self.active_idx,
            "metalFinish": self.metal,
            "glitterMode": self.glitter_mode,
            "glitterHex": self.glitter_hex,
            "glitterSize": round(self.glitter_size, 2),
        })
        tmp = THEME_REQ + ".tmp"
        try:
            with open(tmp, "w") as f:
                f.write(payload)
            os.replace(tmp, THEME_REQ)
        except Exception:
            pass

    def _make_swatch_widget(self, wax_hex, liq_hex):
        da = Gtk.DrawingArea()
        da.set_size_request(24, 16)
        wc = hex_to_rgba(wax_hex)
        lc = hex_to_rgba(liq_hex)

        def on_draw(_w, cr):
            cr.set_source_rgb(lc.red, lc.green, lc.blue)
            cr.arc(8, 8, 6.5, 0, 6.2831853)
            cr.fill()
            cr.set_source_rgb(wc.red, wc.green, wc.blue)
            cr.arc(16, 8, 6.5, 0, 6.2831853)
            cr.fill()
            return False

        da.connect("draw", on_draw)
        return da

    def _rebuild_list(self):
        self._updating_ui = True
        for child in self.listbox.get_children():
            self.listbox.remove(child)
        for idx, t in enumerate(self.themes):
            row = Gtk.ListBoxRow()
            row.theme_idx = idx
            box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
            box.set_margin_start(6)
            box.set_margin_end(6)
            box.set_margin_top(4)
            box.set_margin_bottom(4)
            box.pack_start(self._make_swatch_widget(t["waxHex"], t["liqHex"]), False, False, 0)
            lbl = Gtk.Label(label=t["name"])
            lbl.set_xalign(0.0)
            lbl.set_ellipsize(3)  # Pango.EllipsizeMode.END
            box.pack_start(lbl, True, True, 0)
            row.add(box)
            self.listbox.add(row)
        self.listbox.show_all()
        self.active_idx = max(0, min(self.active_idx, len(self.themes) - 1))
        sel_row = self.listbox.get_row_at_index(self.active_idx)
        if sel_row:
            self.listbox.select_row(sel_row)
        self.btn_del.set_sensitive(len(self.themes) > 1)
        self._updating_ui = False
        self._sync_editor()

    def _sync_glitter_ui(self):
        if self.glitter_mode == "iridescent":
            active_id = "iridescent"
        else:
            active_id = "custom"
            for gid, _gl, gm, gh in GLITTER_STYLES:
                if gm == "custom" and gh and gh.lower() == self.glitter_hex.lower():
                    active_id = gid
                    break
        self.combo_glit.set_active_id(active_id)
        self.btn_glit.set_rgba(hex_to_rgba(self.glitter_hex))
        self.entry_glit.set_text(self.glitter_hex)
        is_custom_col = (self.glitter_mode != "iridescent")
        self.btn_glit.set_sensitive(is_custom_col)
        self.entry_glit.set_sensitive(is_custom_col)
        self.scale_glit_size.set_value(self.glitter_size)

    def _sync_editor(self):
        self._updating_ui = True
        t = self.themes[self.active_idx]
        self.entry_name.set_text(t["name"])
        self.btn_wax.set_rgba(hex_to_rgba(t["waxHex"]))
        self.entry_wax.set_text(t["waxHex"])
        self.btn_liq.set_rgba(hex_to_rgba(t["liqHex"]))
        self.entry_liq.set_text(t["liqHex"])
        self._sync_glitter_ui()
        self._updating_ui = False

    def _on_row_selected(self, _lb, row):
        if self._updating_ui or row is None:
            return
        self.active_idx = row.theme_idx
        self._sync_editor()
        self._emit_live()

    def _on_name_changed(self, entry):
        if self._updating_ui:
            return
        txt = entry.get_text().strip() or f"Theme {self.active_idx + 1}"
        self.themes[self.active_idx]["name"] = txt
        row = self.listbox.get_row_at_index(self.active_idx)
        if row:
            box = row.get_child()
            children = box.get_children()
            if len(children) >= 2:
                children[1].set_text(txt)
        self._emit_live()

    def _on_color_pick(self, _btn):
        if self._updating_ui:
            return
        wh = rgba_to_hex(self.btn_wax.get_rgba())
        lh = rgba_to_hex(self.btn_liq.get_rgba())
        t = self.themes[self.active_idx]
        t["waxHex"] = wh
        t["liqHex"] = lh
        self._updating_ui = True
        self.entry_wax.set_text(wh)
        self.entry_liq.set_text(lh)
        self._updating_ui = False
        self._rebuild_list()
        self._emit_live()

    def _on_hex_entry(self, _entry):
        if self._updating_ui:
            return
        cw, cl = Gdk.RGBA(), Gdk.RGBA()
        t = self.themes[self.active_idx]
        if cw.parse(self.entry_wax.get_text().strip()):
            t["waxHex"] = rgba_to_hex(cw)
        if cl.parse(self.entry_liq.get_text().strip()):
            t["liqHex"] = rgba_to_hex(cl)
        self._rebuild_list()
        self._emit_live()

    def _on_add(self, _btn):
        cur = self.themes[self.active_idx]
        new_id = f"custom-{len(self.themes) + self._next_uid}"
        self._next_uid += 1
        self.themes.append({
            "id": new_id,
            "name": f"Custom {len(self.themes) + 1}",
            "waxHex": cur["waxHex"],
            "liqHex": cur["liqHex"],
        })
        self.active_idx = len(self.themes) - 1
        self._rebuild_list()
        self._emit_live()
        self.entry_name.grab_focus()
        self.entry_name.select_region(0, -1)

    def _on_delete(self, _btn):
        if len(self.themes) <= 1:
            return
        self.themes.pop(self.active_idx)
        self.active_idx = max(0, min(self.active_idx, len(self.themes) - 1))
        self._rebuild_list()
        self._emit_live()

    def _on_metal_changed(self, combo):
        if self._updating_ui:
            return
        mid = combo.get_active_id()
        if mid:
            self.metal = mid
            self._emit_live()

    def _on_glitter_style_changed(self, combo):
        if self._updating_ui:
            return
        gid = combo.get_active_id()
        for sid, _sl, smode, shex in GLITTER_STYLES:
            if sid == gid:
                self.glitter_mode = smode
                if shex:
                    self.glitter_hex = shex
                break
        self._updating_ui = True
        self._sync_glitter_ui()
        self._updating_ui = False
        self._emit_live()

    def _on_glitter_color_pick(self, _btn):
        if self._updating_ui:
            return
        self.glitter_mode = "custom"
        self.glitter_hex = rgba_to_hex(self.btn_glit.get_rgba())
        self._updating_ui = True
        self._sync_glitter_ui()
        self._updating_ui = False
        self._emit_live()

    def _on_glitter_hex_entry(self, _entry):
        if self._updating_ui:
            return
        c = Gdk.RGBA()
        if c.parse(self.entry_glit.get_text().strip()):
            self.glitter_mode = "custom"
            self.glitter_hex = rgba_to_hex(c)
            self._updating_ui = True
            self._sync_glitter_ui()
            self._updating_ui = False
            self._emit_live()

    def _on_glitter_size_changed(self, scale):
        if self._updating_ui:
            return
        self.glitter_size = max(0.0, min(1.0, float(scale.get_value())))
        self._emit_live()

    def _on_reset_defaults(self, _btn):
        self.themes = copy.deepcopy(DEFAULT_THEMES)
        self.active_idx = 0
        self.metal = "silver"
        self.glitter_mode = "custom"
        self.glitter_hex = "#eef3ff"
        self.glitter_size = 0.28
        self._updating_ui = True
        self.combo_metal.set_active(0)
        self._sync_glitter_ui()
        self._updating_ui = False
        self._rebuild_list()
        self._emit_live()


def main():
    win = ThemeManager()
    win.show_all()
    # Immediately present & focus the window cleanly once Cinnamon's popup closes
    win.present_with_time(Gdk.CURRENT_TIME)
    GLib.timeout_add(80, lambda: (win.present_with_time(Gdk.CURRENT_TIME), False)[1])
    Gtk.main()


if __name__ == "__main__":
    main()
