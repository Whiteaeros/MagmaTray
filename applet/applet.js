const Applet = imports.ui.applet;
const Clutter = imports.gi.Clutter;
const GLib = imports.gi.GLib;
const Gdk = imports.gi.Gdk;
const GdkPixbuf = imports.gi.GdkPixbuf;
const Gio = imports.gi.Gio;
const Main = imports.ui.main;
const PopupMenu = imports.ui.popupMenu;
const St = imports.gi.St;

function getRuntimeDir() {
    let base = GLib.getenv("XDG_RUNTIME_DIR");
    let dir = (base && base.startsWith("/"))
        ? (base + "/magmatray")
        : ("/tmp/magmatray-" + GLib.get_user_name());
    GLib.mkdir_with_parents(dir, 0o700);
    return dir;
}

const APPLET_DIR = GLib.get_home_dir() + "/.local/share/cinnamon/applets/magmatray@whiteaeros";
const STATE_PATH = GLib.get_home_dir() + "/.config/magmatray.json";
const RUN_DIR = getRuntimeDir();
const CFD_BIN = APPLET_DIR + "/magmatray_cfd";
const CFD3D_BIN = APPLET_DIR + "/magmatray_cfd3d";
const FLOAT_SCRIPT = APPLET_DIR + "/magmatray_float.py";
const THEME_SCRIPT = APPLET_DIR + "/magmatray_theme.py";
const CFD_SHM = RUN_DIR + "/cfd.bin";
const CFD3D_SHM = RUN_DIR + "/3d.bin";
const CFD3D_BAR_SHM = RUN_DIR + "/3d-bar.bin";
const CTRL_SHM = RUN_DIR + "/ctrl.json";
const FRAME_SHM = RUN_DIR + "/frame.bin";
const LOCK_REQ_SHM = RUN_DIR + "/lock-req";
const THEME_REQ_SHM = RUN_DIR + "/theme-req";

const METALS = [
    { id: "silver", label: "Brushed Silver" },
    { id: "black",  label: "Matte Black" },
    { id: "brass",  label: "Vintage Brass" },
    { id: "copper", label: "Brushed Copper" },
];

const GLITTER_STYLES = [
    { id: "silver",     label: "Silver",               mode: "custom",     hex: "#eef3ff" },
    { id: "gold",       label: "Gold",                 mode: "custom",     hex: "#ffd45a" },
    { id: "copper",     label: "Copper",               mode: "custom",     hex: "#f0945d" },
    { id: "iridescent", label: "Iridescent (rainbow)", mode: "iridescent", hex: "#eef3ff" },
];

function sendTermPid(pid) {
    if (!pid || pid <= 0) return;
    try {
        GLib.spawn_async(null, ["/bin/kill", "-TERM", String(pid)], null, GLib.SpawnFlags.SEARCH_PATH, null);
    } catch (e) {}
}

function isRunningOnBattery() {
    try {
        let dir = Gio.File.new_for_path("/sys/class/power_supply");
        let en = dir.enumerate_children("standard::name", Gio.FileQueryInfoFlags.NONE, null);
        let hasBattery = false;
        let mainsOnline = null;
        let info;
        while ((info = en.next_file(null)) !== null) {
            let name = info.get_name();
            let base = "/sys/class/power_supply/" + name;
            let [okT, bT] = GLib.file_get_contents(base + "/type");
            if (!okT) continue;
            let t = imports.byteArray.toString(bT).trim();
            if (t === "Battery") {
                hasBattery = true;
            } else if (t === "Mains") {
                let [okO, bO] = GLib.file_get_contents(base + "/online");
                if (okO && imports.byteArray.toString(bO).trim() === "1") {
                    mainsOnline = true;
                } else if (mainsOnline === null) {
                    mainsOnline = false;
                }
            }
        }
        return hasBattery && mainsOnline === false;
    } catch (e) {
        return false;
    }
}

function hasFullscreenWindow() {
    try {
        const mons = Main.layoutManager && Main.layoutManager.monitors;
        if (!mons) return false;
        for (let i = 0; i < mons.length; i++) {
            if (mons[i] && mons[i].inFullscreen) return true;
        }
        return false;
    } catch (e) {
        return false;
    }
}

const CFD_W = 112;
const CFD_H = 160;
const CFD_N = CFD_W * CFD_H;
const CFD_HDR_BYTES = 64;
const CFD_MAGIC = 0x4C415641;
const CFD3D_MAGIC = 0x33444C56;
const FRAME_MAGIC = 0x4652414D;

const MODES = [
    { id: "cfd3d",     label: "3D Two-Phase Fluid (GPU)",  short: "3D Two-Phase (GPU)" },
    { id: "excessive", label: "2D Thermal Plumes (GPU)",   short: "2D Thermal (GPU)" },
    { id: "fluid",     label: "2D Particle Fluid (CPU)",   short: "2D Particles (CPU)" },
    { id: "classic",   label: "Classic Metaballs (CPU)",   short: "Classic Blobs (CPU)" },
];

function parseHexRgb(hex, fallback) {
    if (typeof hex !== "string") return fallback.slice();
    const m = /^#?([0-9a-fA-F]{6})$/.exec(hex.trim());
    if (!m) return fallback.slice();
    const v = parseInt(m[1], 16);
    return [(v >> 16) & 255, (v >> 8) & 255, v & 255];
}

function applyCustomColors(palObj, waxHex, liqHex) {
    const wax = parseHexRgb(waxHex, [236, 70, 245]);
    const liq = parseHexRgb(liqHex, [108, 36, 198]);
    const hot = [255, 245, 240];
    const c8 = (x) => Math.max(0, Math.min(255, Math.round(x)));
    palObj.swatch = waxHex;
    palObj.liq_center = [liq[0], liq[1], liq[2]];
    palObj.liq_edge   = [c8(liq[0] * 0.36), c8(liq[1] * 0.36), c8(liq[2] * 0.36)];
    palObj.liq_top    = [c8(liq[0] * 0.72), c8(liq[1] * 0.72), c8(liq[2] * 0.72)];
    palObj.wax_mid    = [wax[0], wax[1], wax[2]];
    palObj.wax_dark   = [c8(wax[0] * 0.56), c8(wax[1] * 0.56), c8(wax[2] * 0.56)];
    palObj.wax_hot    = [c8(wax[0] + (hot[0] - wax[0]) * 0.62), c8(wax[1] + (hot[1] - wax[1]) * 0.62), c8(wax[2] + (hot[2] - wax[2]) * 0.62)];
    palObj.glow       = [c8((liq[0] * 0.55 + wax[0] * 0.45) * 1.15), c8((liq[1] * 0.55 + wax[1] * 0.45) * 1.15), c8((liq[2] * 0.55 + wax[2] * 0.45) * 1.15)];
    palObj.base_tint  = [c8(wax[0] * 0.92), c8(wax[1] * 0.92), c8(wax[2] * 0.92)];
}

function makePaletteEntry(id, name, waxHex, liqHex) {
    const obj = { id, name, swatch: waxHex, waxHex, liqHex };
    applyCustomColors(obj, waxHex, liqHex);
    return obj;
}

const DEFAULT_PALETTE_DEFS = [
    { id: "amethyst", name: "Amethyst",     waxHex: "#ec46f5", liqHex: "#6c24c6" },
    { id: "sunset",   name: "Sunset Gold",  waxHex: "#ff9a1f", liqHex: "#341876" },
    { id: "emerald",  name: "Emerald Neon", waxHex: "#39f59b", liqHex: "#0e4c5e" },
    { id: "ruby",     name: "Ruby Ember",   waxHex: "#ff2e4c", liqHex: "#4e1034" },
    { id: "glacier",  name: "Glacier",      waxHex: "#38e8ff", liqHex: "#123694" },
];

let PALETTES = DEFAULT_PALETTE_DEFS.map((d) => makePaletteEntry(d.id, d.name, d.waxHex, d.liqHex));

// Continuous slider ranges
const SIZE_MIN = 0.40, SIZE_MAX = 1.35;
const SPEED_MIN = 0.05, SPEED_MAX = 0.85;
const VISC_MIN = 0.0, VISC_MAX = 1.0;

// Reference silhouette coordinates in 40px virtual height
const CAP_TOP_Y = 1.0;
const SEAM_TOP_Y = 5.2;
const GLASS_MAX_Y = 29.8;
const SEAM_BOT_Y = 31.2;
const WAIST_Y = 35.1;
const BASE_BOT_Y = 39.0;

// Smooth 2.5x fluid field grid (70x100) — eliminates sub-pixel grid stairstepping in 5x popup
const GRID_W = 70;
const GRID_H = 100;
const GRID_SX = 28.0 / GRID_W;
const GRID_SY = 40.0 / GRID_H;
const GRID_INV_SX = GRID_W / 28.0;
const GRID_INV_SY = GRID_H / 40.0;
const SPH_N = 36;

function clamp(v, lo, hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

function lerp(a, b, t) {
    t = clamp(t, 0.0, 1.0);
    return a + (b - a) * t;
}

function capHw(y) {
    return lerp(2.1, 3.6, (y - CAP_TOP_Y) / (SEAM_TOP_Y - CAP_TOP_Y));
}

function glassHw(y) {
    if (y <= GLASS_MAX_Y) {
        return lerp(3.6, 8.5, (y - SEAM_TOP_Y) / (GLASS_MAX_Y - SEAM_TOP_Y));
    }
    let t = clamp((y - GLASS_MAX_Y) / (SEAM_BOT_Y - GLASS_MAX_Y), 0.0, 1.0);
    return lerp(8.5, 8.0, t * t);
}

function baseHw(y) {
    if (y <= WAIST_Y) {
        return lerp(8.0, 3.9, (y - SEAM_BOT_Y) / (WAIST_Y - SEAM_BOT_Y));
    }
    return lerp(3.9, 7.6, (y - WAIST_Y) / (BASE_BOT_Y - WAIST_Y));
}

function viscParams(v) {
    return {
        drag: lerp(1.35, 3.85, v),
        cohesion: lerp(0.55, 1.55, v),
        threshold: lerp(1.08, 0.85, v),
    };
}

function buildSurfaceCache(W, H, pal) {
    const scaleY = 40.0 / H;
    const scaleX = 28.0 / W;
    const cx = 14.0;
    const aa = Math.max(0.18, 0.55 * scaleY);

    const staticBuf = new Uint8Array(W * H * 4);
    const frameBuf = new Uint8Array(W * H * 4);
    const glassPixels = [];

    for (let py = 0; py < H; py++) {
        const y = (py + 0.5) * scaleY;
        for (let px = 0; px < W; px++) {
            const x = (px + 0.5) * scaleX;
            const dx = x - cx;
            const off = (py * W + px) * 4;

            // Smooth 2D radial spill light with true alpha
            let sr = 0, sg = 0, sb = 0, sa = 0;
            const yClamped = clamp(y, SEAM_TOP_Y + 0.8, SEAM_BOT_Y - 0.8);
            const ghwC = glassHw(yClamped);
            const outX = Math.max(0.0, Math.abs(dx) - ghwC);
            const outY = Math.abs(y - yClamped);
            const dist = Math.hypot(outX, outY);
            const tEnv = (yClamped - SEAM_TOP_Y) / (SEAM_BOT_Y - SEAM_TOP_Y);
            const edgeGuard = clamp((cx - Math.abs(dx)) / 2.2, 0.0, 1.0);
            if (dist > 0.0) {
                const spill = Math.exp(-Math.pow(dist / 2.35, 1.8)) * (0.16 + 0.18 * tEnv) * edgeGuard;
                if (spill > 0.004) {
                    sr = pal.glow[0];
                    sg = pal.glow[1];
                    sb = pal.glow[2];
                    sa = spill;
                }
            }

            // 1) Brushed aluminum cap
            if (y >= CAP_TOP_Y && y <= SEAM_TOP_Y + aa * 0.3) {
                const hw = capHw(clamp(y, CAP_TOP_Y, SEAM_TOP_Y));
                const edge = hw - Math.abs(dx);
                if (edge > -aa) {
                    const cov = clamp((edge + aa) / (2.0 * aa), 0.0, 1.0);
                    const nx = dx / Math.max(hw, 0.2);
                    let shade = 0.66
                        + 0.30 * Math.exp(-Math.pow((nx + 0.36) / 0.30, 2))
                        + 0.12 * Math.exp(-Math.pow((nx - 0.55) / 0.22, 2))
                        - 0.28 * nx * nx;
                    if (y < CAP_TOP_Y + 0.5) shade *= 0.86;
                    if (y > SEAM_TOP_Y - 0.3) shade *= 0.88;
                    const v = clamp(Math.round(235 * shade), 0, 255);
                    const mr = v, mg = v, mb = Math.min(255, Math.round(v * 1.02));
                    const outA = cov + sa * (1.0 - cov);
                    if (outA > 0.001) {
                        staticBuf[off] = Math.round((mr * cov + sr * sa * (1.0 - cov)) / outA);
                        staticBuf[off + 1] = Math.round((mg * cov + sg * sa * (1.0 - cov)) / outA);
                        staticBuf[off + 2] = Math.round((mb * cov + sb * sa * (1.0 - cov)) / outA);
                        staticBuf[off + 3] = Math.round(outA * 255);
                    }
                    continue;
                }
            }

            // 2) Brushed aluminum hourglass base
            if (y >= SEAM_BOT_Y - aa * 0.3 && y <= BASE_BOT_Y) {
                const hw = baseHw(clamp(y, SEAM_BOT_Y, BASE_BOT_Y));
                const edge = hw - Math.abs(dx);
                if (edge > -aa) {
                    const cov = clamp((edge + aa) / (2.0 * aa), 0.0, 1.0);
                    const nx = dx / Math.max(hw, 0.2);
                    let shade = 0.64
                        + 0.32 * Math.exp(-Math.pow((nx + 0.38) / 0.30, 2))
                        + 0.14 * Math.exp(-Math.pow((nx - 0.55) / 0.22, 2))
                        - 0.30 * nx * nx;
                    if (Math.abs(y - WAIST_Y) < 0.30) shade *= 0.62;
                    if (y < WAIST_Y) shade *= 0.96;
                    else shade *= 0.92 + 0.08 * ((y - WAIST_Y) / (BASE_BOT_Y - WAIST_Y));
                    if (y > BASE_BOT_Y - 0.45) shade *= 0.82;
                    const v = clamp(Math.round(232 * shade), 0, 255);
                    const lip = Math.max(0.0, 1.0 - (y - SEAM_BOT_Y) / 1.4) * 0.24;
                    const mr = lerp(v, pal.base_tint[0], lip);
                    const mg = lerp(v, pal.base_tint[1], lip);
                    const mb = lerp(Math.min(255, v * 1.02), pal.base_tint[2], lip);
                    const outA = cov + sa * (1.0 - cov);
                    if (outA > 0.001) {
                        staticBuf[off] = Math.round((mr * cov + sr * sa * (1.0 - cov)) / outA);
                        staticBuf[off + 1] = Math.round((mg * cov + sg * sa * (1.0 - cov)) / outA);
                        staticBuf[off + 2] = Math.round((mb * cov + sb * sa * (1.0 - cov)) / outA);
                        staticBuf[off + 3] = Math.round(outA * 255);
                    }
                    continue;
                }
            }

            // 3) Glass chamber pixel (with precomputed bilinear coordinates into GRID_W x GRID_H)
            if (y > SEAM_TOP_Y && y < SEAM_BOT_Y) {
                const hw = glassHw(y);
                const edge = hw - Math.abs(dx);
                if (edge > -aa) {
                    const cov = clamp((edge + aa) / (2.0 * aa), 0.0, 1.0);
                    const tY = (y - SEAM_TOP_Y) / (SEAM_BOT_Y - SEAM_TOP_Y);
                    const nx = dx / Math.max(hw, 0.2);

                    const fresnel = Math.min(1.0, Math.pow(Math.abs(nx), 2.1) * 0.92);
                    const bFactor = 0.35 + 0.65 * tY;
                    let lr = lerp(lerp(pal.liq_top[0], pal.liq_center[0], bFactor), pal.liq_edge[0], fresnel);
                    let lg = lerp(lerp(pal.liq_top[1], pal.liq_center[1], bFactor), pal.liq_edge[1], fresnel);
                    let lb = lerp(lerp(pal.liq_top[2], pal.liq_center[2], bFactor), pal.liq_edge[2], fresnel);

                    const bulbD = Math.hypot(dx * 0.55, (y - SEAM_BOT_Y) * 0.9);
                    const bulb = Math.exp(-Math.pow(bulbD / 6.5, 2));

                    const specEnv = Math.pow(Math.sin(Math.PI * clamp(tY, 0.02, 0.98)), 0.35);
                    const specL = Math.exp(-Math.pow((nx + 0.68) / 0.085, 2)) * 0.72 * specEnv;
                    const specR = Math.exp(-Math.pow((nx - 0.76) / 0.065, 2)) * 0.38 * specEnv;
                    const wallD = edge < 0.70 ? (1.0 - Math.max(0.0, edge) / 0.70) * 0.32 : 0.0;
                    const capSh = y < SEAM_TOP_Y + 1.0 ? (1.0 - (y - SEAM_TOP_Y) / 1.0) * 0.32 : 0.0;

                    // Bilinear sample coordinates for 70x100 fluid field grid
                    const gxF = clamp(x * GRID_INV_SX - 0.5, 0.0, GRID_W - 1.001);
                    const gyF = clamp(y * GRID_INV_SY - 0.5, 0.0, GRID_H - 1.001);
                    const ix0 = Math.floor(gxF);
                    const iy0 = Math.floor(gyF);
                    const fx = gxF - ix0;
                    const fy = gyF - iy0;
                    const i00 = iy0 * GRID_W + ix0;
                    const i10 = i00 + 1;
                    const i01 = i00 + GRID_W;
                    const i11 = i01 + 1;
                    const w00 = (1 - fx) * (1 - fy);
                    const w10 = fx * (1 - fy);
                    const w01 = (1 - fx) * fy;
                    const w11 = fx * fy;

                    // Bilinear sample coordinates for 112x160 GPU CFD grid
                    const cxF = clamp(x * (CFD_W / 28.0) - 0.5, 1.0, CFD_W - 2.001);
                    const cyF = clamp(y * (CFD_H / 40.0) - 0.5, 1.0, CFD_H - 2.001);
                    const cix0 = Math.floor(cxF);
                    const ciy0 = Math.floor(cyF);
                    const cfx = cxF - cix0;
                    const cfy = cyF - ciy0;
                    const ci00 = ciy0 * CFD_W + cix0;
                    const ci10 = ci00 + 1;
                    const ci01 = ci00 + CFD_W;
                    const ci11 = ci01 + 1;
                    const cw00 = (1 - cfx) * (1 - cfy);
                    const cw10 = cfx * (1 - cfy);
                    const cw01 = (1 - cfx) * cfy;
                    const cw11 = cfx * cfy;

                    glassPixels.push({
                        off, dx, y, tY, cov,
                        lr, lg, lb, bulb,
                        specL, specR, wallD, capSh,
                        sr, sg, sb, sa,
                        i00, i10, i01, i11, w00, w10, w01, w11,
                        ci00, ci10, ci01, ci11, cw00, cw10, cw01, cw11,
                    });
                    continue;
                }
            }

            if (sa > 0.004) {
                staticBuf[off] = sr;
                staticBuf[off + 1] = sg;
                staticBuf[off + 2] = sb;
                staticBuf[off + 3] = Math.round(sa * 255);
            }
        }
    }

    return { W, H, staticBuf, frameBuf, glassPixels };
}

function shadeGlassPixel(f, g, field, tempSum, gx, gy, pal, bulbStrength, thr, haloLo, haloHi, edgeSoft) {
    const wd0 = pal.wax_dark[0], wd1 = pal.wax_dark[1], wd2 = pal.wax_dark[2];
    const wm0 = pal.wax_mid[0], wm1 = pal.wax_mid[1], wm2 = pal.wax_mid[2];
    const wh0 = pal.wax_hot[0], wh1 = pal.wax_hot[1], wh2 = pal.wax_hot[2];

    const bGlow = g.bulb * bulbStrength;
    let r = g.lr + (wh0 - g.lr) * bGlow;
    let gr = g.lg + (wh1 - g.lg) * bGlow;
    let blc = g.lb + (wh2 - g.lb) * bGlow;

    if (field > haloLo && field <= haloHi) {
        const halo = (field - haloLo) * 0.55;
        r += (wm0 - r) * halo;
        gr += (wm1 - gr) * halo;
        blc += (wm2 - blc) * halo;
    }

    if (field > thr) {
        const waxA = clamp((field - thr) / edgeSoft, 0.0, 1.0);
        const depth = clamp((field - (thr + 0.04)) / 1.15, 0.0, 1.0);
        const localTemp = tempSum / (field + 1e-6);

        const glen = Math.hypot(gx, gy) + 1e-6;
        const nnx = -gx / glen;
        const nny = -gy / glen;
        const ndotl = Math.max(0.0, -0.45 * nnx + 0.65 * nny);
        const rimShade = Math.min(1.0, 0.26 + 0.74 * Math.pow(depth, 0.55));

        let wr = wd0 + (wm0 - wd0) * rimShade;
        let wg = wd1 + (wm1 - wd1) * rimShade;
        let wb = wd2 + (wm2 - wd2) * rimShade;

        const tempGlow = clamp((localTemp - 0.25) * 0.95, 0.0, 0.78);
        const heat = clamp(
            tempGlow * 0.65 + Math.pow(g.tY, 1.4) * 0.30 + depth * 0.25 + ndotl * 0.14 - 0.12,
            0.0, 0.88
        );
        wr += (wh0 - wr) * heat;
        wg += (wh1 - wg) * heat;
        wb += (wh2 - wb) * heat;

        r += (wr - r) * waxA;
        gr += (wg - gr) * waxA;
        blc += (wb - blc) * waxA;
    }

    if (g.specL > 0.005) {
        r += (255 - r) * g.specL;
        gr += (255 - gr) * g.specL;
        blc += (255 - blc) * g.specL;
    }
    if (g.specR > 0.005) {
        r += (235 - r) * g.specR;
        gr += (248 - gr) * g.specR;
        blc += (255 - blc) * g.specR;
    }
    if (g.wallD > 0.005) {
        r += (12 - r) * g.wallD;
        gr += (16 - gr) * g.wallD;
        blc += (26 - blc) * g.wallD;
    }
    if (g.capSh > 0.005) {
        r += (8 - r) * g.capSh;
        gr += (10 - gr) * g.capSh;
        blc += (18 - blc) * g.capSh;
    }

    const off = g.off;
    if (g.cov >= 0.999) {
        f[off] = Math.round(r);
        f[off + 1] = Math.round(gr);
        f[off + 2] = Math.round(blc);
        f[off + 3] = 255;
    } else {
        const outA = g.cov + g.sa * (1.0 - g.cov);
        if (outA > 0.001) {
            f[off] = Math.round((r * g.cov + g.sr * g.sa * (1.0 - g.cov)) / outA);
            f[off + 1] = Math.round((gr * g.cov + g.sg * g.sa * (1.0 - g.cov)) / outA);
            f[off + 2] = Math.round((blc * g.cov + g.sb * g.sa * (1.0 - g.cov)) / outA);
            f[off + 3] = Math.round(outA * 255);
        }
    }
}

function renderClassicToCache(cache, pal, simBlobs, heaterBoost, waxThreshold) {
    const f = cache.frameBuf;
    f.set(cache.staticBuf);
    const bulbStrength = 0.30 + heaterBoost * 0.24;
    const nBlobs = simBlobs.length;
    const gp = cache.glassPixels;
    const thr = waxThreshold || 0.96;
    const haloLo = thr - 0.31;
    const haloHi = thr + 0.09;
    const edgeSoft = cache.W <= 40 ? 0.34 : 0.14;

    for (let i = 0; i < gp.length; i++) {
        const g = gp[i];
        let field = 0.0, gx = 0.0, gy = 0.0, tempSum = 0.0;
        for (let b = 0; b < nBlobs; b++) {
            const bl = simBlobs[b];
            const ddx = g.dx - bl.x;
            const ddy = g.y - bl.y;
            const d2 = ddx * ddx + ddy * ddy + 0.14;
            const contrib = bl.r2 / d2;
            field += contrib;
            tempSum += contrib * bl.temp;
            const inv = -2.0 * bl.r2 / (d2 * d2);
            gx += ddx * inv;
            gy += ddy * inv;
        }
        shadeGlassPixel(f, g, field, tempSum, gx, gy, pal, bulbStrength, thr, haloLo, haloHi, edgeSoft);
    }
}

function renderFluidToCache(cache, pal, gridF, gridT, gridGx, gridGy, heaterBoost, waxThreshold) {
    const f = cache.frameBuf;
    f.set(cache.staticBuf);
    const bulbStrength = 0.30 + heaterBoost * 0.24;
    const gp = cache.glassPixels;
    const thr = waxThreshold || 0.96;
    const haloLo = thr - 0.31;
    const haloHi = thr + 0.09;
    const edgeSoft = cache.W <= 40 ? 0.34 : 0.14;

    for (let i = 0; i < gp.length; i++) {
        const g = gp[i];
        const field = gridF[g.i00] * g.w00 + gridF[g.i10] * g.w10 + gridF[g.i01] * g.w01 + gridF[g.i11] * g.w11;
        const tempSum = gridT[g.i00] * g.w00 + gridT[g.i10] * g.w10 + gridT[g.i01] * g.w01 + gridT[g.i11] * g.w11;
        const gx = gridGx[g.i00] * g.w00 + gridGx[g.i10] * g.w10 + gridGx[g.i01] * g.w01 + gridGx[g.i11] * g.w11;
        const gy = gridGy[g.i00] * g.w00 + gridGy[g.i10] * g.w10 + gridGy[g.i01] * g.w01 + gridGy[g.i11] * g.w11;
        shadeGlassPixel(f, g, field, tempSum, gx, gy, pal, bulbStrength, thr, haloLo, haloHi, edgeSoft);
    }
}

function renderCfdToCache(cache, pal, cfdBytes, heaterBoost) {
    const f = cache.frameBuf;
    f.set(cache.staticBuf);
    const bulbStrength = 0.30 + heaterBoost * 0.24;
    const gp = cache.glassPixels;
    const wd0 = pal.wax_dark[0], wd1 = pal.wax_dark[1], wd2 = pal.wax_dark[2];
    const wm0 = pal.wax_mid[0], wm1 = pal.wax_mid[1], wm2 = pal.wax_mid[2];
    const wh0 = pal.wax_hot[0], wh1 = pal.wax_hot[1], wh2 = pal.wax_hot[2];

    const phiOff = CFD_HDR_BYTES;
    const tmpOff = CFD_HDR_BYTES + CFD_N;
    const inv255 = 1.0 / 255.0;
    const thr = 0.43;
    const edgeSoft = cache.W <= 40 ? 0.28 : 0.16;

    for (let i = 0; i < gp.length; i++) {
        const g = gp[i];
        const p00 = cfdBytes[phiOff + g.ci00];
        const p10 = cfdBytes[phiOff + g.ci10];
        const p01 = cfdBytes[phiOff + g.ci01];
        const p11 = cfdBytes[phiOff + g.ci11];
        const phi = (p00 * g.cw00 + p10 * g.cw10 + p01 * g.cw01 + p11 * g.cw11) * inv255;

        const bGlow = g.bulb * bulbStrength;
        let r = g.lr + (wh0 - g.lr) * bGlow;
        let gr = g.lg + (wh1 - g.lg) * bGlow;
        let blc = g.lb + (wh2 - g.lb) * bGlow;

        if (phi > 0.12 && phi <= 0.52) {
            const halo = (phi - 0.12) * 0.36;
            r += (wm0 - r) * halo;
            gr += (wm1 - gr) * halo;
            blc += (wm2 - blc) * halo;
        }

        if (phi > thr) {
            const waxA = clamp((phi - thr) / edgeSoft, 0.0, 1.0);
            const t00 = cfdBytes[tmpOff + g.ci00];
            const t10 = cfdBytes[tmpOff + g.ci10];
            const t01 = cfdBytes[tmpOff + g.ci01];
            const t11 = cfdBytes[tmpOff + g.ci11];
            const tNorm = (t00 * g.cw00 + t10 * g.cw10 + t01 * g.cw01 + t11 * g.cw11) * inv255;
            const degC = 20.0 + tNorm * 60.0;
            const localTemp = clamp((degC - 42.0) / 28.0, 0.0, 1.0);

            // Smooth central-difference outward normal from 112x160 phi field
            const gx = (cfdBytes[phiOff + g.ci00 + 1] - cfdBytes[phiOff + g.ci00 - 1]) * inv255;
            const gy = (cfdBytes[phiOff + g.ci00 + CFD_W] - cfdBytes[phiOff + g.ci00 - CFD_W]) * inv255;
            const glen = Math.hypot(gx, gy) + 1e-4;
            const nnx = -gx / glen;
            const nny = -gy / glen; // +1 = pointing straight down toward the bulb!

            // True bottom-bulb vector from (dx, y) toward (0, 32.2)
            const toBx = -g.dx;
            const toBy = 32.2 - g.y;
            const dBulb = Math.hypot(toBx, toBy) + 0.1;
            const ndotb = (nnx * toBx + nny * toBy) / dBulb;
            const atten = (1.35 + heaterBoost * 0.4) / (0.55 + 0.0045 * dBulb * dBulb);
            const botLit = Math.max(0.0, ndotb) * atten;
            const wrapLit = clamp((ndotb + 0.55) / 1.55, 0.0, 1.0) * atten * 0.65;
            const baseGlow = Math.pow(clamp((g.y - 22.0) / 9.5, 0.0, 1.0), 1.5) * 0.72;

            // Thick core vs translucent glowing edge
            const core = clamp((phi - thr) / (1.0 - thr), 0.0, 1.0);
            const midLit = clamp(0.24 + wrapLit * 0.72 + botLit * 0.45 + baseGlow * 0.75 + (1.0 - core) * 0.25, 0.0, 1.0);

            let wr = wd0 * 0.68 + (wm0 - wd0 * 0.68) * midLit;
            let wg = wd1 * 0.68 + (wm1 - wd1 * 0.68) * midLit;
            let wb = wd2 * 0.68 + (wm2 - wd2 * 0.68) * midLit;

            const heat = clamp(
                botLit * 0.62 + baseGlow * 0.65 + wrapLit * 0.28 * localTemp,
                0.0, 0.90
            );
            wr += (wh0 - wr) * heat;
            wg += (wh1 - wg) * heat;
            wb += (wh2 - wb) * heat;

            r += (wr - r) * waxA;
            gr += (wg - gr) * waxA;
            blc += (wb - blc) * waxA;
        }

        if (g.specL > 0.005) {
            r += (255 - r) * g.specL;
            gr += (255 - gr) * g.specL;
            blc += (255 - blc) * g.specL;
        }
        if (g.specR > 0.005) {
            r += (235 - r) * g.specR;
            gr += (248 - gr) * g.specR;
            blc += (255 - blc) * g.specR;
        }
        if (g.wallD > 0.005) {
            r += (12 - r) * g.wallD;
            gr += (16 - gr) * g.wallD;
            blc += (26 - blc) * g.wallD;
        }
        if (g.capSh > 0.005) {
            r += (8 - r) * g.capSh;
            gr += (10 - gr) * g.capSh;
            blc += (18 - blc) * g.capSh;
        }

        const off = g.off;
        if (g.cov >= 0.999) {
            f[off] = Math.round(r);
            f[off + 1] = Math.round(gr);
            f[off + 2] = Math.round(blc);
            f[off + 3] = 255;
        } else {
            const outA = g.cov + g.sa * (1.0 - g.cov);
            if (outA > 0.001) {
                f[off] = Math.round((r * g.cov + g.sr * g.sa * (1.0 - g.cov)) / outA);
                f[off + 1] = Math.round((gr * g.cov + g.sg * g.sa * (1.0 - g.cov)) / outA);
                f[off + 2] = Math.round((blc * g.cov + g.sb * g.sa * (1.0 - g.cov)) / outA);
                f[off + 3] = Math.round(outA * 255);
            }
        }
    }
}

function downsampleRgba(dstBuf, dw, dh, srcBytes, srcOff, sw, sh) {
    if (dw === sw && dh === sh) {
        dstBuf.set(srcBytes.subarray(srcOff, srcOff + sw * sh * 4));
        return;
    }
    const sxStep = sw / dw, syStep = sh / dh;
    for (let dy = 0; dy < dh; dy++) {
        const y0 = Math.floor(dy * syStep);
        const y1 = Math.max(y0 + 1, Math.min(sh, Math.floor((dy + 1) * syStep)));
        for (let dx = 0; dx < dw; dx++) {
            const x0 = Math.floor(dx * sxStep);
            const x1 = Math.max(x0 + 1, Math.min(sw, Math.floor((dx + 1) * sxStep)));
            let r = 0, g = 0, b = 0, a = 0, cnt = 0;
            for (let sy = y0; sy < y1; sy++) {
                let row = srcOff + (sy * sw + x0) * 4;
                for (let sx = x0; sx < x1; sx++) {
                    const pa = srcBytes[row + 3];
                    r += srcBytes[row] * pa;
                    g += srcBytes[row + 1] * pa;
                    b += srcBytes[row + 2] * pa;
                    a += pa;
                    cnt++;
                    row += 4;
                }
            }
            const o = (dy * dw + dx) * 4;
            if (a > 0) {
                dstBuf[o]     = Math.round(r / a);
                dstBuf[o + 1] = Math.round(g / a);
                dstBuf[o + 2] = Math.round(b / a);
                dstBuf[o + 3] = Math.round(a / cnt);
            } else {
                dstBuf[o] = dstBuf[o + 1] = dstBuf[o + 2] = dstBuf[o + 3] = 0;
            }
        }
    }
}

function blit3dToCaches(barCache, bigCache, srcBytes, sw, sh) {
    const srcOff = CFD_HDR_BYTES;
    if (bigCache) {
        downsampleRgba(bigCache.frameBuf, bigCache.W, bigCache.H, srcBytes, srcOff, sw, sh);
    }
    downsampleRgba(barCache.frameBuf, barCache.W, barCache.H, srcBytes, srcOff, sw, sh);
}

class LavaLampApplet extends Applet.Applet {
    constructor(metadata, orientation, panelHeight, instanceId) {
        super(orientation, panelHeight, instanceId);

        this.actor.set_style("padding-left: 1px; padding-right: 1px;");
        this.set_applet_tooltip("MagmaTray — click to open 3D view & controls");

        this._paletteIdx = 0;      // Amethyst (purple) default
        this._mode = "fluid";      // "excessive" (GPU CFD), "fluid" (SPH), or "classic" (5 blobs)
        this._speedVal = 0.28;     // Normal real-lamp crawl
        this._viscVal = 0.50;      // Classic viscosity
        this._sizeVal = 0.85;      // Medium-small default
        this._paused = false;
        this._heaterBoost = 0.0;
        this._floatEnabled = false;
        this._floatUnlocked = false;
        this._simTime = 0.0;
        this._lastTickUs = GLib.get_monotonic_time();
        this._timerId = 0;
        this._hbCounter = 1;
        this._hbTick = 0;

        // GPU CFD (2D & 3D) & Floating window helper state
        this._cfdPid = 0;
        this._cfdLastSeq = -1;
        this._cfdBytes = null;
        this._cfdAvgTemp = 0.0;
        this._cfdMaxTemp = 0.0;
        this._cfdGpuMs = 0.0;

        this._cfd3dPid = 0;
        this._cfd3dLastSeq = -1;
        this._cfd3dBarSeq = -1;
        this._cfd3dBytes = null;
        this._cfd3dW = 210;
        this._cfd3dH = 300;
        this._yaw = 0.0;
        this._pitch = 0.08;
        this._autoSpin = true;
        this._spinDragging = false;
        this._spinMoved = false;
        this._spinStartX = 0;
        this._spinStartY = 0;
        this._spinBaseYaw = 0;
        this._spinBasePitch = 0;

        this._floatPid = 0;
        this._floatSeq = 1;
        this._floatOutBuf = new Uint8Array(16 + 140 * 200 * 4);
        this._floatOutView = new DataView(this._floatOutBuf.buffer);
        this._floatOutView.setUint32(0, FRAME_MAGIC, true);
        this._floatOutView.setUint32(4, 140, true);
        this._floatOutView.setUint32(8, 200, true);

        this._floatOpacity = 1.0;
        this._floatLayer = "above"; // "above" (always on top) or "below" (desktop behind windows)
        this._metalFinish = "silver";
        this._glitterDensity = 0.0;
        this._glitterSize = 0.28; // 0.0 (fine) -> 1.0 (chunky uniform foil hexes)
        this._glitterMode = "custom"; // "custom" | "iridescent"
        this._glitterHex = "#eef3ff";
        this._pauseOnBattery = true;
        this._pauseOnFullscreen = true;
        this._autoPauseReason = null; // null | "battery" | "fullscreen"

        this._loadState();
        this._initClassicPhysics();
        this._initFluidPhysics();

        // Preallocated 70x100 smooth field grid for Fluid SPH rendering
        this._gridF = new Float32Array(GRID_W * GRID_H);
        this._gridT = new Float32Array(GRID_W * GRID_H);
        this._gridGx = new Float32Array(GRID_W * GRID_H);
        this._gridGy = new Float32Array(GRID_W * GRID_H);
        this._sphFx = new Float64Array(SPH_N);
        this._sphFy = new Float64Array(SPH_N);
        this._sphDt = new Float64Array(SPH_N);
        this._sphNb = new Uint8Array(SPH_N);

        // Taskbar drawing area (1x)
        this._height = Math.max(24, Math.round(panelHeight || 40));
        this._width = Math.max(18, Math.round(this._height * 28 / 40));
        this._barArea = new St.DrawingArea({
            width: this._width,
            height: this._height,
            reactive: false,
        });
        this._barArea.connect("repaint", (area) => this._paintCache(area, this._barCache));
        this.actor.add(this._barArea);

        // Big 5x popup (140x200 native pixel-crisp!) + all live controls
        this.menuManager = new PopupMenu.PopupMenuManager(this);
        this.menu = new Applet.AppletPopupMenu(this, orientation);
        this.menuManager.addMenu(this.menu);

        this._bigW = 140;
        this._bigH = 200;
        this._bigCache = null;

        this._swatchBtns = [];
        this._paletteItems = [];
        this._modeItems = [];
        this._floatItem = null;
        this._unlockItem = null;
        this._pauseItem = null;
        this._cfdInfoLbl = null;

        this._buildPopup();
        this._buildContextMenu();

        this._rebuildCaches();
        this._writeCtrlShm();
        if (this._mode === "excessive") this._ensureCfdDaemon();
        if (this._mode === "cfd3d") this._ensureCfd3dDaemon();
        if (this._floatEnabled) this._ensureFloatWindow();
        this._redrawActive();
        this._startTimer();
    }

    _initClassicPhysics() {
        const base = [
            { x: -0.9, y: 27.5, vx: 0.12, vy: -0.4, baseR: 3.35, temp: 0.78, seed: 1.1 },
            { x:  1.4, y: 20.5, vx: -0.1, vy: -0.6, baseR: 2.85, temp: 0.68, seed: 2.7 },
            { x: -1.6, y: 12.0, vx: 0.08, vy:  0.4, baseR: 2.35, temp: 0.25, seed: 4.3 },
            { x:  0.8, y: 16.5, vx: -0.1, vy:  0.2, baseR: 2.05, temp: 0.35, seed: 6.1 },
            { x: -0.3, y: 25.0, vx: 0.05, vy: -0.2, baseR: 2.55, temp: 0.65, seed: 8.5 },
        ];
        this._freeBlobs = base.map((b) => ({ ...b, r: b.baseR, r2: b.baseR * b.baseR }));
        this._poolBlob = { x: 0.0, y: 31.6, baseR: 4.10, r: 4.10, r2: 4.10 * 4.10, temp: 0.92 };
        this._topCapBlob = { x: 0.0, y: 5.7, baseR: 1.65, r: 1.65, r2: 1.65 * 1.65, temp: 0.22 };
        this._allBlobs = [...this._freeBlobs, this._poolBlob, this._topCapBlob];
        this._applyClassicSizes();
    }

    _initFluidPhysics() {
        this._sph = [];
        for (let i = 0; i < SPH_N; i++) {
            let x, y, temp;
            if (i < 18) {
                // Bottom molten puddle with natural slight temperature spread
                x = ((i % 6) - 2.5) * 1.6;
                y = 28.0 + Math.floor(i / 6) * 0.9;
                temp = 0.28 + (i % 5) * 0.09;
            } else if (i < 27) {
                // Mid-rising wax glob
                const a = ((i - 18) / 9) * Math.PI * 2;
                x = -1.6 + Math.cos(a) * 1.2;
                y = 18.0 + Math.sin(a) * 1.2;
                temp = 0.82;
            } else {
                // Top cooling glob
                const a = ((i - 27) / 9) * Math.PI * 2;
                x = 1.4 + Math.cos(a) * 1.1;
                y = 10.5 + Math.sin(a) * 1.1;
                temp = 0.18;
            }
            this._sph.push({ x, y, vx: 0, vy: 0, temp });
        }
    }

    _applyClassicSizes() {
        const m = this._sizeVal;
        for (let i = 0; i < this._freeBlobs.length; i++) {
            const b = this._freeBlobs[i];
            b.r = b.baseR * m;
            b.r2 = b.r * b.r;
        }
        const tm = 0.60 + 0.40 * m;
        this._topCapBlob.r = this._topCapBlob.baseR * tm;
        this._topCapBlob.r2 = this._topCapBlob.r * this._topCapBlob.r;
    }

    _stepClassicPhysics(dt) {
        const h = dt * this._speedVal;
        this._simTime += h;

        const blobs = this._freeBlobs;
        const n = blobs.length;
        const visc = viscParams(this._viscVal);
        const heaterPower = 1.0 + this._heaterBoost * 1.75;

        const poolScale = 0.72 + 0.28 * this._sizeVal;
        const poolR = this._poolBlob.baseR * poolScale + 0.20 * Math.sin(this._simTime * 0.6) + this._heaterBoost * 0.25;
        this._poolBlob.r = poolR;
        this._poolBlob.r2 = poolR * poolR;
        this._poolBlob.temp = Math.min(1.0, 0.88 + this._heaterBoost * 0.12);
        this._topCapBlob.x = Math.sin(this._simTime * 0.28) * 0.35;

        for (let i = 0; i < n; i++) {
            const b = blobs[i];
            const invMass = 2.5 / Math.max(1.3, b.r);

            const yNorm = clamp((b.y - 7.0) / 22.5, 0.0, 1.0);
            const centerFocus = 0.72 + 0.28 * Math.exp(-Math.pow(b.x / 5.0, 2));
            const bottomHeat = Math.pow(yNorm, 3.0) * 0.44 * heaterPower * centerFocus * invMass;
            const topCool = Math.pow(1.0 - yNorm, 3.0) * 0.42 * invMass;
            b.temp = clamp(b.temp + (bottomHeat - topCool) * h, 0.05, 0.95);

            const deltaT = b.temp - 0.50;
            let fy = -Math.sign(deltaT) * Math.pow(Math.abs(deltaT), 0.75) * 18.0;
            let fx = 0.0;

            const hw = glassHw(clamp(b.y, SEAM_TOP_Y, SEAM_BOT_Y));
            if (deltaT > 0.04) {
                fx += -b.x * 0.50;
            } else if (deltaT < -0.04) {
                const dir = b.x >= 0 ? 1 : -1;
                fx += dir * 0.55 * (1.0 - Math.abs(b.x) / Math.max(hw, 1.0));
            }

            fx += Math.sin(this._simTime * 0.65 + b.seed) * 0.80;

            for (let j = 0; j < n; j++) {
                if (i === j) continue;
                const o = blobs[j];
                const ddx = b.x - o.x;
                const ddy = b.y - o.y;
                const dist = Math.hypot(ddx, ddy) + 1e-4;
                const minDist = (b.r + o.r) * (0.82 / Math.sqrt(visc.cohesion));
                const stickDist = (b.r + o.r) * 1.35;
                if (dist < minDist) {
                    const push = ((minDist - dist) / minDist) * 5.2;
                    fx += (ddx / dist) * push;
                    fy += (ddy / dist) * push;
                } else if (dist < stickDist && visc.cohesion > 0.75) {
                    const pull = (1.0 - (dist - minDist) / Math.max(0.1, stickDist - minDist)) * 1.15 * (visc.cohesion - 0.60);
                    fx -= (ddx / dist) * pull;
                    fy -= (ddy / dist) * pull;
                }
            }

            b.vx = (b.vx + fx * h) * Math.exp(-(visc.drag * 1.15) * h);
            b.vy = (b.vy + fy * h) * Math.exp(-visc.drag * h);

            b.x += b.vx * h;
            b.y += b.vy * h;

            const minY = SEAM_TOP_Y + b.r * 0.55 + 0.4;
            const maxY = SEAM_BOT_Y - b.r * 0.45 - 0.2;
            if (b.y < minY) {
                b.y = minY;
                if (b.vy < 0) b.vy *= -0.15;
            } else if (b.y > maxY) {
                b.y = maxY;
                if (b.vy > 0) b.vy *= -0.15;
            }

            const maxX = Math.max(0.5, glassHw(clamp(b.y, SEAM_TOP_Y, SEAM_BOT_Y)) - b.r * 0.52);
            if (b.x > maxX) {
                b.x = maxX;
                if (b.vx > 0) b.vx *= -0.25;
            } else if (b.x < -maxX) {
                b.x = -maxX;
                if (b.vx < 0) b.vx *= -0.25;
            }
        }
    }

    _stepFluidPhysics(dt) {
        const totalH = dt * this._speedVal;
        const sub = totalH * 0.5; // 2 substeps for smooth incompressible SPH
        const pts = this._sph;
        const fx = this._sphFx;
        const fy = this._sphFy;
        const dTemp = this._sphDt;
        const nbCount = this._sphNb;

        const visc = viscParams(this._viscVal);
        const heaterPower = 1.0 + this._heaterBoost * 1.85;
        // Blob size scales particle spacing & cohesion envelope cleanly
        const sizeScale = 0.72 + 0.34 * this._sizeVal;
        const rEq = 1.25 * sizeScale;
        const rCoh = 2.45 * sizeScale;
        const rCoh2 = rCoh * rCoh;
        const cohStrength = 2.6 * visc.cohesion;
        const vBlendBase = lerp(0.25, 0.85, this._viscVal);

        for (let ss = 0; ss < 2; ss++) {
            this._simTime += sub;
            const hotX = Math.sin(this._simTime * 0.19) * 4.4;
            const coolX = Math.cos(this._simTime * 0.17 + 1.3) * 2.1;

            fx.fill(0);
            fy.fill(0);
            dTemp.fill(0);
            nbCount.fill(0);

            for (let i = 0; i < SPH_N; i++) {
                const a = pts[i];
                for (let j = i + 1; j < SPH_N; j++) {
                    const b = pts[j];
                    const dx = b.x - a.x;
                    const dy = b.y - a.y;
                    const d2 = dx * dx + dy * dy;
                    if (d2 > rCoh2 || d2 < 1e-6) continue;
                    nbCount[i]++;
                    nbCount[j]++;
                    const d = Math.sqrt(d2);
                    const nx = dx / d;
                    const ny = dy / d;

                    let fMag = 0.0;
                    if (d < rEq) {
                        const q = (rEq - d) / rEq;
                        fMag = -32.0 * q * q;
                    } else {
                        const u = (d - rEq) / (rCoh - rEq);
                        // Hot plumes tear cleanly away from cool puddle wax
                        const tDiff = Math.abs(a.temp - b.temp);
                        const cohScale = Math.max(0.0, 1.0 - tDiff * 2.6);
                        fMag = cohStrength * cohScale * Math.sin(Math.PI * u);
                    }
                    fx[i] += nx * fMag; fy[i] += ny * fMag;
                    fx[j] -= nx * fMag; fy[j] -= ny * fMag;

                    const w = 1.0 - d / rCoh;
                    const td = (b.temp - a.temp) * 0.14 * w;
                    dTemp[i] += td; dTemp[j] -= td;

                    const vb = vBlendBase * w;
                    const dvx = (b.vx - a.vx) * vb;
                    const dvy = (b.vy - a.vy) * vb;
                    fx[i] += dvx; fy[i] += dvy;
                    fx[j] -= dvx; fy[j] -= dvy;
                }
            }

            // Reabsorb stray 1-2 particle orphans into nearest real wax mass (kills round micro-BBs)
            for (let i = 0; i < SPH_N; i++) {
                if (nbCount[i] <= 1) {
                    const a = pts[i];
                    let bestJ = -1;
                    let bestD2 = 1e9;
                    for (let j = 0; j < SPH_N; j++) {
                        if (j === i || nbCount[j] < 2) continue;
                        const dx = pts[j].x - a.x;
                        const dy = pts[j].y - a.y;
                        const d2 = dx * dx + dy * dy;
                        if (d2 < bestD2) {
                            bestD2 = d2;
                            bestJ = j;
                        }
                    }
                    if (bestJ >= 0 && bestD2 > 1e-4) {
                        const d = Math.sqrt(bestD2);
                        fx[i] += ((pts[bestJ].x - a.x) / d) * 12.0;
                        fy[i] += ((pts[bestJ].y - a.y) / d) * 12.0;
                        dTemp[i] += (pts[bestJ].temp - a.temp) * 0.8;
                    }
                }
            }

            for (let i = 0; i < SPH_N; i++) {
                const p = pts[i];
                const botLayer = clamp((p.y - 26.5) / 3.8, 0.0, 1.0);
                const hotFocus = Math.exp(-Math.pow((p.x - hotX) / 2.2, 2));
                const heat = (botLayer * botLayer) * 1.45 * heaterPower * hotFocus;

                const topLayer = clamp((10.8 - p.y) / 4.4, 0.0, 1.0);
                const coolFocus = Math.exp(-Math.pow((p.x - coolX) / 2.1, 2));
                const cool = (topLayer * topLayer) * 1.35 * coolFocus;

                p.temp = clamp(p.temp + (heat - cool + dTemp[i]) * sub, 0.05, 0.95);

                const dT = p.temp - 0.50;
                fy[i] += -Math.sign(dT) * Math.pow(Math.abs(dT), 0.78) * 26.0;

                const hw = glassHw(clamp(p.y, SEAM_TOP_Y, SEAM_BOT_Y));
                if (dT > 0.10) {
                    fx[i] += (hotX * 0.35 - p.x) * 0.28;
                } else if (dT < -0.10) {
                    fx[i] += (p.x >= 0 ? 1 : -1) * 0.50 * (1.0 - Math.abs(p.x) / Math.max(hw, 1.0));
                }

                p.vx = (p.vx + fx[i] * sub) * Math.exp(-visc.drag * sub);
                p.vy = (p.vy + fy[i] * sub) * Math.exp(-visc.drag * sub);
                p.x += p.vx * sub;
                p.y += p.vy * sub;

                const minY = SEAM_TOP_Y + 0.9;
                const maxY = SEAM_BOT_Y - 0.9;
                if (p.y < minY) { p.y = minY; if (p.vy < 0) p.vy *= -0.15; }
                if (p.y > maxY) { p.y = maxY; if (p.vy > 0) p.vy *= -0.15; }

                const maxX = Math.max(0.6, glassHw(clamp(p.y, SEAM_TOP_Y, SEAM_BOT_Y)) - 0.95);
                if (p.x > maxX) { p.x = maxX; if (p.vx > 0) p.vx *= -0.2; }
                if (p.x < -maxX) { p.x = -maxX; if (p.vx < 0) p.vx *= -0.2; }
            }
        }
    }

    _computeFluidGrid() {
        const gf = this._gridF;
        const gt = this._gridT;
        const ggx = this._gridGx;
        const ggy = this._gridGy;
        gf.fill(0);
        gt.fill(0);
        ggx.fill(0);
        ggy.fill(0);

        const pts = this._sph;
        // Particle visual kernel radius responds cleanly to Blob Size slider
        const pr = 1.07 * (0.62 + 0.44 * this._sizeVal);
        const r2 = pr * pr;
        const rCut = 3.6;
        const rCut2 = rCut * rCut;
        const invRCut2 = 1.0 / rCut2;
        const radX = Math.ceil(rCut * GRID_INV_SX);
        const radY = Math.ceil(rCut * GRID_INV_SY);
        const cx = 14.0;

        // Fast per-particle bounding-box splat onto 70x100 grid with smooth C2 taper
        for (let i = 0; i < SPH_N; i++) {
            const p = pts[i];
            const pxC = (p.x + cx) * GRID_INV_SX;
            const pyC = p.y * GRID_INV_SY;
            const x0 = Math.max(0, Math.floor(pxC - radX));
            const x1 = Math.min(GRID_W - 1, Math.ceil(pxC + radX));
            const y0 = Math.max(10, Math.floor(pyC - radY));
            const y1 = Math.min(84, Math.ceil(pyC + radY));
            const pT = p.temp;
            for (let gy = y0; gy <= y1; gy++) {
                const ddy = (gy + 0.5) * GRID_SY - p.y;
                const ddy2 = ddy * ddy;
                const rowOff = gy * GRID_W;
                for (let gx = x0; gx <= x1; gx++) {
                    const ddx = (gx + 0.5) * GRID_SX - cx - p.x;
                    const dist2 = ddx * ddx + ddy2;
                    if (dist2 >= rCut2) continue;
                    const fade = 1.0 - dist2 * invRCut2;
                    const fade2 = fade * fade;
                    const d2 = dist2 + 0.35;
                    const base = r2 / d2;
                    const c = base * fade2;
                    const idx = rowOff + gx;
                    gf[idx] += c;
                    gt[idx] += c * pT;
                    const inv = -2.0 * (base / d2 * fade2 + 2.0 * base * fade * invRCut2);
                    ggx[idx] += ddx * inv;
                    ggy[idx] += ddy * inv;
                }
            }
        }

        // Soft heated bottom wax rim at the metal seam so the puddle seats cleanly
        for (let gy = 68; gy <= 83; gy++) {
            const y = (gy + 0.5) * GRID_SY;
            const dyB = y - 31.6;
            const dyB2 = dyB * dyB;
            const rowOff = gy * GRID_W;
            for (let gx = 10; gx <= 59; gx++) {
                const dx = (gx + 0.5) * GRID_SX - cx;
                const baseD2 = (dx * 0.45) * (dx * 0.45) + dyB2 + 0.4;
                if (baseD2 < 10.0) {
                    const bc = (1.75 * r2) / baseD2;
                    const idx = rowOff + gx;
                    gf[idx] += bc;
                    gt[idx] += bc * 0.90;
                }
            }
        }
    }

    _stepPhysics(dt) {
        const hadBoost = this._heaterBoost > 0.005;
        if (hadBoost) {
            this._heaterBoost *= Math.exp(-0.45 * dt);
        } else {
            this._heaterBoost = 0.0;
        }
        if (this._mode === "excessive" || this._mode === "cfd3d") {
            if (hadBoost) this._writeCtrlShm();
            return;
        }
        if (this._mode === "fluid") {
            this._stepFluidPhysics(dt);
        } else {
            this._stepClassicPhysics(dt);
        }
    }

    _effectivePaused() {
        return this._paused || this._autoPauseReason !== null;
    }

    _writeCtrlShm() {
        try {
            const cur = PALETTES[this._paletteIdx] || PALETTES[0];
            const payload = JSON.stringify({
                mode: this._mode,
                palette: cur.id,
                waxHex: cur.waxHex || "#ec46f5",
                liqHex: cur.liqHex || "#6c24c6",
                metal: this._metalFinish || "silver",
                glitterDensity: Number(this._glitterDensity.toFixed(2)),
                glitterSize: Number(this._glitterSize.toFixed(2)),
                glitterMode: this._glitterMode || "custom",
                glitterHex: this._glitterHex || "#eef3ff",
                paused: this._effectivePaused(),
                speed: Number(this._speedVal.toFixed(3)),
                visc: Number(this._viscVal.toFixed(3)),
                size: Number(this._sizeVal.toFixed(3)),
                boost: Number(this._heaterBoost.toFixed(3)),
                yaw: Number(this._yaw.toFixed(4)),
                pitch: Number(this._pitch.toFixed(4)),
                autoSpin: this._autoSpin,
                floatEnabled: this._floatEnabled,
                floatUnlocked: this._floatUnlocked,
                floatOpacity: Number(this._floatOpacity.toFixed(2)),
                floatLayer: this._floatLayer,
                hb: this._hbCounter++,
            });
            GLib.file_set_contents(CTRL_SHM, payload);
        } catch (e) {}
    }

    _ensureCfd3dDaemon() {
        if (this._cfd3dPid > 0) return;
        if (!GLib.file_test(CFD3D_BIN, GLib.FileTest.IS_EXECUTABLE)) return;
        try {
            this._writeCtrlShm();
            let [ok, pid] = GLib.spawn_async(
                null,
                [CFD3D_BIN, "--daemon", CFD3D_SHM, CTRL_SHM],
                null,
                GLib.SpawnFlags.DO_NOT_REAP_CHILD,
                null
            );
            if (ok && pid > 0) {
                this._cfd3dPid = pid;
                GLib.child_watch_add(GLib.PRIORITY_DEFAULT, pid, () => {
                    GLib.spawn_close_pid(pid);
                    if (this._cfd3dPid === pid) this._cfd3dPid = 0;
                });
            }
        } catch (e) {
            global.logError("magmatray@whiteaeros spawn cfd3d failed: " + e);
        }
    }

    _stopCfd3dDaemon() {
        this._writeCtrlShm();
        if (this._cfd3dPid > 0) {
            sendTermPid(this._cfd3dPid);
            this._cfd3dPid = 0;
        }
        this._cfd3dBytes = null;
        this._cfd3dLastSeq = -1;
    }

    _readCfd3dBarShm() {
        try {
            if (!GLib.file_test(CFD3D_BAR_SHM, GLib.FileTest.EXISTS)) return false;
            let [ok, bytes] = GLib.file_get_contents(CFD3D_BAR_SHM);
            if (!ok || bytes.length < 16 + 28 * 40 * 4) return false;
            const dv = new DataView(bytes.buffer, bytes.byteOffset, 16);
            if (dv.getUint32(0, true) !== CFD3D_MAGIC) return false;
            const seq = dv.getUint32(12, true);
            if (seq === this._cfd3dBarSeq) return false;
            this._cfd3dBarSeq = seq;
            if (this._barCache.W === 28 && this._barCache.H === 40) {
                this._barCache.frameBuf.set(bytes.subarray(16, 16 + 28 * 40 * 4));
                return true;
            }
            return false;
        } catch (e) {
            return false;
        }
    }

    _readCfd3dShm() {
        try {
            if (!GLib.file_test(CFD3D_SHM, GLib.FileTest.EXISTS)) return false;
            let [ok, bytes] = GLib.file_get_contents(CFD3D_SHM);
            if (!ok || bytes.length < CFD_HDR_BYTES) return false;
            const dv = new DataView(bytes.buffer, bytes.byteOffset, CFD_HDR_BYTES);
            const magic = dv.getUint32(0, true);
            const w = dv.getUint32(8, true);
            const h = dv.getUint32(12, true);
            const seq = dv.getUint32(16, true);
            if (magic !== CFD3D_MAGIC || w < 28 || h < 40 || bytes.length < CFD_HDR_BYTES + w * h * 4) return false;
            this._cfdAvgTemp = dv.getFloat32(20, true);
            this._cfdMaxTemp = dv.getFloat32(24, true);
            this._cfdGpuMs = dv.getFloat32(28, true);
            if (seq === this._cfd3dLastSeq && this._cfd3dBytes) return false;
            this._cfd3dLastSeq = seq;
            this._cfd3dW = w;
            this._cfd3dH = h;
            this._cfd3dBytes = bytes;
            return true;
        } catch (e) {
            return false;
        }
    }

    _ensureCfdDaemon() {
        if (this._cfdPid > 0) return;
        if (!GLib.file_test(CFD_BIN, GLib.FileTest.IS_EXECUTABLE)) return;
        try {
            this._writeCtrlShm();
            let [ok, pid] = GLib.spawn_async(
                null,
                [CFD_BIN, "--daemon", CFD_SHM, CTRL_SHM],
                null,
                GLib.SpawnFlags.DO_NOT_REAP_CHILD,
                null
            );
            if (ok && pid > 0) {
                this._cfdPid = pid;
                GLib.child_watch_add(GLib.PRIORITY_DEFAULT, pid, () => {
                    GLib.spawn_close_pid(pid);
                    if (this._cfdPid === pid) this._cfdPid = 0;
                });
            }
        } catch (e) {
            global.logError("magmatray@whiteaeros spawn cfd failed: " + e);
        }
    }

    _stopCfdDaemon() {
        this._writeCtrlShm();
        if (this._cfdPid > 0) {
            sendTermPid(this._cfdPid);
            this._cfdPid = 0;
        }
        this._cfdBytes = null;
        this._cfdLastSeq = -1;
    }

    _ensureFloatWindow() {
        if (this._floatPid > 0) return;
        if (!GLib.file_test(FLOAT_SCRIPT, GLib.FileTest.EXISTS)) return;
        if (!this._bigCache) {
            this._bigCache = buildSurfaceCache(this._bigW, this._bigH, PALETTES[this._paletteIdx]);
        }
        try {
            this._writeCtrlShm();
            let [ok, pid] = GLib.spawn_async(
                null,
                ["/usr/bin/python3", FLOAT_SCRIPT],
                null,
                GLib.SpawnFlags.DO_NOT_REAP_CHILD,
                null
            );
            if (ok && pid > 0) {
                this._floatPid = pid;
                GLib.child_watch_add(GLib.PRIORITY_DEFAULT, pid, () => {
                    GLib.spawn_close_pid(pid);
                    if (this._floatPid === pid) this._floatPid = 0;
                });
            }
        } catch (e) {
            global.logError("magmatray@whiteaeros spawn float failed: " + e);
        }
    }

    _stopFloatWindow() {
        this._floatUnlocked = false;
        this._writeCtrlShm();
        if (this._floatPid > 0) {
            sendTermPid(this._floatPid);
            this._floatPid = 0;
        }
        if (!(this.menu && this.menu.isOpen)) {
            this._bigCache = null;
        }
    }

    _readCfdShm() {
        try {
            if (!GLib.file_test(CFD_SHM, GLib.FileTest.EXISTS)) return false;
            let [ok, bytes] = GLib.file_get_contents(CFD_SHM);
            if (!ok || bytes.length < CFD_HDR_BYTES + CFD_N * 2) return false;
            const dv = new DataView(bytes.buffer, bytes.byteOffset, CFD_HDR_BYTES);
            const magic = dv.getUint32(0, true);
            const w = dv.getUint32(8, true);
            const h = dv.getUint32(12, true);
            const seq = dv.getUint32(16, true);
            if (magic !== CFD_MAGIC || w !== CFD_W || h !== CFD_H) return false;
            this._cfdAvgTemp = dv.getFloat32(40, true);
            this._cfdMaxTemp = dv.getFloat32(44, true);
            this._cfdGpuMs = dv.getFloat32(48, true);
            if (seq === this._cfdLastSeq && this._cfdBytes) return false;
            this._cfdLastSeq = seq;
            this._cfdBytes = bytes;
            return true;
        } catch (e) {
            return false;
        }
    }

    _publishFloatFrame() {
        if (!this._floatEnabled || !this._bigCache) return;
        try {
            this._floatOutView.setUint32(12, this._floatSeq++, true);
            this._floatOutBuf.set(this._bigCache.frameBuf, 16);
            GLib.file_set_contents(FRAME_SHM, this._floatOutBuf);
        } catch (e) {}
    }

    _buildPopup() {
        let topBox = new St.BoxLayout({
            vertical: true,
            style: "padding: 10px 18px 6px 18px; spacing: 8px; min-width: 220px;",
        });

        // Interactive lamp preview: quick click pulses heater; drag spins/tilts in 3D mode!
        let lampBin = new St.Bin({
            reactive: true,
            can_focus: true,
            x_align: St.Align.MIDDLE,
        });
        this._bigArea = new St.DrawingArea({
            width: this._bigW,
            height: this._bigH,
            reactive: false,
        });
        this._bigArea.connect("repaint", (area) => {
            if (this._bigCache) this._paintCache(area, this._bigCache);
        });
        lampBin.set_child(this._bigArea);
        lampBin.connect("button-press-event", (_actor, ev) => {
            if (ev.get_button() !== 1) return Clutter.EVENT_PROPAGATE;
            let [sx, sy] = ev.get_coords();
            this._spinDragging = true;
            this._spinMoved = false;
            this._spinStartX = sx;
            this._spinStartY = sy;
            this._spinBaseYaw = this._yaw;
            this._spinBasePitch = this._pitch;
            return Clutter.EVENT_STOP;
        });
        lampBin.connect("motion-event", (_actor, ev) => {
            if (!this._spinDragging) return Clutter.EVENT_PROPAGATE;
            let [sx, sy] = ev.get_coords();
            let dx = sx - this._spinStartX;
            let dy = sy - this._spinStartY;
            if (Math.hypot(dx, dy) > 4.0) this._spinMoved = true;
            if (this._mode === "cfd3d" && this._spinMoved) {
                this._yaw = this._spinBaseYaw - dx * 0.024;
                this._pitch = clamp(this._spinBasePitch + dy * 0.012, -0.42, 0.42);
                this._writeCtrlShm();
            }
            return Clutter.EVENT_STOP;
        });
        lampBin.connect("button-release-event", (_actor, ev) => {
            if (ev.get_button() !== 1) return Clutter.EVENT_PROPAGATE;
            const wasClick = this._spinDragging && !this._spinMoved;
            this._spinDragging = false;
            if (wasClick) this._pulseHeater();
            return Clutter.EVENT_STOP;
        });
        lampBin.connect("leave-event", () => {
            this._spinDragging = false;
            return Clutter.EVENT_PROPAGATE;
        });
        topBox.add(lampBin, { x_fill: false, x_align: St.Align.MIDDLE });

        // Theme swatches row (dynamically synced with user's editable theme list)
        this._swatchRow = new St.BoxLayout({ style: "spacing: 8px; padding-top: 2px;" });
        topBox.add(this._swatchRow, { x_fill: false, x_align: St.Align.MIDDLE });

        // Active theme name + clear "Edit themes..." button
        let themeRow = new St.BoxLayout({ style: "spacing: 8px; padding-top: 2px;" });
        this._themeNameLbl = new St.Label({
            text: "Amethyst",
            style: "font-size: 11px; color: #d8cee8; padding-top: 2px;",
        });
        themeRow.add(this._themeNameLbl);
        const themeBtnStyle = "font-size: 10.5px; color: #efe8ff; background-color: rgba(188,78,255,0.24); border: 1px solid rgba(188,78,255,0.48); border-radius: 5px; padding: 2px 9px;";
        let editThemesBtn = new St.Button({ style: themeBtnStyle, reactive: true, can_focus: true });
        editThemesBtn.set_child(new St.Label({ text: "Edit themes..." }));
        editThemesBtn.connect("clicked", () => this._openThemePicker());
        themeRow.add(editThemesBtn);
        topBox.add(themeRow, { x_fill: false, x_align: St.Align.MIDDLE });

        // Live GPU CFD telemetry line (visible in 2D & 3D GPU CFD modes)
        this._cfdInfoLbl = new St.Label({
            text: "",
            style: "font-size: 10px; color: #a99bc2;",
        });
        topBox.add(this._cfdInfoLbl, { x_fill: false, x_align: St.Align.MIDDLE });

        // 3D turntable controls row (visible only in 3D CFD mode)
        const spinPill = "font-size: 10.5px; color: #e2daf0; background-color: rgba(255,255,255,0.09); border-radius: 5px; padding: 2px 8px;";
        this._spinRow = new St.BoxLayout({ style: "spacing: 6px;" });
        this._autoSpinBtn = new St.Button({ style: spinPill, reactive: true, can_focus: true });
        this._autoSpinLbl = new St.Label({ text: "Auto-spin: On" });
        this._autoSpinBtn.set_child(this._autoSpinLbl);
        this._autoSpinBtn.connect("clicked", () => this._toggleAutoSpin());
        this._spinRow.add(this._autoSpinBtn);

        let resetViewBtn = new St.Button({ style: spinPill, reactive: true, can_focus: true });
        resetViewBtn.set_child(new St.Label({ text: "Reset view" }));
        resetViewBtn.connect("clicked", () => this._resetView3d());
        this._spinRow.add(resetViewBtn);
        topBox.add(this._spinRow, { x_fill: false, x_align: St.Align.MIDDLE });

        let topSection = new PopupMenu.PopupMenuSection();
        topSection.actor.add_child(topBox);
        this.menu.addMenuItem(topSection);

        // Clean expandable dropdown list for Simulation Mode (pick directly, no cycling!)
        this._popupModeSub = new PopupMenu.PopupSubMenuMenuItem("Mode: 3D Two-Phase (GPU)");
        this._popupModeItems = [];
        MODES.forEach((m) => {
            let item = new PopupMenu.PopupMenuItem(m.label);
            item.setShowDot(m.id === this._mode);
            item.connect("activate", () => {
                this._setMode(m.id);
                this._popupModeSub.menu.close(true);
            });
            this._popupModeSub.menu.addMenuItem(item);
            this._popupModeItems.push(item);
        });
        this.menu.addMenuItem(this._popupModeSub);
        this._rebuildThemeSwatches();

        this.menu.addMenuItem(new PopupMenu.PopupSeparatorMenuItem());

        // Live sliders (click-drag OR scroll wheel!) for Blob Size, Viscosity, Speed
        const addSliderGroup = (initialNorm, onChange) => {
            let lblItem = new PopupMenu.PopupBaseMenuItem({ reactive: false, activate: false });
            let lbl = new St.Label({ style: "font-size: 11px; color: #cbc2d8;" });
            lblItem.addActor(lbl, { span: -1, expand: true });
            this.menu.addMenuItem(lblItem);

            let slider = new PopupMenu.PopupSliderMenuItem(clamp(initialNorm, 0, 1));
            slider.connect("value-changed", (_s, val) => onChange(val));
            slider.connect("drag-end", () => this._saveState());
            this.menu.addMenuItem(slider);
            return { lbl, slider };
        };

        const sizeGroup = addSliderGroup(
            (this._sizeVal - SIZE_MIN) / (SIZE_MAX - SIZE_MIN),
            (norm) => {
                this._sizeVal = lerp(SIZE_MIN, SIZE_MAX, norm);
                this._applyClassicSizes();
                this._writeCtrlShm();
                this._updateControlsUi();
                this._redrawActive();
            }
        );
        this._sizeLbl = sizeGroup.lbl;

        const viscGroup = addSliderGroup(
            (this._viscVal - VISC_MIN) / (VISC_MAX - VISC_MIN),
            (norm) => {
                this._viscVal = lerp(VISC_MIN, VISC_MAX, norm);
                this._writeCtrlShm();
                this._updateControlsUi();
                this._redrawActive();
            }
        );
        this._viscLbl = viscGroup.lbl;

        const speedGroup = addSliderGroup(
            (this._speedVal - SPEED_MIN) / (SPEED_MAX - SPEED_MIN),
            (norm) => {
                this._speedVal = lerp(SPEED_MIN, SPEED_MAX, norm);
                this._writeCtrlShm();
                this._updateControlsUi();
            }
        );
        this._speedLbl = speedGroup.lbl;

        // Glass translucency slider (10% - 100%: keeps metal cap, base & wax blobs 100% solid in 3D!)
        const opGroup = addSliderGroup(
            (this._floatOpacity - 0.10) / 0.90,
            (norm) => {
                this._floatOpacity = lerp(0.10, 1.0, norm);
                this._writeCtrlShm();
                this._updateControlsUi();
            }
        );
        this._opacityLbl = opGroup.lbl;

        // Floating glitter density slider (0% = Off, 100% = full suspended 3D flakes)
        const glitGroup = addSliderGroup(
            this._glitterDensity,
            (norm) => {
                this._glitterDensity = clamp(norm, 0.0, 1.0);
                this._writeCtrlShm();
                this._updateControlsUi();
            }
        );
        this._glitterLbl = glitGroup.lbl;
        this._glitterSlider = glitGroup.slider;

        // Bottom action pills row 1: Pulse Heater + Pause/Resume
        let actionBox = new St.BoxLayout({ style: "padding: 4px 14px 4px 14px; spacing: 8px;" });
        const pillStyle = "font-size: 11px; color: #e2daf0; background-color: rgba(255,255,255,0.09); border-radius: 6px; padding: 4px 10px;";

        let heatBtn = new St.Button({ style: pillStyle, reactive: true, can_focus: true });
        this._heatBtnLbl = new St.Label({ text: "Pulse heater" });
        heatBtn.set_child(this._heatBtnLbl);
        heatBtn.connect("clicked", () => this._pulseHeater());
        actionBox.add(heatBtn, { expand: true, x_fill: true });

        let pauseBtn = new St.Button({ style: pillStyle, reactive: true, can_focus: true });
        this._pauseBtnLbl = new St.Label({ text: "Pause" });
        pauseBtn.set_child(this._pauseBtnLbl);
        pauseBtn.connect("clicked", () => this._togglePause());
        actionBox.add(pauseBtn, { expand: true, x_fill: true });

        // Bottom action pills row 2: Floating window + Move/resize
        let floatBox = new St.BoxLayout({ style: "padding: 2px 14px 4px 14px; spacing: 8px;" });

        this._floatBtn = new St.Button({ style: pillStyle, reactive: true, can_focus: true });
        this._floatBtnLbl = new St.Label({ text: "Float: Off" });
        this._floatBtn.set_child(this._floatBtnLbl);
        this._floatBtn.connect("clicked", () => this._toggleFloat());
        floatBox.add(this._floatBtn, { expand: true, x_fill: true });

        this._unlockBtn = new St.Button({ style: pillStyle, reactive: true, can_focus: true });
        this._unlockBtnLbl = new St.Label({ text: "Move / resize" });
        this._unlockBtn.set_child(this._unlockBtnLbl);
        this._unlockBtn.connect("clicked", () => this._toggleFloatUnlock());
        floatBox.add(this._unlockBtn, { expand: true, x_fill: true });

        // Bottom action pills row 3: Layer toggle (Always on top vs Desktop behind windows)
        let layerBox = new St.BoxLayout({ style: "padding: 2px 14px 8px 14px; spacing: 8px;" });
        this._layerBtn = new St.Button({ style: pillStyle, reactive: true, can_focus: true });
        this._layerBtnLbl = new St.Label({ text: "Layer: On top" });
        this._layerBtn.set_child(this._layerBtnLbl);
        this._layerBtn.connect("clicked", () => this._toggleFloatLayer());
        layerBox.add(this._layerBtn, { expand: true, x_fill: true });

        let actSection = new PopupMenu.PopupMenuSection();
        actSection.actor.add_child(actionBox);
        actSection.actor.add_child(floatBox);
        actSection.actor.add_child(layerBox);
        this.menu.addMenuItem(actSection);

        this._updateControlsUi();

        this.menu.connect("open-state-changed", (_menu, isOpen) => {
            if (isOpen) {
                if (!this._bigCache) {
                    this._bigCache = buildSurfaceCache(this._bigW, this._bigH, PALETTES[this._paletteIdx]);
                }
                this._redrawActive();
                this._updateControlsUi();
            } else if (!this._floatEnabled) {
                this._bigCache = null;
            }
        });
    }

    _setMode(modeId) {
        if (this._mode === modeId) return;
        const prev = this._mode;
        this._mode = modeId;
        this._cfdAvgTemp = 0.0;
        this._saveState();
        this._writeCtrlShm();
        if (prev === "excessive") this._stopCfdDaemon();
        if (prev === "cfd3d") this._stopCfd3dDaemon();
        if (this._mode === "excessive") this._ensureCfdDaemon();
        if (this._mode === "cfd3d") this._ensureCfd3dDaemon();
        this._updateControlsUi();
        this._redrawActive();
    }

    _toggleAutoSpin() {
        this._autoSpin = !this._autoSpin;
        this._saveState();
        this._writeCtrlShm();
        this._updateControlsUi();
    }

    _resetView3d() {
        this._yaw = 0.0;
        this._pitch = 0.08;
        this._writeCtrlShm();
    }

    _cycleMode() {
        const idx = MODES.findIndex((m) => m.id === this._mode);
        const next = MODES[(idx + 1) % MODES.length];
        this._setMode(next.id);
    }

    _toggleFloat() {
        this._floatEnabled = !this._floatEnabled;
        if (!this._floatEnabled) {
            this._floatUnlocked = false;
            this._stopFloatWindow();
        } else {
            this._ensureFloatWindow();
        }
        this._saveState();
        this._writeCtrlShm();
        this._updateControlsUi();
        this._redrawActive();
    }

    _toggleFloatUnlock() {
        if (!this._floatEnabled) {
            this._floatEnabled = true;
            this._ensureFloatWindow();
        }
        this._floatUnlocked = !this._floatUnlocked;
        this._writeCtrlShm();
        this._updateControlsUi();
    }

    _toggleFloatLayer() {
        this._floatLayer = (this._floatLayer === "below") ? "above" : "below";
        this._saveState();
        this._writeCtrlShm();
        this._updateControlsUi();
    }

    _setMetalFinish(metalId) {
        if (!METALS.some((m) => m.id === metalId)) return;
        this._metalFinish = metalId;
        this._saveState();
        this._writeCtrlShm();
        this._updateControlsUi();
    }

    _glitterStyleLabel() {
        if (this._glitterMode === "iridescent") return "Iridescent";
        const hx = (this._glitterHex || "#eef3ff").toLowerCase();
        const preset = GLITTER_STYLES.find((g) => g.mode === "custom" && g.hex.toLowerCase() === hx);
        return preset ? preset.label : hx;
    }

    _setGlitterPreset(styleObj) {
        this._glitterMode = styleObj.mode;
        this._glitterHex = styleObj.hex;
        if (this._glitterDensity < 0.05) {
            this._glitterDensity = 0.45;
            if (this._glitterSlider) this._glitterSlider.setValue(this._glitterDensity);
        }
        this._saveState();
        this._writeCtrlShm();
        this._updateControlsUi();
    }

    _checkAutoPause() {
        let nextReason = null;
        if (this._pauseOnFullscreen && hasFullscreenWindow()) {
            nextReason = "fullscreen";
        } else if (this._pauseOnBattery && isRunningOnBattery()) {
            nextReason = "battery";
        }
        if (nextReason !== this._autoPauseReason) {
            this._autoPauseReason = nextReason;
            this._writeCtrlShm();
            this._updateControlsUi();
        }
    }

    _rebuildThemeSwatches() {
        if (!this._swatchRow) return;
        this._swatchRow.destroy_all_children();
        this._swatchBtns = [];
        const maxShow = Math.min(PALETTES.length, 9);
        for (let idx = 0; idx < maxShow; idx++) {
            const sw = new St.Button({ reactive: true, can_focus: true });
            sw.connect("clicked", () => this._setPalette(idx));
            this._swatchRow.add(sw);
            this._swatchBtns.push(sw);
        }
    }

    _rebuildContextColorMenu() {
        if (!this._colorSub) return;
        this._colorSub.menu.removeAll();
        this._paletteItems = [];
        PALETTES.forEach((p, idx) => {
            let item = new PopupMenu.PopupMenuItem(p.name);
            item.setShowDot(idx === this._paletteIdx);
            item.connect("activate", () => this._setPalette(idx));
            this._colorSub.menu.addMenuItem(item);
            this._paletteItems.push(item);
        });
        this._colorSub.menu.addMenuItem(new PopupMenu.PopupSeparatorMenuItem());
        let pickItem = new PopupMenu.PopupMenuItem("Edit / manage themes...");
        pickItem.connect("activate", () => this._openThemePicker());
        this._colorSub.menu.addMenuItem(pickItem);
    }

    _openThemePicker() {
        // Persist current themes first, then close the Cinnamon popup BEFORE launching GTK
        // so Cinnamon drops its modal grab and the Theme Manager receives focus immediately!
        this._saveState();
        if (this.menu && this.menu.isOpen) {
            this.menu.close(false);
        }
        if (this._applet_context_menu && this._applet_context_menu.isOpen) {
            this._applet_context_menu.close(false);
        }
        GLib.timeout_add(GLib.PRIORITY_DEFAULT, 60, () => {
            try {
                GLib.spawn_async(null, ["/usr/bin/python3", THEME_SCRIPT], null, GLib.SpawnFlags.SEARCH_PATH, null);
            } catch (e) {
                global.logError("magmatray@whiteaeros spawn theme picker failed: " + e);
            }
            return GLib.SOURCE_REMOVE;
        });
    }

    _pollThemeReq() {
        if (!GLib.file_test(THEME_REQ_SHM, GLib.FileTest.EXISTS)) return;
        try {
            let [ok, bytes] = GLib.file_get_contents(THEME_REQ_SHM);
            try { GLib.unlink(THEME_REQ_SHM); } catch (e) {}
            if (!ok) return;
            let req = JSON.parse(imports.byteArray.toString(bytes));
            if (Array.isArray(req.themes) && req.themes.length > 0) {
                const nextPals = [];
                for (let i = 0; i < req.themes.length; i++) {
                    const t = req.themes[i];
                    if (t && typeof t.waxHex === "string" && typeof t.liqHex === "string") {
                        nextPals.push(makePaletteEntry(
                            String(t.id || ("theme-" + i)),
                            String(t.name || ("Theme " + (i + 1))),
                            t.waxHex,
                            t.liqHex
                        ));
                    }
                }
                if (nextPals.length > 0) {
                    PALETTES = nextPals;
                    const idx = (typeof req.activeIdx === "number")
                        ? Math.max(0, Math.min(PALETTES.length - 1, Math.round(req.activeIdx)))
                        : 0;
                    if (typeof req.metalFinish === "string" && METALS.some((m) => m.id === req.metalFinish)) {
                        this._metalFinish = req.metalFinish;
                    }
                    if (req.glitterMode === "iridescent" || req.glitterMode === "custom") {
                        this._glitterMode = req.glitterMode;
                    }
                    if (typeof req.glitterHex === "string" && /^#[0-9a-fA-F]{6}$/.test(req.glitterHex.trim())) {
                        this._glitterHex = req.glitterHex.trim().toLowerCase();
                    }
                    if (typeof req.glitterSize === "number" && !isNaN(req.glitterSize)) {
                        this._glitterSize = clamp(req.glitterSize, 0.0, 1.0);
                    }
                    this._rebuildThemeSwatches();
                    this._rebuildContextColorMenu();
                    this._setPalette(idx);
                }
            }
        } catch (e) {}
    }

    _setPalette(idx) {
        this._paletteIdx = Math.max(0, Math.min(PALETTES.length - 1, idx));
        this._paletteItems.forEach((it, j) => it.setShowDot(j === this._paletteIdx));
        this._saveState();
        this._writeCtrlShm();
        this._rebuildCaches();
        this._updateControlsUi();
        this._redrawActive();
    }

    _pulseHeater() {
        if (this._paused) this._togglePause();
        this._heaterBoost = Math.min(2.2, this._heaterBoost + 1.15);
        this._writeCtrlShm();
        this._updateControlsUi();
    }

    _togglePause() {
        this._paused = !this._paused;
        this._writeCtrlShm();
        this._updateControlsUi();
    }

    _updateControlsUi() {
        const curPal = PALETTES[this._paletteIdx] || PALETTES[0];
        this._swatchBtns.forEach((btn, idx) => {
            const p = PALETTES[idx];
            if (!p) return;
            const border = idx === this._paletteIdx ? "2px solid #ffffff" : "1px solid rgba(255,255,255,0.24)";
            btn.set_style(
                "width: 18px; height: 18px; border-radius: 9px; " +
                "background-color: " + p.swatch + "; border: " + border + ";"
            );
        });
        if (this._themeNameLbl) this._themeNameLbl.set_text(curPal.name);
        const curM = MODES.find((m) => m.id === this._mode) || MODES[0];
        if (this._popupModeSub) this._popupModeSub.label.set_text("Mode: " + curM.short);
        if (this._popupModeItems) {
            this._popupModeItems.forEach((it, j) => it.setShowDot(MODES[j].id === this._mode));
        }
        this._modeItems.forEach((it, j) => it.setShowDot(MODES[j].id === this._mode));
        if (this._cfdInfoLbl) {
            if (this._autoPauseReason) {
                const why = this._autoPauseReason === "battery" ? "on battery" : "fullscreen app";
                this._cfdInfoLbl.set_text("Auto-paused (" + why + ") · 0% GPU");
                this._cfdInfoLbl.show();
            } else if (this._mode === "excessive" || this._mode === "cfd3d") {
                const tag = this._mode === "cfd3d" ? "3D GPU · Drag to spin · " : "2D GPU · ";
                if (this._cfdAvgTemp > 1.0) {
                    this._cfdInfoLbl.set_text(
                        tag + this._cfdAvgTemp.toFixed(1) + "°C · " + this._cfdGpuMs.toFixed(1) + " ms"
                    );
                } else {
                    this._cfdInfoLbl.set_text(tag + "warming up...");
                }
                this._cfdInfoLbl.show();
            } else {
                this._cfdInfoLbl.hide();
            }
        }
        if (this._spinRow) {
            this._spinRow.visible = (this._mode === "cfd3d");
        }
        const spinOff = "font-size: 10.5px; color: #e2daf0; background-color: rgba(255,255,255,0.09); border-radius: 5px; padding: 2px 8px;";
        const spinOn  = "font-size: 10.5px; color: #ffffff; background-color: rgba(188,78,255,0.38); border: 1px solid rgba(188,78,255,0.65); border-radius: 5px; padding: 1px 8px;";
        if (this._autoSpinBtn) this._autoSpinBtn.set_style(this._autoSpin ? spinOn : spinOff);
        if (this._autoSpinLbl) this._autoSpinLbl.set_text(this._autoSpin ? "Auto-spin: On" : "Auto-spin: Off");
        if (this._sizeLbl) this._sizeLbl.set_text("Blob size: " + Math.round(this._sizeVal * 100) + "%");
        if (this._viscLbl) this._viscLbl.set_text("Viscosity: " + Math.round(this._viscVal * 100) + "%");
        if (this._speedLbl) this._speedLbl.set_text("Speed: " + this._speedVal.toFixed(2) + "×");
        if (this._opacityLbl) this._opacityLbl.set_text("Glass opacity: " + Math.round(this._floatOpacity * 100) + "%");
        if (this._glitterLbl) {
            const gp = Math.round(this._glitterDensity * 100);
            this._glitterLbl.set_text(gp <= 0 ? "Glitter: Off" : ("Glitter: " + gp + "% (" + this._glitterStyleLabel() + ")"));
        }
        if (this._pauseBtnLbl) this._pauseBtnLbl.set_text(this._paused ? "Resume" : "Pause");
        if (this._pauseItem) this._pauseItem.label.set_text(this._paused ? "Resume" : "Pause");
        if (this._heatBtnLbl) this._heatBtnLbl.set_text(this._heaterBoost > 0.35 ? "Heating..." : "Pulse heater");

        const pillOff = "font-size: 11px; color: #e2daf0; background-color: rgba(255,255,255,0.09); border-radius: 6px; padding: 4px 10px;";
        const pillOn  = "font-size: 11px; color: #ffffff; background-color: rgba(188,78,255,0.38); border: 1px solid rgba(188,78,255,0.65); border-radius: 6px; padding: 3px 10px;";
        if (this._floatBtn) this._floatBtn.set_style(this._floatEnabled ? pillOn : pillOff);
        if (this._floatBtnLbl) this._floatBtnLbl.set_text(this._floatEnabled ? "Float: On" : "Float: Off");
        if (this._unlockBtn) {
            this._unlockBtn.set_style(this._floatUnlocked ? pillOn : pillOff);
            this._unlockBtn.visible = this._floatEnabled;
        }
        if (this._unlockBtnLbl) this._unlockBtnLbl.set_text(this._floatUnlocked ? "Lock (ghost)" : "Move / resize");
        if (this._layerBtn) {
            this._layerBtn.set_style(this._floatLayer === "below" ? pillOn : pillOff);
            this._layerBtn.visible = this._floatEnabled;
        }
        if (this._layerBtnLbl) {
            this._layerBtnLbl.set_text(this._floatLayer === "below" ? "Layer: Desktop (behind)" : "Layer: Always on top");
        }
        if (this._metalItems) {
            this._metalItems.forEach((it, j) => it.setShowDot(METALS[j].id === this._metalFinish));
        }
        if (this._glitterItems) {
            const hx = (this._glitterHex || "#eef3ff").toLowerCase();
            this._glitterItems.forEach((it, j) => {
                const st = GLITTER_STYLES[j];
                const match = (st.mode === "iridescent")
                    ? (this._glitterMode === "iridescent")
                    : (this._glitterMode !== "iridescent" && st.hex.toLowerCase() === hx);
                it.setShowDot(match);
            });
        }
        if (this._layerItem) {
            this._layerItem.label.set_text(this._floatLayer === "below" ? "Keep floating lamp on top" : "Pin floating lamp behind windows");
            this._layerItem.actor.visible = this._floatEnabled;
        }
        if (this._batItem) this._batItem.setToggleState(this._pauseOnBattery);
        if (this._fsItem) this._fsItem.setToggleState(this._pauseOnFullscreen);
        if (this._floatItem) this._floatItem.label.set_text(this._floatEnabled ? "Hide floating lamp" : "Float lamp on desktop");
        if (this._unlockItem) {
            this._unlockItem.label.set_text(this._floatUnlocked ? "Lock floating lamp (click-through)" : "Move / resize floating lamp");
            this._unlockItem.actor.visible = this._floatEnabled;
        }
    }

    _loadState() {
        try {
            if (GLib.file_test(STATE_PATH, GLib.FileTest.EXISTS)) {
                let [ok, bytes] = GLib.file_get_contents(STATE_PATH);
                if (ok) {
                    let data = JSON.parse(imports.byteArray.toString(bytes));
                    if (Array.isArray(data.themes) && data.themes.length > 0) {
                        const loaded = [];
                        for (let i = 0; i < data.themes.length; i++) {
                            const t = data.themes[i];
                            if (t && typeof t.waxHex === "string" && typeof t.liqHex === "string") {
                                loaded.push(makePaletteEntry(
                                    String(t.id || ("theme-" + i)),
                                    String(t.name || ("Theme " + (i + 1))),
                                    t.waxHex,
                                    t.liqHex
                                ));
                            }
                        }
                        if (loaded.length > 0) PALETTES = loaded;
                    }
                    let pi = PALETTES.findIndex((p) => p.id === data.palette);
                    if (pi >= 0) this._paletteIdx = pi;
                    else if (typeof data.themeIdx === "number" && data.themeIdx >= 0 && data.themeIdx < PALETTES.length) {
                        this._paletteIdx = data.themeIdx;
                    }
                    if (MODES.some((m) => m.id === data.mode)) {
                        this._mode = data.mode;
                    }
                    if (typeof data.speedVal === "number" && !isNaN(data.speedVal)) {
                        this._speedVal = clamp(data.speedVal, SPEED_MIN, SPEED_MAX);
                    }
                    if (typeof data.viscVal === "number" && !isNaN(data.viscVal)) {
                        this._viscVal = clamp(data.viscVal, VISC_MIN, VISC_MAX);
                    }
                    if (typeof data.sizeVal === "number" && !isNaN(data.sizeVal)) {
                        this._sizeVal = clamp(data.sizeVal, SIZE_MIN, SIZE_MAX);
                    }
                    if (typeof data.floatEnabled === "boolean") {
                        this._floatEnabled = data.floatEnabled;
                    }
                    if (typeof data.autoSpin === "boolean") {
                        this._autoSpin = data.autoSpin;
                    }
                    if (typeof data.floatOpacity === "number" && !isNaN(data.floatOpacity)) {
                        this._floatOpacity = clamp(data.floatOpacity, 0.10, 1.0);
                    }
                    if (data.floatLayer === "above" || data.floatLayer === "below") {
                        this._floatLayer = data.floatLayer;
                    }
                    if (typeof data.metalFinish === "string" && METALS.some((m) => m.id === data.metalFinish)) {
                        this._metalFinish = data.metalFinish;
                    }
                    if (typeof data.glitterDensity === "number" && !isNaN(data.glitterDensity)) {
                        this._glitterDensity = clamp(data.glitterDensity, 0.0, 1.0);
                    }
                    if (typeof data.glitterSize === "number" && !isNaN(data.glitterSize)) {
                        this._glitterSize = clamp(data.glitterSize, 0.0, 1.0);
                    }
                    if (data.glitterMode === "iridescent" || data.glitterMode === "custom") {
                        this._glitterMode = data.glitterMode;
                    }
                    if (typeof data.glitterHex === "string" && /^#[0-9a-fA-F]{6}$/.test(data.glitterHex.trim())) {
                        this._glitterHex = data.glitterHex.trim().toLowerCase();
                    }
                    if (typeof data.pauseOnBattery === "boolean") {
                        this._pauseOnBattery = data.pauseOnBattery;
                    }
                    if (typeof data.pauseOnFullscreen === "boolean") {
                        this._pauseOnFullscreen = data.pauseOnFullscreen;
                    }
                }
            }
        } catch (e) {}
    }

    _saveState() {
        try {
            const cur = PALETTES[this._paletteIdx] || PALETTES[0];
            let payload = JSON.stringify({
                palette: cur.id,
                themeIdx: this._paletteIdx,
                themes: PALETTES.map((p) => ({ id: p.id, name: p.name, waxHex: p.waxHex, liqHex: p.liqHex })),
                mode: this._mode,
                speedVal: Number(this._speedVal.toFixed(3)),
                viscVal: Number(this._viscVal.toFixed(3)),
                sizeVal: Number(this._sizeVal.toFixed(3)),
                floatEnabled: this._floatEnabled,
                autoSpin: this._autoSpin,
                floatOpacity: Number(this._floatOpacity.toFixed(2)),
                floatLayer: this._floatLayer,
                metalFinish: this._metalFinish,
                glitterDensity: Number(this._glitterDensity.toFixed(2)),
                glitterSize: Number(this._glitterSize.toFixed(2)),
                glitterMode: this._glitterMode,
                glitterHex: this._glitterHex,
                pauseOnBattery: this._pauseOnBattery,
                pauseOnFullscreen: this._pauseOnFullscreen,
            });
            GLib.file_set_contents(STATE_PATH, payload);
        } catch (e) {}
    }

    _buildContextMenu() {
        let modeSub = new PopupMenu.PopupSubMenuMenuItem("Simulation mode");
        MODES.forEach((m) => {
            let item = new PopupMenu.PopupMenuItem(m.label);
            item.setShowDot(m.id === this._mode);
            item.connect("activate", () => this._setMode(m.id));
            modeSub.menu.addMenuItem(item);
            this._modeItems.push(item);
        });
        this._applet_context_menu.addMenuItem(modeSub);

        this._colorSub = new PopupMenu.PopupSubMenuMenuItem("Theme");
        this._rebuildContextColorMenu();
        this._applet_context_menu.addMenuItem(this._colorSub);

        let metalSub = new PopupMenu.PopupSubMenuMenuItem("Cap & base finish");
        this._metalItems = [];
        METALS.forEach((m) => {
            let item = new PopupMenu.PopupMenuItem(m.label);
            item.setShowDot(m.id === this._metalFinish);
            item.connect("activate", () => this._setMetalFinish(m.id));
            metalSub.menu.addMenuItem(item);
            this._metalItems.push(item);
        });
        this._applet_context_menu.addMenuItem(metalSub);

        let glitterSub = new PopupMenu.PopupSubMenuMenuItem("Glitter color");
        this._glitterItems = [];
        GLITTER_STYLES.forEach((g) => {
            let item = new PopupMenu.PopupMenuItem(g.label);
            item.connect("activate", () => this._setGlitterPreset(g));
            glitterSub.menu.addMenuItem(item);
            this._glitterItems.push(item);
        });
        glitterSub.menu.addMenuItem(new PopupMenu.PopupSeparatorMenuItem());
        let customGlitItem = new PopupMenu.PopupMenuItem("Custom glitter color...");
        customGlitItem.connect("activate", () => this._openThemePicker());
        glitterSub.menu.addMenuItem(customGlitItem);
        this._applet_context_menu.addMenuItem(glitterSub);

        let powerSub = new PopupMenu.PopupSubMenuMenuItem("Power saving");
        this._batItem = new PopupMenu.PopupSwitchMenuItem("Auto-pause on battery", this._pauseOnBattery);
        this._batItem.connect("toggled", (_item, state) => {
            this._pauseOnBattery = state;
            this._saveState();
            this._checkAutoPause();
        });
        powerSub.menu.addMenuItem(this._batItem);

        this._fsItem = new PopupMenu.PopupSwitchMenuItem("Pause during fullscreen", this._pauseOnFullscreen);
        this._fsItem.connect("toggled", (_item, state) => {
            this._pauseOnFullscreen = state;
            this._saveState();
            this._checkAutoPause();
        });
        powerSub.menu.addMenuItem(this._fsItem);
        this._applet_context_menu.addMenuItem(powerSub);

        this._floatItem = new PopupMenu.PopupMenuItem("Float lamp on desktop");
        this._floatItem.connect("activate", () => this._toggleFloat());
        this._applet_context_menu.addMenuItem(this._floatItem);

        this._unlockItem = new PopupMenu.PopupMenuItem("Move / resize floating lamp");
        this._unlockItem.connect("activate", () => this._toggleFloatUnlock());
        this._applet_context_menu.addMenuItem(this._unlockItem);

        this._layerItem = new PopupMenu.PopupMenuItem("Pin floating lamp behind windows");
        this._layerItem.connect("activate", () => this._toggleFloatLayer());
        this._applet_context_menu.addMenuItem(this._layerItem);

        let pulseItem = new PopupMenu.PopupMenuItem("Pulse heater");
        pulseItem.connect("activate", () => this._pulseHeater());
        this._applet_context_menu.addMenuItem(pulseItem);

        this._applet_context_menu.addMenuItem(new PopupMenu.PopupSeparatorMenuItem());

        this._pauseItem = new PopupMenu.PopupMenuItem("Pause");
        this._pauseItem.connect("activate", () => this._togglePause());
        this._applet_context_menu.addMenuItem(this._pauseItem);
    }

    on_applet_clicked() {
        this.menu.toggle();
    }

    on_panel_height_changed() {
        let nh = Math.max(24, Math.round(this._panelHeight || 40));
        let nw = Math.max(18, Math.round(nh * 28 / 40));
        if (nh !== this._height || nw !== this._width) {
            this._height = nh;
            this._width = nw;
            this._barArea.set_size(nw, nh);
            this._barCache = buildSurfaceCache(nw, nh, PALETTES[this._paletteIdx]);
            this._redrawActive();
        }
    }

    _rebuildCaches() {
        const pal = PALETTES[this._paletteIdx];
        this._barCache = buildSurfaceCache(this._width, this._height, pal);
        if ((this.menu && this.menu.isOpen) || this._floatEnabled) {
            this._bigCache = buildSurfaceCache(this._bigW, this._bigH, pal);
        } else {
            this._bigCache = null;
        }
    }

    _redrawActive() {
        const pal = PALETTES[this._paletteIdx];
        const thr = viscParams(this._viscVal).threshold;
        const needBig = (this.menu && this.menu.isOpen) || this._floatEnabled;
        if (needBig && !this._bigCache) {
            this._bigCache = buildSurfaceCache(this._bigW, this._bigH, pal);
        }

        if (this._mode === "cfd3d") {
            const popupOpen = Boolean(this.menu && this.menu.isOpen);
            if (popupOpen) {
                // Only read full 3D buffer inside Cinnamon while the 5x popup is actually open!
                // (magmatray_float.py reads $XDG_RUNTIME_DIR/magmatray/3d.bin directly — zero Cinnamon GC load!)
                const gotNew = this._readCfd3dShm();
                if (this._cfd3dBytes && gotNew) {
                    blit3dToCaches(this._barCache, this._bigCache, this._cfd3dBytes, this._cfd3dW, this._cfd3dH);
                    this._barArea.queue_repaint();
                    if (this._bigCache) this._bigArea.queue_repaint();
                }
            } else {
                // Popup closed: read ONLY the tiny 4.4 KB taskbar thumbnail!
                if (this._readCfd3dBarShm()) {
                    this._barArea.queue_repaint();
                }
            }
        } else if (this._mode === "excessive") {
            this._readCfdShm();
            if (this._cfdBytes) {
                renderCfdToCache(this._barCache, pal, this._cfdBytes, this._heaterBoost);
                this._barArea.queue_repaint();
                if (needBig && this._bigCache) {
                    renderCfdToCache(this._bigCache, pal, this._cfdBytes, this._heaterBoost);
                    if (this.menu && this.menu.isOpen) this._bigArea.queue_repaint();
                    if (this._floatEnabled) this._publishFloatFrame();
                }
            }
        } else if (this._mode === "fluid") {
            this._computeFluidGrid();
            renderFluidToCache(this._barCache, pal, this._gridF, this._gridT, this._gridGx, this._gridGy, this._heaterBoost, thr);
            this._barArea.queue_repaint();
            if (needBig && this._bigCache) {
                renderFluidToCache(this._bigCache, pal, this._gridF, this._gridT, this._gridGx, this._gridGy, this._heaterBoost, thr);
                if (this.menu && this.menu.isOpen) this._bigArea.queue_repaint();
                if (this._floatEnabled) this._publishFloatFrame();
            }
        } else {
            renderClassicToCache(this._barCache, pal, this._allBlobs, this._heaterBoost, thr);
            this._barArea.queue_repaint();
            if (needBig && this._bigCache) {
                renderClassicToCache(this._bigCache, pal, this._allBlobs, this._heaterBoost, thr);
                if (this.menu && this.menu.isOpen) this._bigArea.queue_repaint();
                if (this._floatEnabled) this._publishFloatFrame();
            }
        }
        if (this.menu && this.menu.isOpen) {
            if (this._heatBtnLbl) {
                this._heatBtnLbl.set_text(this._heaterBoost > 0.35 ? "Heating..." : "Pulse heater");
            }
            if ((this._mode === "excessive" || this._mode === "cfd3d") && this._cfdInfoLbl && this._cfdAvgTemp > 1.0) {
                const tag = this._mode === "cfd3d" ? "3D GPU · Drag to spin · " : "2D GPU · ";
                this._cfdInfoLbl.set_text(
                    tag + this._cfdAvgTemp.toFixed(1) + "°C · " + this._cfdGpuMs.toFixed(1) + " ms"
                );
            }
        }
    }

    _paintCache(area, cache) {
        const cr = area.get_context();
        try {
            const bytes = GLib.Bytes.new(cache.frameBuf);
            const pb = GdkPixbuf.Pixbuf.new_from_bytes(
                bytes,
                GdkPixbuf.Colorspace.RGB,
                true,
                8,
                cache.W,
                cache.H,
                cache.W * 4
            );
            Gdk.cairo_set_source_pixbuf(cr, pb, 0, 0);
            cr.paint();
        } catch (e) {
            global.logError("magmatray@whiteaeros repaint error: " + e);
        } finally {
            cr.$dispose();
        }
    }

    _startTimer() {
        if (this._timerId) return;
        this._lastTickUs = GLib.get_monotonic_time();
        this._timerId = GLib.timeout_add(GLib.PRIORITY_DEFAULT, 66, () => {
            const nowUs = GLib.get_monotonic_time();
            const dt = clamp((nowUs - this._lastTickUs) * 1e-6, 0.008, 0.080);
            this._lastTickUs = nowUs;

            // Fast live theme-picker sync every ~0.25s + heartbeat every ~1.5s
            if ((this._hbTick % 4) === 0) {
                this._pollThemeReq();
            }
            if ((this._hbTick++ % 22) === 0) {
                this._checkAutoPause();
                if (this._floatUnlocked && GLib.file_test(LOCK_REQ_SHM, GLib.FileTest.EXISTS)) {
                    try { GLib.unlink(LOCK_REQ_SHM); } catch (e) {}
                    this._floatUnlocked = false;
                    this._updateControlsUi();
                }
                if (this._mode === "excessive" || this._mode === "cfd3d" || this._floatEnabled) {
                    this._writeCtrlShm();
                }
                if (this._mode === "excessive" && this._cfdPid === 0) {
                    this._ensureCfdDaemon();
                }
                if (this._mode === "cfd3d" && this._cfd3dPid === 0) {
                    this._ensureCfd3dDaemon();
                }
                if (this._floatEnabled && this._floatPid === 0) {
                    this._ensureFloatWindow();
                }
            }

            if (!this._effectivePaused()) {
                this._stepPhysics(dt);
                this._redrawActive();
            } else if (this._mode === "cfd3d") {
                // Keep reading frame updates while paused so spinning or theme edits refresh immediately!
                this._redrawActive();
            }
            return GLib.SOURCE_CONTINUE;
        });
    }

    on_applet_removed_from_panel() {
        if (this._timerId) {
            GLib.source_remove(this._timerId);
            this._timerId = 0;
        }
        this._stopCfdDaemon();
        this._stopCfd3dDaemon();
        this._stopFloatWindow();
        if (this.menu) {
            try {
                if (this.menuManager) this.menuManager.removeMenu(this.menu);
            } catch (e) {}
            this.menu.destroy();
            this.menu = null;
        }
    }
}

function main(metadata, orientation, panelHeight, instanceId) {
    return new LavaLampApplet(metadata, orientation, panelHeight, instanceId);
}
