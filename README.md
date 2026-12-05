# MagmaTray

**A glowing 3D lava lamp that lives in your Linux taskbar — or floats transparently right over your desktop.**

<p align="center">
  <img src="docs/demo.gif" alt="MagmaTray live 3D lava lamp" width="240" />
</p>

No looping video, no pre-baked animation, and no fake bouncing circles. Every blob heats up at the base, swells, pinches off, rises, cools, and drifts back down in real time — and you can drag to spin the bottle in 3D, pulse the heater, match its colors to your desktop, or float a click-through glass lamp anywhere on your screen without getting in the way of your work.

> **Compatibility:** Built for **Cinnamon on X11** (Linux Mint, Fedora Cinnamon, Arch Cinnamon, etc.). Wayland, GNOME, and KDE are not currently supported.

---

<p align="center">
  <img src="docs/palettes.png" alt="MagmaTray built-in themes: Amethyst, Sunset Gold, Emerald Neon, Ruby Ember, Glacier" width="840" />
</p>

## What you can do with it

- **Float it anywhere, click right through it** — Pin a frameless, resizable 3D lamp to any corner of your screen. Mouse clicks pass straight through it unless you click **Move / resize** (drag to move, scroll wheel to resize, right-click to lock back into ghost mode). You can also pin it behind your windows on the desktop.
- **See-through glass, solid wax** — Turn **Glass opacity** down (`10%–100%`) to make only the tinted liquid glass transparent while the metal cap, base, and glowing wax blobs stay solid.
- **Match any desktop theme** — Click **Edit themes...** to create, rename, edit, or replace as many wax + liquid color combinations as you want with instant live preview, and switch the cap & base between **Brushed Silver**, **Matte Black**, **Vintage Brass**, and **Brushed Copper**.
- **Play with the lamp** — Click the taskbar icon to open a 5× interactive view where you can drag to spin/tilt the glass in 3D, click to pulse the bottom heater, or tweak **Blob size**, **Viscosity**, and **Speed** live.
- **Quiet and laptop-friendly** — Uses ~2–3% CPU, automatically stays on integrated graphics on hybrid Intel/AMD + NVIDIA laptops (never wakes your discrete GPU), and automatically pauses to **0% GPU** when you unplug on battery or launch a fullscreen app/game.
- **Four engines to pick from** — Switch anytime from the dropdown between **3D Two-Phase Fluid (GPU)**, **2D Thermal Plumes (GPU)**, **2D Particle Fluid (CPU)**, and **Classic Metaballs (CPU)** if you're on older hardware.

---

## Install (Linux Mint / Cinnamon)

### 1. Prerequisites

On Linux Mint / Ubuntu / Debian:

```bash
sudo apt install build-essential python3-gi gir1.2-gtk-3.0 libegl1 libgl1
```

### 2. Build & Install

```bash
git clone https://github.com/Whiteaeros/MagmaTray.git
cd MagmaTray
./install.sh
```

### 3. Add to your panel

1. Right-click your Cinnamon panel → **Applets**
2. Search for **MagmaTray** and click **+**
3. Click the lamp on your taskbar to open controls, pick a theme, or turn on **Float**

### Uninstall

```bash
./uninstall.sh
# Also remove saved themes & settings:
./uninstall.sh --purge-config
```

---

<details>
<summary><strong>Under the hood (for the physics & graphics nerds)</strong></summary>

Instead of scripted metaballs or faked water drag, `magmatray_cfd3d` runs a live **3D two-phase fluid simulation** (both the surrounding water and the wax) in headless OpenGL 4.5 compute shaders:

- **Incompressible Two-Phase Navier–Stokes (`32×48×32` conical vessel grid):** Semi-Lagrangian RK2 advection of velocity and a live 3D water temperature field, Rayleigh–Bénard water convection with a slowly precessing overturning roll (so rising and sinking blobs naturally pass each other in separate lanes), variable water/wax Arrhenius viscosity, 3D Young–Laplace Continuum Surface Force ($\mathbf{F} = \sigma \kappa \nabla\phi$), and a 32-pass Red–Black SOR pressure projection ($\nabla \cdot \mathbf{u} = 0$) with zero-flux conical walls.
- **Hybrid PIC/FLIP Wax Carrier (`1,024` 3D parcels):** Guarantees exact wax volume conservation (blobs never numerically diffuse or dissolve) with `1/R` surface-area-to-volume heat transfer against the local 3D water temperature and a paraffin melt-band density crossover near ~52.5 °C.
- **Volumetric Raymarcher (`56×84×56` → `210×300` RGBA):** Double-pass separable 3D Gaussian surface smoothing, Snell's-law glass/water entry refraction ($n = 1.333$), bottom-bulb Beer–Lambert subsurface glow, Fresnel glass highlights, per-pixel glass translucency, and analytic anti-aliasing.
- **Zero-copy local IPC & GPU selection:** Streams frames through a private `0700` per-user directory (`$XDG_RUNTIME_DIR/magmatray/`). Auto-detects Intel/AMD Mesa render nodes on hybrid laptops so NVIDIA dGPUs stay asleep, and falls back to default EGL on pure-NVIDIA desktops (override with `MAGMATRAY_USE_DEFAULT_EGL=1`).

</details>

---

## Roadmap

- Live desktop background refraction through the curved glass via `XComposite`
- Optional floating glitter particles carried by the live 3D water currents

## License

[MIT](LICENSE)
