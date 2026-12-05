# MagmaTray

A real-time **3D two-phase Navier–Stokes GPU lava lamp** for the Linux Cinnamon panel and desktop.

<p align="center">
  <img src="docs/demo.gif" alt="MagmaTray live 3D two-phase lava lamp simulation" width="240" />
</p>

Most taskbar lava lamps are a handful of 2D metaballs on sine waves. **MagmaTray** runs a live 3D incompressible fluid simulation (both the water and the wax) in headless OpenGL 4.5 compute shaders, raymarches the glass vessel and glowing wax at `210×300`, and streams frames over a private per-user runtime directory (`$XDG_RUNTIME_DIR/magmatray/`) into your Cinnamon panel icon and an optional click-through floating desktop lamp — at ~2–3% CPU while keeping discrete laptop GPUs asleep.

> **Platform note:** Built specifically for **Cinnamon on X11** (Linux Mint, Fedora Cinnamon, Arch Cinnamon, etc.). The panel applet requires Cinnamon, and the click-through floating desktop window uses X11 input-shape regions (Wayland / GNOME / KDE are not supported).

---

## Features

- **Real 3D two-phase fluid physics** — simulates both the surrounding convecting water and the molten paraffin wax with real thermal buoyancy, capillary surface tension, and incompressible pressure wakes.
- **Click-through floating desktop lamp** — pin a transparent, resizable 3D glass lamp anywhere on your desktop with **Glass opacity (10%–100%)** (keeps the metal cap, metal base, and glowing wax blobs 100% solid while making only the tinted glass see-through!) and **Layer (`Always on top` vs `Desktop behind windows`)** controls; clicks pass straight through unless you click **Move / resize**.
- **Full Theme Manager + cap & base finishes** — click **Edit themes...** in the popup to create, rename, edit, replace, or delete any number of wax + liquid color themes with instant live preview, plus switch between **Brushed Silver**, **Matte Black**, **Vintage Brass**, and **Brushed Copper** cap/base finishes.
- **Auto-pause power saving** — automatically drops GPU usage to **0%** when unplugged on battery or when a fullscreen app/game is active (toggleable under right-click → *Power saving*).
- **4 simulation modes (dropdown selectable)** — **3D Two-Phase Fluid (GPU)**, **2D Thermal Plumes (GPU)**, **2D Particle Fluid (CPU)**, and **Classic Metaballs (CPU)**.
- **Hybrid-GPU friendly** — automatically prefers Mesa Intel/AMD integrated graphics on hybrid laptops so NVIDIA dGPUs stay powered down (with automatic fallback on pure-NVIDIA desktops).

<p align="center">
  <img src="docs/palettes.png" alt="MagmaTray built-in themes: Amethyst, Sunset Gold, Emerald Neon, Ruby Ember, Glacier" width="840" />
</p>

---

## How the 3D Engine Works

Instead of faking water drag or scripting blob paths, `magmatray_cfd3d` couples a grid-based fluid solver to Lagrangian wax parcels:

1. **Incompressible Two-Phase Navier–Stokes (`32×48×32` conical vessel grid):**
   - Semi-Lagrangian RK2 advection of mixture velocity and a live 3D water temperature field.
   - Rayleigh–Bénard thermal water convection heated at the bulb base and cooled at the aluminum cap and outer glass walls, forming a slowly precessing 3D overturning roll so rising and sinking blobs naturally pass each other in separate lanes.
   - Variable two-phase viscosity (low-viscosity water + temperature-dependent Arrhenius wax).
   - 3D Young–Laplace Continuum Surface Force ($\mathbf{F} = \sigma \kappa \nabla\phi$) applied before pressure projection so narrowing necks build real capillary pressure jumps and pinch off cleanly.
   - 32-pass Red–Black SOR pressure projection enforcing $\nabla \cdot \mathbf{u} = 0$ inside the sealed conical glass chamber.
2. **Hybrid PIC/FLIP Wax Carrier (`1,024` 3D parcels):**
   - Guarantees exact wax volume conservation forever (blobs never numerically diffuse or dissolve).
   - Exchanges heat with the local 3D water temperature through outer-skin parcels (`1/R` surface-area-to-volume cooling), with a paraffin melt-band density crossover near ~52.5 °C.
3. **Volumetric Raymarcher (`56×84×56` → `210×300` RGBA):**
   - Double-pass separable 3D Gaussian surface smoothing, Snell's-law glass/water entry refraction ($n = 1.333$), bottom-bulb Beer–Lambert subsurface glow, Fresnel glass highlights, glass-only translucency, and analytic anti-aliasing.

---

## Roadmap

- Live desktop background refraction through the curved glass via `XComposite`
- Optional floating glitter particles advected by the live 3D water convection field

---

## Installation (Linux Mint / Cinnamon)

### Prerequisites

On Linux Mint / Ubuntu / Debian:

```bash
sudo apt install build-essential python3-gi gir1.2-gtk-3.0 libegl1 libgl1
```

### Build & Install

```bash
git clone https://github.com/Whiteaeros/MagmaTray.git
cd MagmaTray
./install.sh
```

Then add it to your panel:

1. Right-click your Cinnamon panel → **Applets**
2. Search for **MagmaTray** and click **+**
3. Click the taskbar lamp to open controls, pick a palette, or toggle **Floating Desktop Lamp**

### Uninstall

```bash
./uninstall.sh
# Or also remove saved settings:
./uninstall.sh --purge-config
```

---

## GPU Notes

- On hybrid Intel/AMD + NVIDIA laptops, MagmaTray detects Mesa iGPU render nodes (`/sys/class/drm/renderD*`) and runs on the integrated GPU automatically so your discrete GPU stays asleep (~30 fps, ~3–4% CPU on Intel Raptor Lake iGPU).
- On pure-NVIDIA desktops (no Mesa iGPU node), it automatically uses the system default EGL driver.
- To force the default EGL driver manually, launch with `MAGMATRAY_USE_DEFAULT_EGL=1`.

---

## License

[MIT](LICENSE)
