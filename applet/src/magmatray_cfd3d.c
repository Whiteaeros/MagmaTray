/*
 * magmatray_cfd3d.c — True 3D Two-Phase Hybrid Navier-Stokes (Water + Wax) + PIC/FLIP +
 *                    Young-Laplace CSF Thermal Lava Lamp + 210x300 Volumetric Raymarcher
 *                    pinned to low-heat Intel iGPU (Mesa EGL surfaceless, OpenGL 4.5+ Core).
 *
 * Full Two-Phase 3D Fluid Physics:
 *   - Real 3D Incompressible Water + Wax Navier-Stokes Solver on a 32x48x32 conical-vessel grid:
 *     * Semi-Lagrangian momentum & 3D water-temperature advection
 *     * Real Rayleigh-Benard thermal water convection (heated bulb/coil base, cooled cap & glass walls)
 *     * Two-way wax <-> water thermal coupling (hot blobs heat their wakes; cool wall currents cool blobs)
 *     * Two-phase variable viscosity (low-viscosity water + temperature-dependent Arrhenius wax)
 *     * Exact 3D Young-Laplace Continuum Surface Force (F = sigma * kappa * grad(phi)) entering
 *       the pressure projection -> real capillary Laplace pressure jumps in narrowing necks!
 *     * Red-Black SOR pressure projection (div(u) = 0 inside the sealed conical glass vessel)
 *       -> incompressible water displacement automatically carves bulbous "alien head" crowns,
 *          downward shoulder/temple return wakes, and clean Plateau-Rayleigh pinch-offs!
 *   - Hybrid PIC/FLIP Lagrangian Wax Carrier (N = 1,024 3D parcels):
 *     * Exact wax mass & volume conservation forever (blobs never numerically diffuse or dissolve)
 *     * Coupled to the divergence-free 3D fluid grid via blended PIC/FLIP + local SPH spacing
 *     * Real paraffin melt-band density crossover (~52.5 C) + emergent 1/R skin-vs-core cooling
 *     * Real stainless-steel bottom coil wetting
 *   - Approved 56x84x56 double-smoothed glass-silk render volume + 210x300 GPU raymarcher.
 *
 * Build:
 *   gcc -O3 -Wall -Wextra magmatray_cfd3d.c -o magmatray_cfd3d -lm -ldl
 */

#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <signal.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

/* Lagrangian wax carrier parcel count (multiple of 128 for tiled GPU compute) */
#define NPART 1024
#define NGLITTER 384

/* 3D Two-Phase Incompressible Navier-Stokes Fluid Grid (cubic voxels, dx = 0.57) */
#define FX 32
#define FY 48
#define FZ 32
#define FNVOX (FX * FY * FZ)

/* Smooth 3D surface reconstruction grid (rendering only — double Gaussian glass-silk!) */
#define VX 56
#define VY 84
#define VZ 56
#define NVOX (VX * VY * VZ)

/* Native 3D output resolution (streams directly to floating window) */
#define OUT_W 210
#define OUT_H 300
#define OUT_PIX (OUT_W * OUT_H)

#define SHM3D_MAGIC 0x33444C56u /* '3DLV' */

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t width;
    uint32_t height;
    uint32_t frame_seq;
    float avg_wax_temp;
    float max_wax_temp;
    float cur_yaw;
    float cur_pitch;
    float gpu_ms;
    uint32_t reserved[6];
} Shm3DHeader;

#define SHM3D_TOTAL (sizeof(Shm3DHeader) + (size_t)OUT_PIX * 4u)

/* Minimal EGL / GL 4.5 types & dynamic loader */
typedef void *EGLDisplay;
typedef void *EGLConfig;
typedef void *EGLContext;
typedef void *EGLSurface;
typedef int32_t EGLint;
typedef unsigned int EGLenum;
typedef unsigned int EGLBoolean;
#define EGL_NO_DISPLAY ((EGLDisplay)0)
#define EGL_NO_CONTEXT ((EGLContext)0)
#define EGL_NO_SURFACE ((EGLSurface)0)
#define EGL_DEFAULT_DISPLAY ((void *)0)
#define EGL_NONE 0x3038
#define EGL_SURFACE_TYPE 0x3033
#define EGL_PBUFFER_BIT 0x0001
#define EGL_RENDERABLE_TYPE 0x3040
#define EGL_OPENGL_BIT 0x0008
#define EGL_OPENGL_API 0x30A2
#define EGL_CONTEXT_MAJOR_VERSION 0x3098
#define EGL_CONTEXT_MINOR_VERSION 0x30FB
#define EGL_CONTEXT_OPENGL_PROFILE_MASK 0x30FD
#define EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT 0x00000001
#define EGL_PLATFORM_SURFACELESS_MESA 0x31DD

typedef unsigned int GLuint;
typedef int GLint;
typedef unsigned int GLenum;
typedef unsigned int GLbitfield;
typedef int GLsizei;
typedef ptrdiff_t GLsizeiptr;
typedef ptrdiff_t GLintptr;
typedef unsigned char GLubyte;
typedef char GLchar;

#define GL_COMPUTE_SHADER 0x91B9
#define GL_COMPILE_STATUS 0x8B81
#define GL_LINK_STATUS 0x8B82
#define GL_SHADER_STORAGE_BUFFER 0x90D2
#define GL_DYNAMIC_COPY 0x88EA
#define GL_SHADER_STORAGE_BARRIER_BIT 0x00002000
#define GL_BUFFER_UPDATE_BARRIER_BIT 0x00000200
#define GL_RENDERER 0x1F01

static EGLDisplay (*p_eglGetDisplay)(void *);
static EGLDisplay (*p_eglGetPlatformDisplay)(EGLenum, void *, const intptr_t *);
static EGLBoolean (*p_eglInitialize)(EGLDisplay, EGLint *, EGLint *);
static EGLBoolean (*p_eglBindAPI)(EGLenum);
static EGLBoolean (*p_eglChooseConfig)(EGLDisplay, const EGLint *, EGLConfig *, EGLint, EGLint *);
static EGLContext (*p_eglCreateContext)(EGLDisplay, EGLConfig, EGLContext, const EGLint *);
static EGLBoolean (*p_eglMakeCurrent)(EGLDisplay, EGLSurface, EGLSurface, EGLContext);
static EGLBoolean (*p_eglDestroyContext)(EGLDisplay, EGLContext);
static EGLBoolean (*p_eglTerminate)(EGLDisplay);
static void *(*p_eglGetProcAddress)(const char *);

static const GLubyte *(*p_glGetString)(GLenum);
static GLuint (*p_glCreateShader)(GLenum);
static void (*p_glShaderSource)(GLuint, GLsizei, const GLchar *const *, const GLint *);
static void (*p_glCompileShader)(GLuint);
static void (*p_glGetShaderiv)(GLuint, GLenum, GLint *);
static void (*p_glGetShaderInfoLog)(GLuint, GLsizei, GLsizei *, GLchar *);
static GLuint (*p_glCreateProgram)(void);
static void (*p_glAttachShader)(GLuint, GLuint);
static void (*p_glLinkProgram)(GLuint);
static void (*p_glGetProgramiv)(GLuint, GLenum, GLint *);
static void (*p_glGetProgramInfoLog)(GLuint, GLsizei, GLsizei *, GLchar *);
static void (*p_glDeleteShader)(GLuint);
static void (*p_glUseProgram)(GLuint);
static GLint (*p_glGetUniformLocation)(GLuint, const GLchar *);
static void (*p_glUniform1f)(GLint, float);
static void (*p_glUniform1i)(GLint, GLint);
static void (*p_glUniform3f)(GLint, float, float, float);
static void (*p_glGenBuffers)(GLsizei, GLuint *);
static void (*p_glBindBuffer)(GLenum, GLuint);
static void (*p_glBufferData)(GLenum, GLsizeiptr, const void *, GLenum);
static void (*p_glBindBufferBase)(GLenum, GLuint, GLuint);
static void (*p_glGetBufferSubData)(GLenum, GLintptr, GLsizeiptr, void *);
static void (*p_glDispatchCompute)(GLuint, GLuint, GLuint);
static void (*p_glMemoryBarrier)(GLbitfield);
static void (*p_glFinish)(void);

static volatile sig_atomic_t g_running = 1;
static void on_signal(int sig) { (void)sig; g_running = 0; }

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static inline float clampf(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

static inline float lerpf(float a, float b, float t) {
    return a + (b - a) * clampf(t, 0.0f, 1.0f);
}

static inline float glass_hw(float y) {
    if (y <= 29.8f) {
        return lerpf(3.6f, 8.5f, (y - 5.2f) / (29.8f - 5.2f));
    }
    if (y <= 31.2f) {
        float t = clampf((y - 29.8f) / (31.2f - 29.8f), 0.0f, 1.0f);
        return lerpf(8.5f, 8.0f, t * t);
    }
    return lerpf(8.0f, 6.8f, clampf((y - 31.2f) / 1.0f, 0.0f, 1.0f));
}

typedef struct {
    const char *id;
    float liq_center[3], liq_edge[3], liq_top[3];
    float wax_dark[3], wax_mid[3], wax_hot[3];
    float glow[3], base_tint[3];
} Palette;

static const Palette PALETTES[5] = {
    /* 0: Amethyst — deep violet liquid + glowing neon orchid wax */
    { "amethyst", {108/255.f, 36/255.f, 198/255.f}, {42/255.f, 10/255.f, 96/255.f}, {78/255.f, 22/255.f, 156/255.f},
                  {148/255.f, 22/255.f, 168/255.f}, {236/255.f, 70/255.f, 245/255.f}, {255/255.f, 214/255.f, 255/255.f},
                  {188/255.f, 78/255.f, 255/255.f}, {220/255.f, 95/255.f, 245/255.f} },
    /* 1: Sunset Gold — deep indigo-plum liquid + molten amber-gold wax */
    { "sunset",   {52/255.f, 24/255.f, 118/255.f}, {18/255.f, 8/255.f, 48/255.f},  {36/255.f, 16/255.f, 86/255.f},
                  {178/255.f, 72/255.f, 8/255.f},  {255/255.f, 154/255.f, 31/255.f},{255/255.f, 244/255.f, 176/255.f},
                  {255/255.f, 138/255.f, 68/255.f},{240/255.f, 145/255.f, 40/255.f} },
    /* 2: Emerald Neon — midnight ocean teal liquid + electric mint-lime wax */
    { "emerald",  {14/255.f, 76/255.f, 94/255.f},  {5/255.f, 28/255.f, 38/255.f},  {10/255.f, 54/255.f, 68/255.f},
                  {16/255.f, 152/255.f, 82/255.f}, {57/255.f, 245/255.f, 155/255.f},{215/255.f, 255/255.f, 232/255.f},
                  {46/255.f, 224/255.f, 158/255.f},{55/255.f, 232/255.f, 145/255.f} },
    /* 3: Ruby Ember — dark oxblood-violet liquid + hot crimson-coral wax */
    { "ruby",     {78/255.f, 16/255.f, 52/255.f},  {28/255.f, 5/255.f, 20/255.f},  {56/255.f, 11/255.f, 38/255.f},
                  {164/255.f, 16/255.f, 36/255.f}, {255/255.f, 46/255.f, 76/255.f}, {255/255.f, 205/255.f, 168/255.f},
                  {245/255.f, 62/255.f, 96/255.f}, {240/255.f, 52/255.f, 78/255.f} },
    /* 4: Glacier — abyssal cobalt liquid + bright ice-cyan wax */
    { "glacier",  {18/255.f, 54/255.f, 148/255.f}, {6/255.f, 18/255.f, 58/255.f},  {12/255.f, 38/255.f, 108/255.f},
                  {14/255.f, 140/255.f, 188/255.f},{56/255.f, 232/255.f, 255/255.f},{224/255.f, 252/255.f, 255/255.f},
                  {64/255.f, 198/255.f, 255/255.f},{56/255.f, 218/255.f, 245/255.f} },
};

static EGLDisplay g_dpy = EGL_NO_DISPLAY;
static EGLContext g_ctx = EGL_NO_CONTEXT;

static void *load_gl_proc(void *gl_handle, const char *name) {
    void *p = p_eglGetProcAddress ? p_eglGetProcAddress(name) : NULL;
    if (!p && gl_handle) p = dlsym(gl_handle, name);
    if (!p) { fprintf(stderr, "magmatray_cfd3d: missing GL symbol %s\n", name); exit(2); }
    return p;
}

static int has_mesa_igpu_node(void) {
    /* Prefer Intel (0x8086) or AMD (0x1002) Mesa render node on hybrid laptops so discrete GPUs stay asleep */
    for (int id = 128; id < 136; id++) {
        char path[96], buf[32];
        snprintf(path, sizeof(path), "/sys/class/drm/renderD%d/device/vendor", id);
        FILE *f = fopen(path, "r");
        if (!f) continue;
        size_t n = fread(buf, 1, sizeof(buf) - 1, f);
        fclose(f);
        buf[n] = '\0';
        if (strstr(buf, "0x8086") || strstr(buf, "0x1002")) return 1;
    }
    return 0;
}

static void init_headless_gl(void) {
    setenv("EGL_PLATFORM", "surfaceless", 0);
    if (!getenv("MAGMATRAY_USE_DEFAULT_EGL")
        && access("/usr/share/glvnd/egl_vendor.d/50_mesa.json", R_OK) == 0
        && has_mesa_igpu_node()) {
        setenv("__EGL_VENDOR_LIBRARY_FILENAMES", "/usr/share/glvnd/egl_vendor.d/50_mesa.json", 0);
    }

    void *egl_lib = dlopen("libEGL.so.1", RTLD_NOW | RTLD_LOCAL);
    void *gl_lib = dlopen("libGL.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!egl_lib || !gl_lib) { fprintf(stderr, "magmatray_cfd3d: dlopen failed\n"); exit(1); }

    p_eglGetDisplay = dlsym(egl_lib, "eglGetDisplay");
    p_eglGetPlatformDisplay = dlsym(egl_lib, "eglGetPlatformDisplay");
    p_eglInitialize = dlsym(egl_lib, "eglInitialize");
    p_eglBindAPI = dlsym(egl_lib, "eglBindAPI");
    p_eglChooseConfig = dlsym(egl_lib, "eglChooseConfig");
    p_eglCreateContext = dlsym(egl_lib, "eglCreateContext");
    p_eglMakeCurrent = dlsym(egl_lib, "eglMakeCurrent");
    p_eglDestroyContext = dlsym(egl_lib, "eglDestroyContext");
    p_eglTerminate = dlsym(egl_lib, "eglTerminate");
    p_eglGetProcAddress = dlsym(egl_lib, "eglGetProcAddress");

    if (p_eglGetPlatformDisplay)
        g_dpy = p_eglGetPlatformDisplay(EGL_PLATFORM_SURFACELESS_MESA, EGL_DEFAULT_DISPLAY, NULL);
    if (g_dpy == EGL_NO_DISPLAY)
        g_dpy = p_eglGetDisplay(EGL_DEFAULT_DISPLAY);
    EGLint maj = 0, min = 0;
    if (g_dpy == EGL_NO_DISPLAY || !p_eglInitialize(g_dpy, &maj, &min)) exit(1);
    if (!p_eglBindAPI(EGL_OPENGL_API)) exit(1);
    const EGLint cfg_attr[] = { EGL_SURFACE_TYPE, EGL_PBUFFER_BIT, EGL_RENDERABLE_TYPE, EGL_OPENGL_BIT, EGL_NONE };
    EGLConfig cfg = NULL; EGLint ncfg = 0;
    p_eglChooseConfig(g_dpy, cfg_attr, &cfg, 1, &ncfg);
    const EGLint ctx_attr[] = {
        EGL_CONTEXT_MAJOR_VERSION, 4, EGL_CONTEXT_MINOR_VERSION, 5,
        EGL_CONTEXT_OPENGL_PROFILE_MASK, EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT, EGL_NONE
    };
    g_ctx = p_eglCreateContext(g_dpy, cfg, EGL_NO_CONTEXT, ctx_attr);
    if (g_ctx == EGL_NO_CONTEXT || !p_eglMakeCurrent(g_dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, g_ctx)) exit(1);

    p_glGetString = load_gl_proc(gl_lib, "glGetString");
    p_glCreateShader = load_gl_proc(gl_lib, "glCreateShader");
    p_glShaderSource = load_gl_proc(gl_lib, "glShaderSource");
    p_glCompileShader = load_gl_proc(gl_lib, "glCompileShader");
    p_glGetShaderiv = load_gl_proc(gl_lib, "glGetShaderiv");
    p_glGetShaderInfoLog = load_gl_proc(gl_lib, "glGetShaderInfoLog");
    p_glCreateProgram = load_gl_proc(gl_lib, "glCreateProgram");
    p_glAttachShader = load_gl_proc(gl_lib, "glAttachShader");
    p_glLinkProgram = load_gl_proc(gl_lib, "glLinkProgram");
    p_glGetProgramiv = load_gl_proc(gl_lib, "glGetProgramiv");
    p_glGetProgramInfoLog = load_gl_proc(gl_lib, "glGetProgramInfoLog");
    p_glDeleteShader = load_gl_proc(gl_lib, "glDeleteShader");
    p_glUseProgram = load_gl_proc(gl_lib, "glUseProgram");
    p_glGetUniformLocation = load_gl_proc(gl_lib, "glGetUniformLocation");
    p_glUniform1f = load_gl_proc(gl_lib, "glUniform1f");
    p_glUniform1i = load_gl_proc(gl_lib, "glUniform1i");
    p_glUniform3f = load_gl_proc(gl_lib, "glUniform3f");
    p_glGenBuffers = load_gl_proc(gl_lib, "glGenBuffers");
    p_glBindBuffer = load_gl_proc(gl_lib, "glBindBuffer");
    p_glBufferData = load_gl_proc(gl_lib, "glBufferData");
    p_glBindBufferBase = load_gl_proc(gl_lib, "glBindBufferBase");
    p_glGetBufferSubData = load_gl_proc(gl_lib, "glGetBufferSubData");
    p_glDispatchCompute = load_gl_proc(gl_lib, "glDispatchCompute");
    p_glMemoryBarrier = load_gl_proc(gl_lib, "glMemoryBarrier");
    p_glFinish = load_gl_proc(gl_lib, "glFinish");
}

static GLuint compile_cs(const char *src, const char *name) {
    GLuint sh = p_glCreateShader(GL_COMPUTE_SHADER);
    p_glShaderSource(sh, 1, &src, NULL);
    p_glCompileShader(sh);
    GLint ok = 0;
    p_glGetShaderiv(sh, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char log[4096];
        p_glGetShaderInfoLog(sh, sizeof(log), NULL, log);
        fprintf(stderr, "magmatray_cfd3d: shader %s compile error:\n%s\n", name, log);
        exit(3);
    }
    GLuint prog = p_glCreateProgram();
    p_glAttachShader(prog, sh);
    p_glLinkProgram(prog);
    p_glGetProgramiv(prog, GL_LINK_STATUS, &ok);
    if (!ok) {
        char log[4096];
        p_glGetProgramInfoLog(prog, sizeof(log), NULL, log);
        fprintf(stderr, "magmatray_cfd3d: shader %s link error:\n%s\n", name, log);
        exit(3);
    }
    p_glDeleteShader(sh);
    return prog;
}

/* ==================== 3D TWO-PHASE NAVIER-STOKES FLUID SHADERS (32x48x32) ==================== */

/* F1) Clear P2G atomic accumulation buffers on the 32x48x32 fluid grid */
static const char *CS_F_P2G_CLEAR =
"#version 450 core\n"
"layout(local_size_x = 4, local_size_y = 4, local_size_z = 4) in;\n"
"const int X = 32, Y = 48, Z = 32;\n"
"layout(std430, binding = 0) writeonly buffer AccW  { uint accW[]; };\n"
"layout(std430, binding = 1) writeonly buffer AccT  { uint accT[]; };\n"
"layout(std430, binding = 2) writeonly buffer AccVx { int  accVx[]; };\n"
"layout(std430, binding = 3) writeonly buffer AccVy { int  accVy[]; };\n"
"layout(std430, binding = 4) writeonly buffer AccVz { int  accVz[]; };\n"
"void main() {\n"
"    int x = int(gl_GlobalInvocationID.x);\n"
"    int y = int(gl_GlobalInvocationID.y);\n"
"    int z = int(gl_GlobalInvocationID.z);\n"
"    if (x >= X || y >= Y || z >= Z) return;\n"
"    int i = (z * Y + y) * X + x;\n"
"    accW[i] = 0u;\n"
"    accT[i] = 0u;\n"
"    accVx[i] = 0;\n"
"    accVy[i] = 0;\n"
"    accVz[i] = 0;\n"
"}\n";

/* F2) P2G: Splat 1,024 wax parcels (mass, temperature, velocity) onto 32x48x32 fluid grid */
static const char *CS_F_P2G_SPLAT =
"#version 450 core\n"
"layout(local_size_x = 128) in;\n"
"const int N = 1024;\n"
"const int X = 32, Y = 48, Z = 32;\n"
"const float DX = 0.57;\n"
"layout(std430, binding = 0) readonly buffer PosBuf { vec4 posT[]; };\n"
"layout(std430, binding = 1) readonly buffer VelBuf { vec4 velBuf[]; };\n"
"layout(std430, binding = 2) buffer AccW  { uint accW[]; };\n"
"layout(std430, binding = 3) buffer AccT  { uint accT[]; };\n"
"layout(std430, binding = 4) buffer AccVx { int  accVx[]; };\n"
"layout(std430, binding = 5) buffer AccVy { int  accVy[]; };\n"
"layout(std430, binding = 6) buffer AccVz { int  accVz[]; };\n"
"uniform float u_splatR;\n"
"void main() {\n"
"    int id = int(gl_GlobalInvocationID.x);\n"
"    if (id >= N) return;\n"
"    vec4 pT = posT[id];\n"
"    vec3 p = pT.xyz;\n"
"    float T = clamp(pT.w, 20.0, 96.0);\n"
"    vec3 v = clamp(velBuf[id].xyz, vec3(-4.0), vec3(4.0));\n"
"    float R = u_splatR;\n"
"    float R2 = R * R;\n"
"    float invDx = 1.0 / DX;\n"
"    vec3 g = vec3((p.x + 9.12) * invDx - 0.5, (p.y - 4.80) * invDx - 0.5, (p.z + 9.12) * invDx - 0.5);\n"
"    int rad = int(ceil(R * invDx));\n"
"    int x0 = max(0, int(floor(g.x)) - rad), x1 = min(X - 1, int(ceil(g.x)) + rad);\n"
"    int y0 = max(0, int(floor(g.y)) - rad), y1 = min(Y - 1, int(ceil(g.y)) + rad);\n"
"    int z0 = max(0, int(floor(g.z)) - rad), z1 = min(Z - 1, int(ceil(g.z)) + rad);\n"
"    for (int z = z0; z <= z1; z++) {\n"
"        float vz = -9.12 + (float(z) + 0.5) * DX;\n"
"        float dz2 = (vz - p.z) * (vz - p.z);\n"
"        if (dz2 >= R2) continue;\n"
"        for (int y = y0; y <= y1; y++) {\n"
"            float vy = 4.80 + (float(y) + 0.5) * DX;\n"
"            float dyz2 = dz2 + (vy - p.y) * (vy - p.y);\n"
"            if (dyz2 >= R2) continue;\n"
"            for (int x = x0; x <= x1; x++) {\n"
"                float vx = -9.12 + (float(x) + 0.5) * DX;\n"
"                float r2 = dyz2 + (vx - p.x) * (vx - p.x);\n"
"                if (r2 >= R2) continue;\n"
"                float u = 1.0 - r2 / R2;\n"
"                float w = u * u * u;\n"
"                uint wi = uint(w * 2048.0);\n"
"                if (wi > 0u) {\n"
"                    int idx = (z * Y + y) * X + x;\n"
"                    atomicAdd(accW[idx], wi);\n"
"                    atomicAdd(accT[idx], uint(w * T * 64.0));\n"
"                    atomicAdd(accVx[idx], int(round(w * v.x * 2048.0)));\n"
"                    atomicAdd(accVy[idx], int(round(w * v.y * 2048.0)));\n"
"                    atomicAdd(accVz[idx], int(round(w * v.z * 2048.0)));\n"
"                }\n"
"            }\n"
"        }\n"
"    }\n"
"}\n";

/* F3) P2G Resolve: Build two-phase fraction phi, wax temp, and coupled mixture velocity */
static const char *CS_F_P2G_RESOLVE =
"#version 450 core\n"
"layout(local_size_x = 4, local_size_y = 4, local_size_z = 4) in;\n"
"const int X = 32, Y = 48, Z = 32;\n"
"layout(std430, binding = 0) readonly  buffer MaskBuf { uint mask[]; };\n"
"layout(std430, binding = 1) readonly  buffer AccW    { uint accW[]; };\n"
"layout(std430, binding = 2) readonly  buffer AccT    { uint accT[]; };\n"
"layout(std430, binding = 3) readonly  buffer AccVx   { int  accVx[]; };\n"
"layout(std430, binding = 4) readonly  buffer AccVy   { int  accVy[]; };\n"
"layout(std430, binding = 5) readonly  buffer AccVz   { int  accVz[]; };\n"
"layout(std430, binding = 6) buffer           VelCur  { vec4 velCur[]; };\n"
"layout(std430, binding = 7) writeonly buffer VelOld  { vec4 velOld[]; };\n"
"layout(std430, binding = 8) writeonly buffer PhiOut  { float phiOut[]; };\n"
"layout(std430, binding = 9) writeonly buffer WaxTOut { float waxTOut[]; };\n"
"uniform float u_phiScale;\n"
"void main() {\n"
"    int x = int(gl_GlobalInvocationID.x);\n"
"    int y = int(gl_GlobalInvocationID.y);\n"
"    int z = int(gl_GlobalInvocationID.z);\n"
"    if (x >= X || y >= Y || z >= Z) return;\n"
"    int i = (z * Y + y) * X + x;\n"
"    if (mask[i] == 0u) {\n"
"        phiOut[i] = 0.0;\n"
"        waxTOut[i] = 48.0;\n"
"        velCur[i] = vec4(0.0);\n"
"        velOld[i] = vec4(0.0);\n"
"        return;\n"
"    }\n"
"    float w = float(accW[i]) / 2048.0;\n"
"    float phi = clamp(w / max(u_phiScale, 0.2), 0.0, 1.0);\n"
"    float wT = w > 0.004 ? clamp((float(accT[i]) / 64.0) / w, 24.0, 96.0) : 48.0;\n"
"    vec3 uGrid = velCur[i].xyz;\n"
"    if (w > 0.004) {\n"
"        vec3 uWax = vec3(float(accVx[i]), float(accVy[i]), float(accVz[i])) / (2048.0 * w);\n"
"        /* Strong momentum coupling inside wax phase, continuous blend across interface */\n"
"        float couple = clamp(phi * 0.85, 0.0, 0.88);\n"
"        uGrid = mix(uGrid, uWax, couple);\n"
"    }\n"
"    velCur[i] = vec4(uGrid, phi);\n"
"    velOld[i] = vec4(uGrid, phi);\n"
"    phiOut[i] = phi;\n"
"    waxTOut[i] = wT;\n"
"}\n";

/* F4) Separable 1D 3-tap smooth on 32x48x32 phi for silky curvature */
static const char *CS_F_SMOOTH_1D =
"#version 450 core\n"
"layout(local_size_x = 4, local_size_y = 4, local_size_z = 4) in;\n"
"const int X = 32, Y = 48, Z = 32;\n"
"layout(std430, binding = 0) readonly  buffer InBuf  { float inBuf[]; };\n"
"layout(std430, binding = 1) writeonly buffer OutBuf { float outBuf[]; };\n"
"uniform int u_axis;\n"
"int idx(int x, int y, int z) { return (z * Y + y) * X + x; }\n"
"float rd(int x, int y, int z) {\n"
"    x = clamp(x, 0, X-1); y = clamp(y, 0, Y-1); z = clamp(z, 0, Z-1);\n"
"    return inBuf[idx(x, y, z)];\n"
"}\n"
"void main() {\n"
"    int x = int(gl_GlobalInvocationID.x);\n"
"    int y = int(gl_GlobalInvocationID.y);\n"
"    int z = int(gl_GlobalInvocationID.z);\n"
"    if (x >= X || y >= Y || z >= Z) return;\n"
"    int i = idx(x, y, z);\n"
"    float c = inBuf[i], m1, p1;\n"
"    if (u_axis == 0)      { m1 = rd(x-1,y,z); p1 = rd(x+1,y,z); }\n"
"    else if (u_axis == 1) { m1 = rd(x,y-1,z); p1 = rd(x,y+1,z); }\n"
"    else                  { m1 = rd(x,y,z-1); p1 = rd(x,y,z+1); }\n"
"    outBuf[i] = 0.25 * m1 + 0.50 * c + 0.25 * p1;\n"
"}\n";

/* F5) Fluid-grid gradient & unit inward normal on 32x48x32 */
static const char *CS_F_GRAD =
"#version 450 core\n"
"layout(local_size_x = 4, local_size_y = 4, local_size_z = 4) in;\n"
"const int X = 32, Y = 48, Z = 32;\n"
"const float DX = 0.57;\n"
"layout(std430, binding = 0) readonly  buffer PhiIn   { float phiIn[]; };\n"
"layout(std430, binding = 1) writeonly buffer GradOut { vec4 gradOut[]; };\n"
"int idx(int x, int y, int z) { return (z * Y + y) * X + x; }\n"
"float rd(int x, int y, int z) {\n"
"    x = clamp(x, 0, X-1); y = clamp(y, 0, Y-1); z = clamp(z, 0, Z-1);\n"
"    return phiIn[idx(x, y, z)];\n"
"}\n"
"void main() {\n"
"    int x = int(gl_GlobalInvocationID.x);\n"
"    int y = int(gl_GlobalInvocationID.y);\n"
"    int z = int(gl_GlobalInvocationID.z);\n"
"    if (x >= X || y >= Y || z >= Z) return;\n"
"    float inv2dx = 1.0 / (2.0 * DX);\n"
"    vec3 g = vec3(\n"
"        (rd(x+1,y,z) - rd(x-1,y,z)) * inv2dx,\n"
"        (rd(x,y+1,z) - rd(x,y-1,z)) * inv2dx,\n"
"        (rd(x,y,z+1) - rd(x,y,z-1)) * inv2dx\n"
"    );\n"
"    float gm = length(g);\n"
"    vec3 n = gm > 0.04 ? (g / gm) : vec3(0.0);\n"
"    gradOut[idx(x, y, z)] = vec4(n, gm);\n"
"}\n";

/* F6) Exact 3D Young-Laplace CSF Force Field on 32x48x32: F = kappa * gradPhi */
static const char *CS_F_CSF =
"#version 450 core\n"
"layout(local_size_x = 4, local_size_y = 4, local_size_z = 4) in;\n"
"const int X = 32, Y = 48, Z = 32;\n"
"const float DX = 0.57;\n"
"layout(std430, binding = 0) readonly  buffer GradIn { vec4 gradIn[]; };\n"
"layout(std430, binding = 1) writeonly buffer CsfOut { vec4 csfOut[]; };\n"
"layout(std430, binding = 2) readonly  buffer PhiIn  { float phiIn[]; };\n"
"int idx(int x, int y, int z) { return (z * Y + y) * X + x; }\n"
"void main() {\n"
"    int x = int(gl_GlobalInvocationID.x);\n"
"    int y = int(gl_GlobalInvocationID.y);\n"
"    int z = int(gl_GlobalInvocationID.z);\n"
"    if (x >= X || y >= Y || z >= Z) return;\n"
"    int i = idx(x, y, z);\n"
"    if (x <= 1 || x >= X-2 || y <= 1 || y >= Y-2 || z <= 1 || z >= Z-2) {\n"
"        csfOut[i] = vec4(0.0);\n"
"        return;\n"
"    }\n"
"    vec4 cur = gradIn[i];\n"
"    if (cur.w < 0.04) { csfOut[i] = vec4(0.0); return; }\n"
"    float inv2dx = 1.0 / (2.0 * DX);\n"
"    float divN = (gradIn[idx(x+1,y,z)].x - gradIn[idx(x-1,y,z)].x\n"
"                + gradIn[idx(x,y+1,z)].y - gradIn[idx(x,y-1,z)].y\n"
"                + gradIn[idx(x,y,z+1)].z - gradIn[idx(x,y,z-1)].z) * inv2dx;\n"
"    /* Positive kappa drives plump rounding & crisp Plateau-Rayleigh pinch-offs;\n"
"       concave coalescence (kappa < 0) ONLY activates on true wax-wax contact (phi > 0.42)\n"
"       -> ZERO magnetic sideways vacuuming across open water when blobs pass each other! */\n"
"    float contact = smoothstep(0.42, 0.65, phiIn[i]);\n"
"    float kappa = clamp(-divN, -0.55 * contact, 2.60);\n"
"    vec3 fCsf = kappa * cur.xyz * cur.w;\n"
"    float vy = 4.80 + (float(y) + 0.5) * DX;\n"
"    if (vy > 30.6 && fCsf.y < 0.0) {\n"
"        fCsf.y *= smoothstep(31.8, 30.6, vy);\n"
"    }\n"
"    csfOut[i] = vec4(fCsf, kappa);\n"
"}\n";

/* F7) Two-Phase Navier-Stokes Advection + Variable Viscosity + Real Water Thermal Convection +
       Two-Phase Boussinesq Buoyancy + Young-Laplace CSF Force on 32x48x32! */
static const char *CS_F_ADVECT_FORCE =
"#version 450 core\n"
"layout(local_size_x = 4, local_size_y = 4, local_size_z = 4) in;\n"
"const int X = 32, Y = 48, Z = 32;\n"
"const float DX = 0.57;\n"
"layout(std430, binding = 0) readonly  buffer MaskBuf  { uint mask[]; };\n"
"layout(std430, binding = 1) readonly  buffer VelIn    { vec4 velIn[]; };\n"
"layout(std430, binding = 2) writeonly buffer VelOut   { vec4 velOut[]; };\n"
"layout(std430, binding = 3) readonly  buffer WaterTIn { float waterTIn[]; };\n"
"layout(std430, binding = 4) writeonly buffer WaterTOut{ float waterTOut[]; };\n"
"layout(std430, binding = 5) readonly  buffer PhiIn    { float phiIn[]; };\n"
"layout(std430, binding = 6) readonly  buffer WaxTIn   { float waxTIn[]; };\n"
"layout(std430, binding = 7) readonly  buffer CsfIn    { vec4 csfIn[]; };\n"
"uniform float u_dt;\n"
"uniform float u_time;\n"
"uniform float u_gravity;\n"
"uniform float u_sigma;\n"
"uniform float u_nuWater;\n"
"uniform float u_nuWaxHot;\n"
"uniform float u_nuWaxCool;\n"
"uniform float u_boost;\n"
"uniform float u_sizeU;\n"
"\n"
"int idx(int x, int y, int z) { return (z * Y + y) * X + x; }\n"
"float glassR(float y) {\n"
"    if (y <= 29.8) return mix(3.6, 8.5, clamp((y - 5.2) / 24.6, 0.0, 1.0));\n"
"    if (y <= 31.2) {\n"
"        float t = clamp((y - 29.8) / 1.4, 0.0, 1.0);\n"
"        return mix(8.5, 8.0, t * t);\n"
"    }\n"
"    return mix(8.0, 6.8, clamp((y - 31.2) / 1.0, 0.0, 1.0));\n"
"}\n"
"vec3 sampleVel(vec3 g) {\n"
"    g = clamp(g, vec3(0.0), vec3(float(X-1), float(Y-1), float(Z-1)));\n"
"    ivec3 i0 = ivec3(floor(g));\n"
"    ivec3 i1 = min(i0 + 1, ivec3(X-1, Y-1, Z-1));\n"
"    vec3 f = g - vec3(i0);\n"
"    vec3 c00 = mix(velIn[idx(i0.x,i0.y,i0.z)].xyz, velIn[idx(i1.x,i0.y,i0.z)].xyz, f.x);\n"
"    vec3 c10 = mix(velIn[idx(i0.x,i1.y,i0.z)].xyz, velIn[idx(i1.x,i1.y,i0.z)].xyz, f.x);\n"
"    vec3 c01 = mix(velIn[idx(i0.x,i0.y,i1.z)].xyz, velIn[idx(i1.x,i0.y,i1.z)].xyz, f.x);\n"
"    vec3 c11 = mix(velIn[idx(i0.x,i1.y,i1.z)].xyz, velIn[idx(i1.x,i1.y,i1.z)].xyz, f.x);\n"
"    return mix(mix(c00, c10, f.y), mix(c01, c11, f.y), f.z);\n"
"}\n"
"float sampleWT(vec3 g) {\n"
"    g = clamp(g, vec3(0.0), vec3(float(X-1), float(Y-1), float(Z-1)));\n"
"    ivec3 i0 = ivec3(floor(g));\n"
"    ivec3 i1 = min(i0 + 1, ivec3(X-1, Y-1, Z-1));\n"
"    vec3 f = g - vec3(i0);\n"
"    float c00 = mix(waterTIn[idx(i0.x,i0.y,i0.z)], waterTIn[idx(i1.x,i0.y,i0.z)], f.x);\n"
"    float c10 = mix(waterTIn[idx(i0.x,i1.y,i0.z)], waterTIn[idx(i1.x,i1.y,i0.z)], f.x);\n"
"    float c01 = mix(waterTIn[idx(i0.x,i0.y,i1.z)], waterTIn[idx(i1.x,i0.y,i1.z)], f.x);\n"
"    float c11 = mix(waterTIn[idx(i0.x,i1.y,i1.z)], waterTIn[idx(i1.x,i1.y,i1.z)], f.x);\n"
"    return mix(mix(c00, c10, f.y), mix(c01, c11, f.y), f.z);\n"
"}\n"
"void main() {\n"
"    int x = int(gl_GlobalInvocationID.x);\n"
"    int y = int(gl_GlobalInvocationID.y);\n"
"    int z = int(gl_GlobalInvocationID.z);\n"
"    if (x >= X || y >= Y || z >= Z) return;\n"
"    int i = idx(x, y, z);\n"
"    float vx = -9.12 + (float(x) + 0.5) * DX;\n"
"    float vy =  4.80 + (float(y) + 0.5) * DX;\n"
"    float vz = -9.12 + (float(z) + 0.5) * DX;\n"
"    if (mask[i] == 0u) {\n"
"        velOut[i] = vec4(0.0);\n"
"        float ty = clamp((vy - 5.2) / 26.8, 0.0, 1.0);\n"
"        waterTOut[i] = mix(36.0, 54.0, ty);\n"
"        return;\n"
"    }\n"
"    vec3 u0 = velIn[i].xyz;\n"
"    float phi = phiIn[i];\n"
"    float wT = waxTIn[i];\n"
"\n"
"    /* 1) Semi-Lagrangian RK2 midpoint advection of mixture velocity & 3D water temperature */\n"
"    vec3 g0 = vec3(float(x), float(y), float(z));\n"
"    vec3 gMid = g0 - (0.5 * u_dt / DX) * u0;\n"
"    vec3 uMid = sampleVel(gMid);\n"
"    vec3 gBack = g0 - (u_dt / DX) * uMid;\n"
"    vec3 uAdv = sampleVel(gBack);\n"
"    float TwAdv = sampleWT(gBack);\n"
"\n"
"    /* 2) Explicit two-phase variable viscosity Laplacian + water thermal diffusion */\n"
"    vec3 lapU = vec3(0.0);\n"
"    float lapT = 0.0;\n"
"    int nbOpen = 0;\n"
"    const ivec3 offs[6] = ivec3[6](ivec3(1,0,0), ivec3(-1,0,0), ivec3(0,1,0), ivec3(0,-1,0), ivec3(0,0,1), ivec3(0,0,-1));\n"
"    for (int k = 0; k < 6; k++) {\n"
"        ivec3 nb = ivec3(x, y, z) + offs[k];\n"
"        if (nb.x >= 0 && nb.x < X && nb.y >= 0 && nb.y < Y && nb.z >= 0 && nb.z < Z) {\n"
"            int ni = idx(nb.x, nb.y, nb.z);\n"
"            if (mask[ni] != 0u) {\n"
"                lapU += velIn[ni].xyz - u0;\n"
"                lapT += waterTIn[ni] - waterTIn[i];\n"
"                nbOpen++;\n"
"            } else {\n"
"                /* Gentle no-slip drag at glass boundary */\n"
"                lapU += (-0.45 * u0);\n"
"            }\n"
"        }\n"
"    }\n"
"    float invDx2 = 1.0 / (DX * DX);\n"
"    float tHotW = clamp((wT - 42.0) / 28.0, 0.0, 1.0);\n"
"    float nuWax = mix(u_nuWaxCool, u_nuWaxHot, tHotW * tHotW * (3.0 - 2.0 * tHotW));\n"
"    float nuMix = mix(u_nuWater, nuWax, phi);\n"
"    /* Stability guard: keep explicit diffusion factor <= 0.14 */\n"
"    float diffFactor = min(nuMix * u_dt * invDx2, 0.14);\n"
"    vec3 uNew = uAdv + diffFactor * lapU;\n"
"\n"
"    /* 3) Real 3D Water Temperature Field: diffusion + bottom bulb + cool top cap + cool glass walls + wax coupling */\n"
"    float kWaterDiff = min(0.065 * u_dt * invDx2, 0.12);\n"
"    float Tw = TwAdv + kWaterDiff * lapT;\n"
"    float rXZ = length(vec2(vx, vz));\n"
"    float gR = max(0.5, glassR(vy));\n"
"    float rNorm = rXZ / gR;\n"
"\n"
"    /* Bottom bulb/coil heats water at base with a gentle, slowly precessing 3D thermal tilt\n"
"       (triggers the real Rayleigh-Benard Large-Scale Circulation roll in tall cylinders:\n"
"        warm updraft on +roll side, cool downdraft on -roll side -> true counter-current passing!) */\n"
"    float rollAng = u_time * 0.042;\n"
"    vec2 rollDir = vec2(cos(rollAng), sin(rollAng));\n"
"    float sideProj = clamp(dot(vec2(vx, vz), rollDir) / gR, -1.0, 1.0);\n"
"    if (vy > 28.8) {\n"
"        float bW = pow(clamp((vy - 28.8) / 3.1, 0.0, 1.0), 1.2);\n"
"        float tBase = mix(51.0, 66.5, clamp(0.45 + 0.55 * sideProj, 0.0, 1.0) * (1.0 - 0.22 * rNorm)) + u_boost * 6.0;\n"
"        Tw += u_dt * (0.65 * bW) * (tBase - Tw);\n"
"    }\n"
"    /* Top aluminum cap cools upper water (slightly cooler on -roll side -> steers cooled blobs\n"
"       out of the rising lane so they descend cleanly while the next blob rises past them!) */\n"
"    if (vy < 10.2) {\n"
"        float tW = pow(clamp((10.2 - vy) / 4.8, 0.0, 1.0), 1.15);\n"
"        float tCap = mix(37.0, 31.5, clamp(0.5 - 0.5 * sideProj, 0.0, 1.0));\n"
"        Tw += u_dt * (0.50 * tW) * (tCap - Tw);\n"
"    }\n"
"    /* Glass outer wall ambient room cooling (slightly cooler on the -roll side reinforces the 3D roll) */\n"
"    if (rNorm > 0.72) {\n"
"        float wallW = smoothstep(0.72, 1.0, rNorm);\n"
"        float ty = clamp((vy - 5.2) / 26.8, 0.0, 1.0);\n"
"        float tRoomGlass = mix(37.0, 49.0, ty) - 3.0 * clamp(-sideProj, 0.0, 1.0);\n"
"        Tw += u_dt * (0.14 * wallW) * (tRoomGlass - Tw);\n"
"    }\n"
"    /* Two-way wax -> water thermal feedback (rising hot blob warms its wake!) */\n"
"    if (phi > 0.04) {\n"
"        Tw += u_dt * (0.28 * phi) * (wT - Tw);\n"
"    }\n"
"    Tw = clamp(Tw, 30.0, 74.0);\n"
"    waterTOut[i] = Tw;\n"
"\n"
"    /* 4) Real Two-Phase Boussinesq Buoyancy (+y is DOWN in virtual bottle coords!) */\n"
"    float rhoWater = 1.000 - 0.00038 * (Tw - 48.0);\n"
"    float meltBoost = 0.028 * smoothstep(46.0, 62.0, wT);\n"
"    float rhoWax = 1.046 * (1.0 - 0.00115 * (wT - 20.0)) - meltBoost;\n"
"    /* Pure water thermal convection (stronger overturning roll drives real side-by-side passing!)\n"
"       + strong paraffin melt-band wax buoyancy */\n"
"    float buoyWater = u_gravity * 0.95 * (rhoWater - 1.000);\n"
"    float buoyWax   = u_gravity * (rhoWax - rhoWater);\n"
"    float fyBuoy = mix(buoyWater, buoyWax, phi);\n"
"\n"
"    /* 5) Exact 3D Young-Laplace CSF entering Navier-Stokes momentum BEFORE pressure projection!\n"
"       Builds real capillary Laplace pressure jump inside every blob & pinching neck! */\n"
"    vec3 fCsf = (u_sigma * mix(1.08, 0.90, tHotW)) * csfIn[i].xyz;\n"
"\n"
"    /* Subtle viscous drag on pure water so circulation never rings */\n"
"    vec3 acc = vec3(0.0, fyBuoy, 0.0) + fCsf;\n"
"    float aLen = length(acc);\n"
"    if (aLen > 14.0) acc *= (14.0 / aLen);\n"
"    uNew = (uNew + u_dt * acc) * exp(-0.14 * u_dt);\n"
"\n"
"    /* Enforce no-outflow on conical wall before divergence */\n"
"    if (rXZ > gR - 0.45 && rXZ > 0.01) {\n"
"        vec2 nW = vec2(vx, vz) / rXZ;\n"
"        float vn = dot(uNew.xz, nW);\n"
"        if (vn > 0.0) uNew.xz -= vn * nW;\n"
"    }\n"
"    if (vy < 5.7 && uNew.y < 0.0) uNew.y = 0.0;\n"
"    if (vy > 31.6 && uNew.y > 0.0) uNew.y = 0.0;\n"
"\n"
"    float spd = length(uNew);\n"
"    if (spd > 2.2) uNew *= (2.2 / spd);\n"
"    velOut[i] = vec4(uNew, phi);\n"
"}\n";

/* F8) Discrete velocity divergence div(u*) on 32x48x32 with exact zero-flux solid walls */
static const char *CS_F_DIV =
"#version 450 core\n"
"layout(local_size_x = 4, local_size_y = 4, local_size_z = 4) in;\n"
"const int X = 32, Y = 48, Z = 32;\n"
"const float DX = 0.57;\n"
"layout(std430, binding = 0) readonly  buffer MaskBuf { uint mask[]; };\n"
"layout(std430, binding = 1) readonly  buffer VelIn   { vec4 velIn[]; };\n"
"layout(std430, binding = 2) writeonly buffer DivOut  { float divOut[]; };\n"
"int idx(int x, int y, int z) { return (z * Y + y) * X + x; }\n"
"void main() {\n"
"    int x = int(gl_GlobalInvocationID.x);\n"
"    int y = int(gl_GlobalInvocationID.y);\n"
"    int z = int(gl_GlobalInvocationID.z);\n"
"    if (x >= X || y >= Y || z >= Z) return;\n"
"    int i = idx(x, y, z);\n"
"    if (mask[i] == 0u) { divOut[i] = 0.0; return; }\n"
"    /* Face velocities: average of cell and open neighbor, ZERO at solid wall face! */\n"
"    vec3 uC = velIn[i].xyz;\n"
"    float uxP = (x + 1 < X && mask[idx(x+1,y,z)] != 0u) ? 0.5 * (uC.x + velIn[idx(x+1,y,z)].x) : 0.0;\n"
"    float uxM = (x - 1 >= 0 && mask[idx(x-1,y,z)] != 0u) ? 0.5 * (uC.x + velIn[idx(x-1,y,z)].x) : 0.0;\n"
"    float uyP = (y + 1 < Y && mask[idx(x,y+1,z)] != 0u) ? 0.5 * (uC.y + velIn[idx(x,y+1,z)].y) : 0.0;\n"
"    float uyM = (y - 1 >= 0 && mask[idx(x,y-1,z)] != 0u) ? 0.5 * (uC.y + velIn[idx(x,y-1,z)].y) : 0.0;\n"
"    float uzP = (z + 1 < Z && mask[idx(x,y,z+1)] != 0u) ? 0.5 * (uC.z + velIn[idx(x,y,z+1)].z) : 0.0;\n"
"    float uzM = (z - 1 >= 0 && mask[idx(x,y,z-1)] != 0u) ? 0.5 * (uC.z + velIn[idx(x,y,z-1)].z) : 0.0;\n"
"    divOut[i] = ((uxP - uxM) + (uyP - uyM) + (uzP - uzM)) / DX;\n"
"}\n";

/* F9) Red-Black SOR Incompressible Pressure Poisson Solver (in-place, 5-8x faster than Jacobi!)
       Solves: div(grad(p)) = div(u*) / dt with exact Neumann BCs on the conical glass vessel */
static const char *CS_F_SOR =
"#version 450 core\n"
"layout(local_size_x = 4, local_size_y = 4, local_size_z = 4) in;\n"
"const int X = 32, Y = 48, Z = 32;\n"
"const float DX = 0.57;\n"
"layout(std430, binding = 0) readonly buffer MaskBuf { uint mask[]; };\n"
"layout(std430, binding = 1) readonly buffer DivBuf  { float divBuf[]; };\n"
"layout(std430, binding = 2) buffer          Press   { float pBuf[]; };\n"
"uniform int u_color;\n"
"uniform float u_dt;\n"
"uniform float u_omega;\n"
"int idx(int x, int y, int z) { return (z * Y + y) * X + x; }\n"
"void main() {\n"
"    int x = int(gl_GlobalInvocationID.x);\n"
"    int y = int(gl_GlobalInvocationID.y);\n"
"    int z = int(gl_GlobalInvocationID.z);\n"
"    if (x >= X || y >= Y || z >= Z) return;\n"
"    if (((x + y + z) & 1) != u_color) return;\n"
"    int i = idx(x, y, z);\n"
"    if (mask[i] == 0u) { pBuf[i] = 0.0; return; }\n"
"    float pSum = 0.0;\n"
"    float cnt = 0.0;\n"
"    if (x + 1 < X && mask[idx(x+1,y,z)] != 0u) { pSum += pBuf[idx(x+1,y,z)]; cnt += 1.0; }\n"
"    if (x - 1 >= 0 && mask[idx(x-1,y,z)] != 0u) { pSum += pBuf[idx(x-1,y,z)]; cnt += 1.0; }\n"
"    if (y + 1 < Y && mask[idx(x,y+1,z)] != 0u) { pSum += pBuf[idx(x,y+1,z)]; cnt += 1.0; }\n"
"    if (y - 1 >= 0 && mask[idx(x,y-1,z)] != 0u) { pSum += pBuf[idx(x,y-1,z)]; cnt += 1.0; }\n"
"    if (z + 1 < Z && mask[idx(x,y,z+1)] != 0u) { pSum += pBuf[idx(x,y,z+1)]; cnt += 1.0; }\n"
"    if (z - 1 >= 0 && mask[idx(x,y,z-1)] != 0u) { pSum += pBuf[idx(x,y,z-1)]; cnt += 1.0; }\n"
"    if (cnt < 0.5) return;\n"
"    /* rhs = (DX^2 / dt) * div(u*); tiny 0.0004 gauge term prevents constant offset drift in sealed cone */\n"
"    float rhs = (DX * DX / max(u_dt, 1e-4)) * divBuf[i];\n"
"    float pGS = (pSum - rhs) / (cnt + 0.0004);\n"
"    pBuf[i] = mix(pBuf[i], pGS, u_omega);\n"
"}\n";

/* F10) Pressure-Gradient Projection: u_new = u* - dt * grad(p), plus FLIP delta = u_new - u_old */
static const char *CS_F_PROJECT =
"#version 450 core\n"
"layout(local_size_x = 4, local_size_y = 4, local_size_z = 4) in;\n"
"const int X = 32, Y = 48, Z = 32;\n"
"const float DX = 0.57;\n"
"layout(std430, binding = 0) readonly  buffer MaskBuf  { uint mask[]; };\n"
"layout(std430, binding = 1) readonly  buffer PressBuf { float pBuf[]; };\n"
"layout(std430, binding = 2) readonly  buffer VelStar  { vec4 velStar[]; };\n"
"layout(std430, binding = 3) readonly  buffer VelOld   { vec4 velOld[]; };\n"
"layout(std430, binding = 4) writeonly buffer VelOut   { vec4 velOut[]; };\n"
"layout(std430, binding = 5) writeonly buffer VelDelta { vec4 velDelta[]; };\n"
"uniform float u_dt;\n"
"int idx(int x, int y, int z) { return (z * Y + y) * X + x; }\n"
"float glassR(float y) {\n"
"    if (y <= 29.8) return mix(3.6, 8.5, clamp((y - 5.2) / 24.6, 0.0, 1.0));\n"
"    if (y <= 31.2) {\n"
"        float t = clamp((y - 29.8) / 1.4, 0.0, 1.0);\n"
"        return mix(8.5, 8.0, t * t);\n"
"    }\n"
"    return mix(8.0, 6.8, clamp((y - 31.2) / 1.0, 0.0, 1.0));\n"
"}\n"
"void main() {\n"
"    int x = int(gl_GlobalInvocationID.x);\n"
"    int y = int(gl_GlobalInvocationID.y);\n"
"    int z = int(gl_GlobalInvocationID.z);\n"
"    if (x >= X || y >= Y || z >= Z) return;\n"
"    int i = idx(x, y, z);\n"
"    if (mask[i] == 0u) {\n"
"        velOut[i] = vec4(0.0);\n"
"        velDelta[i] = vec4(0.0);\n"
"        return;\n"
"    }\n"
"    float pC = pBuf[i];\n"
"    /* Exact Neumann wall gradient: if neighbor is solid, p_nb = pC */\n"
"    float pXP = (x + 1 < X && mask[idx(x+1,y,z)] != 0u) ? pBuf[idx(x+1,y,z)] : pC;\n"
"    float pXM = (x - 1 >= 0 && mask[idx(x-1,y,z)] != 0u) ? pBuf[idx(x-1,y,z)] : pC;\n"
"    float pYP = (y + 1 < Y && mask[idx(x,y+1,z)] != 0u) ? pBuf[idx(x,y+1,z)] : pC;\n"
"    float pYM = (y - 1 >= 0 && mask[idx(x,y-1,z)] != 0u) ? pBuf[idx(x,y-1,z)] : pC;\n"
"    float pZP = (z + 1 < Z && mask[idx(x,y,z+1)] != 0u) ? pBuf[idx(x,y,z+1)] : pC;\n"
"    float pZM = (z - 1 >= 0 && mask[idx(x,y,z-1)] != 0u) ? pBuf[idx(x,y,z-1)] : pC;\n"
"    vec3 gradP = vec3(pXP - pXM, pYP - pYM, pZP - pZM) / (2.0 * DX);\n"
"    vec4 vs = velStar[i];\n"
"    vec3 uNew = vs.xyz - u_dt * gradP;\n"
"    /* Keep tangential slip clean along conical glass boundary */\n"
"    float vx = -9.12 + (float(x) + 0.5) * DX;\n"
"    float vy =  4.80 + (float(y) + 0.5) * DX;\n"
"    float vz = -9.12 + (float(z) + 0.5) * DX;\n"
"    float gR = max(0.5, glassR(vy));\n"
"    float rXZ = length(vec2(vx, vz));\n"
"    if (rXZ > gR - 0.45 && rXZ > 0.01) {\n"
"        vec2 nW = vec2(vx, vz) / rXZ;\n"
"        float vn = dot(uNew.xz, nW);\n"
"        if (vn > 0.0) uNew.xz -= vn * nW;\n"
"    }\n"
"    if (vy < 5.7 && uNew.y < 0.0) uNew.y = 0.0;\n"
"    if (vy > 31.6 && uNew.y > 0.0) uNew.y = 0.0;\n"
"    float spd = length(uNew);\n"
"    if (spd > 2.2) uNew *= (2.2 / spd);\n"
"    velOut[i] = vec4(uNew, vs.w);\n"
"    velDelta[i] = vec4(uNew - velOld[i].xyz, vs.w);\n"
"}\n";

/* ==================== LAGRANGIAN WAX CARRIER (PIC/FLIP + SPH SPACING + 1/R HEAT) ==================== */

/* P1) Shared-memory tiled 3D SPH Wax Density + Skin Normal (exact skin-vs-core detection!) */
static const char *CS_SPH_DENSITY =
"#version 450 core\n"
"layout(local_size_x = 128) in;\n"
"const int N = 1024;\n"
"layout(std430, binding = 0) readonly  buffer PosIn   { vec4 posT[]; };\n"
"layout(std430, binding = 1) writeonly buffer NormOut { vec4 rhoNorm[]; };\n"
"uniform float u_h;\n"
"shared vec3 shPos[128];\n"
"void main() {\n"
"    int i = int(gl_GlobalInvocationID.x);\n"
"    int lid = int(gl_LocalInvocationID.x);\n"
"    vec3 pi = posT[i].xyz;\n"
"    float h = u_h;\n"
"    float h2 = h * h;\n"
"    float poly6K = 1.56668147 / (h2 * h2 * h2 * h2 * h);\n"
"    float rho = 0.0;\n"
"    vec3 nSum = vec3(0.0);\n"
"    for (int base = 0; base < N; base += 128) {\n"
"        shPos[lid] = posT[base + lid].xyz;\n"
"        barrier();\n"
"        for (int k = 0; k < 128; k++) {\n"
"            vec3 d = pi - shPos[k];\n"
"            float r2 = dot(d, d);\n"
"            if (r2 < h2) {\n"
"                float diff = h2 - r2;\n"
"                float w = poly6K * diff * diff * diff;\n"
"                rho += w;\n"
"                if (r2 > 1e-6) {\n"
"                    nSum += (-6.0 * poly6K * diff * diff) * d;\n"
"                }\n"
"            }\n"
"        }\n"
"        barrier();\n"
"    }\n"
"    rhoNorm[i] = vec4(-nSum * h * 0.55 / max(rho, 0.50), max(rho, 1e-4));\n"
"}\n";

/* P2) Hybrid PIC/FLIP Wax Advection + Local SPH Incompressibility + Real Water Thermal Exchange!
       Notice: ZERO fake stagnation / ZERO fake Bernoulli / ZERO fake swirl hacks —
       the real divergence-free 3D water+wax Navier-Stokes field supplies ALL of it! */
static const char *CS_WAX_FLIP_STEP =
"#version 450 core\n"
"layout(local_size_x = 128) in;\n"
"const int N = 1024;\n"
"const int FX = 32, FY = 48, FZ = 32;\n"
"const float FDX = 0.57;\n"
"layout(std430, binding = 0) readonly  buffer PosIn    { vec4 posIn[]; };\n"
"layout(std430, binding = 1) readonly  buffer VelIn    { vec4 velIn[]; };\n"
"layout(std430, binding = 2) readonly  buffer NormIn   { vec4 rhoNorm[]; };\n"
"layout(std430, binding = 3) writeonly buffer PosOut   { vec4 posOut[]; };\n"
"layout(std430, binding = 4) writeonly buffer VelOut   { vec4 velOut[]; };\n"
"layout(std430, binding = 5) readonly  buffer FluidVel { vec4 fluidVel[]; };\n"
"layout(std430, binding = 6) readonly  buffer FluidDel { vec4 fluidDel[]; };\n"
"layout(std430, binding = 7) readonly  buffer WaterT   { float waterT[]; };\n"
"layout(std430, binding = 8) readonly  buffer FluidCsf { vec4 fluidCsf[]; };\n"
"uniform float u_dt;\n"
"uniform float u_time;\n"
"uniform float u_h;\n"
"uniform float u_rhoRest;\n"
"uniform float u_stiff;\n"
"uniform float u_coh;\n"
"uniform float u_curv;\n"
"uniform float u_viscHot;\n"
"uniform float u_viscCool;\n"
"uniform float u_flipAlpha;\n"
"uniform float u_boost;\n"
"uniform float u_sizeU;\n"
"shared vec4 shPos[128];\n"
"shared vec4 shVel[128];\n"
"shared vec4 shRN[128];\n"
"\n"
"int fidx(int x, int y, int z) { return (z * FY + y) * FX + x; }\n"
"float glassR(float y) {\n"
"    if (y <= 29.8) return mix(3.6, 8.5, clamp((y - 5.2) / 24.6, 0.0, 1.0));\n"
"    if (y <= 31.2) {\n"
"        float t = clamp((y - 29.8) / 1.4, 0.0, 1.0);\n"
"        return mix(8.5, 8.0, t * t);\n"
"    }\n"
"    return mix(8.0, 6.8, clamp((y - 31.2) / 1.0, 0.0, 1.0));\n"
"}\n"
"vec3 worldToGrid(vec3 p) {\n"
"    return clamp(vec3((p.x + 9.12) / FDX - 0.5, (p.y - 4.80) / FDX - 0.5, (p.z + 9.12) / FDX - 0.5),\n"
"                 vec3(0.0), vec3(float(FX-1), float(FY-1), float(FZ-1)));\n"
"}\n"
"vec3 sampleFluidV(vec3 p) {\n"
"    vec3 g = worldToGrid(p);\n"
"    ivec3 i0 = ivec3(floor(g)), i1 = min(i0 + 1, ivec3(FX-1, FY-1, FZ-1));\n"
"    vec3 f = g - vec3(i0);\n"
"    vec3 c00 = mix(fluidVel[fidx(i0.x,i0.y,i0.z)].xyz, fluidVel[fidx(i1.x,i0.y,i0.z)].xyz, f.x);\n"
"    vec3 c10 = mix(fluidVel[fidx(i0.x,i1.y,i0.z)].xyz, fluidVel[fidx(i1.x,i1.y,i0.z)].xyz, f.x);\n"
"    vec3 c01 = mix(fluidVel[fidx(i0.x,i0.y,i1.z)].xyz, fluidVel[fidx(i1.x,i0.y,i1.z)].xyz, f.x);\n"
"    vec3 c11 = mix(fluidVel[fidx(i0.x,i1.y,i1.z)].xyz, fluidVel[fidx(i1.x,i1.y,i1.z)].xyz, f.x);\n"
"    return mix(mix(c00, c10, f.y), mix(c01, c11, f.y), f.z);\n"
"}\n"
"vec3 sampleFluidD(vec3 p) {\n"
"    vec3 g = worldToGrid(p);\n"
"    ivec3 i0 = ivec3(floor(g)), i1 = min(i0 + 1, ivec3(FX-1, FY-1, FZ-1));\n"
"    vec3 f = g - vec3(i0);\n"
"    vec3 c00 = mix(fluidDel[fidx(i0.x,i0.y,i0.z)].xyz, fluidDel[fidx(i1.x,i0.y,i0.z)].xyz, f.x);\n"
"    vec3 c10 = mix(fluidDel[fidx(i0.x,i1.y,i0.z)].xyz, fluidDel[fidx(i1.x,i1.y,i0.z)].xyz, f.x);\n"
"    vec3 c01 = mix(fluidDel[fidx(i0.x,i0.y,i1.z)].xyz, fluidDel[fidx(i1.x,i0.y,i1.z)].xyz, f.x);\n"
"    vec3 c11 = mix(fluidDel[fidx(i0.x,i1.y,i1.z)].xyz, fluidDel[fidx(i1.x,i1.y,i1.z)].xyz, f.x);\n"
"    return mix(mix(c00, c10, f.y), mix(c01, c11, f.y), f.z);\n"
"}\n"
"vec3 sampleFluidCsf(vec3 p) {\n"
"    vec3 g = worldToGrid(p);\n"
"    ivec3 i0 = ivec3(floor(g)), i1 = min(i0 + 1, ivec3(FX-1, FY-1, FZ-1));\n"
"    vec3 f = g - vec3(i0);\n"
"    vec3 c00 = mix(fluidCsf[fidx(i0.x,i0.y,i0.z)].xyz, fluidCsf[fidx(i1.x,i0.y,i0.z)].xyz, f.x);\n"
"    vec3 c10 = mix(fluidCsf[fidx(i0.x,i1.y,i0.z)].xyz, fluidCsf[fidx(i1.x,i1.y,i0.z)].xyz, f.x);\n"
"    vec3 c01 = mix(fluidCsf[fidx(i0.x,i0.y,i1.z)].xyz, fluidCsf[fidx(i1.x,i0.y,i1.z)].xyz, f.x);\n"
"    vec3 c11 = mix(fluidCsf[fidx(i0.x,i1.y,i1.z)].xyz, fluidCsf[fidx(i1.x,i1.y,i1.z)].xyz, f.x);\n"
"    return mix(mix(c00, c10, f.y), mix(c01, c11, f.y), f.z);\n"
"}\n"
"float sampleWaterT(vec3 p) {\n"
"    vec3 g = worldToGrid(p);\n"
"    ivec3 i0 = ivec3(floor(g)), i1 = min(i0 + 1, ivec3(FX-1, FY-1, FZ-1));\n"
"    vec3 f = g - vec3(i0);\n"
"    float c00 = mix(waterT[fidx(i0.x,i0.y,i0.z)], waterT[fidx(i1.x,i0.y,i0.z)], f.x);\n"
"    float c10 = mix(waterT[fidx(i0.x,i1.y,i0.z)], waterT[fidx(i1.x,i1.y,i0.z)], f.x);\n"
"    float c01 = mix(waterT[fidx(i0.x,i0.y,i1.z)], waterT[fidx(i1.x,i0.y,i1.z)], f.x);\n"
"    float c11 = mix(waterT[fidx(i0.x,i1.y,i1.z)], waterT[fidx(i1.x,i1.y,i1.z)], f.x);\n"
"    return mix(mix(c00, c10, f.y), mix(c01, c11, f.y), f.z);\n"
"}\n"
"float cohSpline(float r, float h) {\n"
"    float q = r / h;\n"
"    if (q <= 0.0 || q >= 1.0) return 0.0;\n"
"    float a = 1.0 - q;\n"
"    return 64.0 * a * a * a * q * q * q;\n"
"}\n"
"void main() {\n"
"    int i = int(gl_GlobalInvocationID.x);\n"
"    int lid = int(gl_LocalInvocationID.x);\n"
"    vec4 pTi = posIn[i];\n"
"    vec3 pi = pTi.xyz;\n"
"    float Ti = pTi.w;\n"
"    vec3 vi = velIn[i].xyz;\n"
"    vec4 rni = rhoNorm[i];\n"
"    vec3 ni = rni.xyz;\n"
"    float rhoi = rni.w;\n"
"    float ratI = rhoi / max(u_rhoRest, 1e-4);\n"
"    float Pi = u_stiff * max(0.0, rhoi - u_rhoRest);\n"
"    float skinI = clamp((0.92 - ratI) / 0.45 + length(ni) * 0.45, 0.0, 1.0);\n"
"\n"
"    float h = u_h;\n"
"    float h2 = h * h;\n"
"    float hc = h * mix(1.20, 1.30, u_sizeU);\n"
"    float hc2 = hc * hc;\n"
"    float spikyK = -45.0 / (3.14159265 * h2 * h2 * h2);\n"
"    float viscK  =  45.0 / (3.14159265 * h2 * h2 * h2);\n"
"\n"
"    vec3 fPress = vec3(0.0);\n"
"    vec3 fVisc  = vec3(0.0);\n"
"    vec3 fSurf  = vec3(0.0);\n"
"    vec3 xsph   = vec3(0.0);\n"
"    float dTcond = 0.0;\n"
"    float wCondSum = 0.0;\n"
"    int nbCount = 0;\n"
"    float bestOrphD2 = 1e9;\n"
"    vec3 bestOrphDir = vec3(0.0);\n"
"\n"
"    float tHotI = clamp((Ti - 40.0) / 28.0, 0.0, 1.0);\n"
"    float muI = mix(u_viscCool, u_viscHot, tHotI * tHotI * (3.0 - 2.0 * tHotI));\n"
"\n"
"    for (int base = 0; base < N; base += 128) {\n"
"        shPos[lid] = posIn[base + lid];\n"
"        shVel[lid] = velIn[base + lid];\n"
"        shRN[lid]  = rhoNorm[base + lid];\n"
"        barrier();\n"
"        for (int k = 0; k < 128; k++) {\n"
"            int j = base + k;\n"
"            if (j == i) continue;\n"
"            vec4 pTj = shPos[k];\n"
"            vec3 d = pi - pTj.xyz;\n"
"            float r2 = dot(d, d);\n"
"            float rhoj = shRN[k].w;\n"
"\n"
"            if (rhoj > u_rhoRest * 0.55 && r2 < bestOrphD2) {\n"
"                bestOrphD2 = r2;\n"
"                bestOrphDir = -d;\n"
"            }\n"
"            if (r2 >= hc2 || r2 < 1e-6) continue;\n"
"            float r = sqrt(r2);\n"
"            vec3 dir = d / r;\n"
"\n"
"            /* Gentle skin-only micro-cohesion prevents particle shedding */\n"
"            float kij = clamp(2.0 * u_rhoRest / max(rhoi + rhoj, 1e-4), 0.35, 2.2);\n"
"            float ratJ = rhoj / max(u_rhoRest, 1e-4);\n"
"            float skinJ = clamp((0.92 - ratJ) / 0.45 + length(shRN[k].xyz) * 0.45, 0.0, 1.0);\n"
"            float skinPair = mix(0.04, 1.0, max(skinI, skinJ));\n"
"            fSurf -= kij * (u_coh * skinPair) * cohSpline(r, hc) * dir;\n"
"\n"
"            if (r < h) {\n"
"                nbCount++;\n"
"                float q = h - r;\n"
"                /* Local SPH wax volume spacing (keeps Lagrangian carrier evenly packed) */\n"
"                float Pj = u_stiff * max(0.0, rhoj - u_rhoRest);\n"
"                fPress -= (Pi / (rhoi * rhoi) + Pj / (rhoj * rhoj)) * (spikyK * q * q) * dir;\n"
"\n"
"                vec3 vj = shVel[k].xyz;\n"
"                float tHotJ = clamp((pTj.w - 40.0) / 28.0, 0.0, 1.0);\n"
"                float muJ = mix(u_viscCool, u_viscHot, tHotJ * tHotJ * (3.0 - 2.0 * tHotJ));\n"
"                fVisc += 0.5 * (muI + muJ) * (vj - vi) * ((viscK * q) / max(rhoj, 1e-4));\n"
"                xsph += (vj - vi) * ((q / h) * (q / h)) / max(rhoj, 1e-4);\n"
"\n"
"                float cw = q / h;\n"
"                dTcond += (pTj.w - Ti) * cw;\n"
"                wCondSum += cw;\n"
"            }\n"
"        }\n"
"        barrier();\n"
"    }\n"
"\n"
"    /* Sharp interface rounding reinforcement from the 3D fluid CSF field */\n"
"    fSurf += (u_curv * mix(1.06, 0.92, tHotI)) * sampleFluidCsf(pi);\n"
"\n"
"    /* Reabsorb tiny isolated stragglers (<16 neighbors) -> zero micro-confetti */\n"
"    vec3 fOrphan = vec3(0.0);\n"
"    if (nbCount < 16 && bestOrphD2 < 144.0 && bestOrphD2 > 0.25) {\n"
"        float od = sqrt(bestOrphD2);\n"
"        float pull = clamp((16.0 - float(nbCount)) / 16.0, 0.0, 1.0);\n"
"        fOrphan = (bestOrphDir / od) * (4.5 * pull);\n"
"    }\n"
"\n"
"    /* --- Real Thermal Coupling with the Live 3D Water Temperature Field! --- */\n"
"    float tLocalWater = sampleWaterT(pi);\n"
"    float dT = 0.0;\n"
"    if (wCondSum > 1e-4) {\n"
"        float poolMix = smoothstep(28.5, 30.2, pi.y);\n"
"        float kCond = mix(mix(0.24, 0.34, u_sizeU), 0.08, poolMix);\n"
"        dT += kCond * (dTcond / wCondSum);\n"
"    }\n"
"    /* Emergent 1/R convective cooling/heating against the REAL local water temperature! */\n"
"    float hConv = mix(0.042, 0.024, u_sizeU);\n"
"    dT += hConv * skinI * (tLocalWater - Ti);\n"
"\n"
"    /* Direct contact cooling at top aluminum cap (y < 10.4): crisp enough that Blob #1 starts\n"
"       descending on the cool side BEFORE Blob #2 arrives from below -> true counter-current passing! */\n"
"    if (pi.y < 10.4) {\n"
"        float topW = pow(clamp((10.4 - pi.y) / 4.8, 0.0, 1.0), 1.08);\n"
"        dT += 0.34 * (0.42 + 0.58 * skinI) * topW * (28.0 - Ti);\n"
"    }\n"
"\n"
"    /* Bottom incandescent bulb + uneven coil hotspots biased toward the warm rising side of the 3D\n"
"       overturning water roll (leaves the cool side of the base pool heavy & unobstructed so descending\n"
"       blobs land cleanly while the warm side is ALREADY launching the next alien-head blob!) */\n"
"    if (pi.y > 28.9) {\n"
"        float botW = pow(clamp((pi.y - 28.9) / 2.9, 0.0, 1.0), 1.00);\n"
"        float rollAng = u_time * 0.042;\n"
"        float om1 = mix(0.50, 0.28, u_sizeU);\n"
"        float om2 = om1 * 0.79 + 0.04;\n"
"        float om3 = om1 * 1.31;\n"
"        float w1 = pow(0.5 + 0.5 * sin(u_time * om1), 1.35);\n"
"        float w2 = pow(0.5 + 0.5 * sin(u_time * om2 + 2.15), 1.35);\n"
"        float w3 = pow(0.5 + 0.5 * sin(u_time * om3 + 4.20), 1.60);\n"
"        float radC = mix(4.1, 3.4, u_sizeU);\n"
"        vec2 p1 = vec2(cos(rollAng - 0.65), sin(rollAng - 0.65)) * radC;\n"
"        vec2 p2 = vec2(cos(rollAng + 0.85), sin(rollAng + 0.85)) * (radC * 1.04);\n"
"        vec2 p3 = vec2(cos(rollAng + 2.05), sin(rollAng + 2.05)) * (radC * 0.88);\n"
"        float r2A = mix(2.7, 4.4, u_sizeU);\n"
"        float r2B = mix(2.5, 4.0, u_sizeU);\n"
"        float r2C = mix(2.1, 3.3, u_sizeU);\n"
"        float s1 = exp(-dot(pi.xz - p1, pi.xz - p1) / r2A) * w1;\n"
"        float s2 = exp(-dot(pi.xz - p2, pi.xz - p2) / r2B) * w2 * 0.94;\n"
"        float s3 = exp(-dot(pi.xz - p3, pi.xz - p3) / r2C) * w3 * 0.84;\n"
"        float spot = clamp(max(s1, max(s2, s3)) + 0.18 * (s1 + s2 + s3 - max(s1, max(s2, s3))), 0.0, 1.0);\n"
"        float tBulb = mix(45.5, 96.0, spot) + u_boost * 14.0;\n"
"        dT += (0.60 + 3.40 * spot) * botW * (tBulb - Ti);\n"
"    }\n"
"    float newT = clamp(Ti + u_dt * dT, 28.0, 94.0);\n"
"\n"
"    /* Real stainless-steel bottom coil wetting (holds thin base film so droplets re-merge cleanly) */\n"
"    vec3 fCoil = vec3(0.0);\n"
"    float rXZ = length(pi.xz);\n"
"    if (pi.y > 29.8) {\n"
"        float botDepth = clamp((pi.y - 29.8) / 2.1, 0.0, 1.0);\n"
"        if (rXZ > 5.2) {\n"
"            float rimPush = clamp((rXZ - 5.2) / 2.2, 0.0, 1.0);\n"
"            fCoil.xz = -(pi.xz / rXZ) * (0.75 * botDepth * rimPush);\n"
"        }\n"
"        if (pi.y > 31.05 && rXZ < 6.4) {\n"
"            float skinCoil = clamp((pi.y - 31.05) / 0.85, 0.0, 1.0) * clamp((6.4 - rXZ) / 1.6, 0.0, 1.0);\n"
"            float coolHold = 0.35 + 0.65 * clamp((58.0 - newT) / 12.0, 0.0, 1.0);\n"
"            fCoil.y = 1.45 * skinCoil * coolHold;\n"
"        }\n"
"    }\n"
"\n"
"    /* --- Blended PIC/FLIP Velocity Transfer from Real 3D Incompressible Navier-Stokes Grid! --- */\n"
"    vec3 uGrid = sampleFluidV(pi);\n"
"    vec3 dUGrid = sampleFluidD(pi);\n"
"    vec3 vPic = uGrid;\n"
"    vec3 vFlip = vi + dUGrid;\n"
"    vec3 vCoupled = mix(vPic, vFlip, u_flipAlpha);\n"
"\n"
"    float pLen = length(fPress); if (pLen > 12.0) fPress *= (12.0 / pLen);\n"
"    float sLen = length(fSurf);  if (sLen > 10.0) fSurf  *= (10.0 / sLen);\n"
"    float vLen = length(fVisc);  if (vLen > 12.0) fVisc  *= (12.0 / vLen);\n"
"\n"
"    vec3 fLocal = fPress + fVisc + fSurf + fOrphan + fCoil;\n"
"    vec3 vNew = vCoupled + u_dt * fLocal + 0.16 * xsph * u_dt;\n"
"\n"
"    float maxSpd = 0.95;\n"
"    float spd = length(vNew);\n"
"    if (spd > maxSpd) vNew *= (maxSpd / spd);\n"
"\n"
"    /* RK2 advection using blended particle + divergence-free grid velocity */\n"
"    vec3 pMid = pi + 0.5 * u_dt * vNew;\n"
"    vec3 uMid = sampleFluidV(pMid);\n"
"    vec3 vAdv = mix(vNew, uMid, 0.25);\n"
"    vec3 pNew = pi + u_dt * vAdv;\n"
"\n"
"    /* Smooth conical glass chamber containment (seats flush inside silver base cup y=31.95!) */\n"
"    float yMin = 5.60;\n"
"    float yMax = 31.95;\n"
"    if (pNew.y < yMin) { pNew.y = yMin; if (vNew.y < 0.0) vNew.y *= -0.10; }\n"
"    if (pNew.y > yMax) { pNew.y = yMax; if (vNew.y > 0.0) vNew.y *= -0.08; }\n"
"\n"
"    float botRelax = smoothstep(28.5, 31.4, pNew.y);\n"
"    float margin = mix(0.66, 0.16, botRelax);\n"
"    float wallR = max(0.5, glassR(pNew.y) - margin);\n"
"    float nrXZ = length(pNew.xz);\n"
"    if (nrXZ > wallR) {\n"
"        vec2 nW = pNew.xz / nrXZ;\n"
"        pNew.xz = nW * wallR;\n"
"        float vn = dot(vNew.xz, nW);\n"
"        if (vn > 0.0) vNew.xz -= 1.20 * vn * nW;\n"
"    }\n"
"\n"
"    posOut[i] = vec4(pNew, newT);\n"
"    velOut[i] = vec4(vNew, rhoi);\n"
"}\n";

/* ==================== 56x84x56 GLASS-SILK RENDER VOLUME & 210x300 RAYMARCHER ==================== */

/* R1) Clear 56x84x56 atomic render accumulation volume */
static const char *CS_CLEAR_VOL =
"#version 450 core\n"
"layout(local_size_x = 4, local_size_y = 4, local_size_z = 4) in;\n"
"const int X = 56, Y = 84, Z = 56;\n"
"layout(std430, binding = 0) writeonly buffer AccPhi  { uint accPhi[]; };\n"
"layout(std430, binding = 1) writeonly buffer AccTemp { uint accTemp[]; };\n"
"void main() {\n"
"    int x = int(gl_GlobalInvocationID.x);\n"
"    int y = int(gl_GlobalInvocationID.y);\n"
"    int z = int(gl_GlobalInvocationID.z);\n"
"    if (x >= X || y >= Y || z >= Z) return;\n"
"    int i = (z * Y + y) * X + x;\n"
"    accPhi[i] = 0u;\n"
"    accTemp[i] = 0u;\n"
"}\n";

/* R2) Atomic scatter 1,024 wax parcels onto 56x84x56 render volume */
static const char *CS_SPLAT_VOL =
"#version 450 core\n"
"layout(local_size_x = 128) in;\n"
"const int N = 1024;\n"
"const int X = 56, Y = 84, Z = 56;\n"
"layout(std430, binding = 0) readonly buffer PosBuf  { vec4 posT[]; };\n"
"layout(std430, binding = 1) buffer AccPhi           { uint accPhi[]; };\n"
"layout(std430, binding = 2) buffer AccTemp          { uint accTemp[]; };\n"
"uniform float u_splatR;\n"
"void main() {\n"
"    int id = int(gl_GlobalInvocationID.x);\n"
"    if (id >= N) return;\n"
"    vec4 pT = posT[id];\n"
"    vec3 p = pT.xyz;\n"
"    float T = clamp(pT.w, 20.0, 95.0);\n"
"    float R = u_splatR;\n"
"    float R2 = R * R;\n"
"    float invStep = 1.0 / 0.33;\n"
"    vec3 g = vec3((p.x + 9.24) * invStep - 0.5, (p.y - 4.5) * invStep - 0.5, (p.z + 9.24) * invStep - 0.5);\n"
"    int rad = int(ceil(R * invStep));\n"
"    int x0 = max(0, int(floor(g.x)) - rad), x1 = min(X - 1, int(ceil(g.x)) + rad);\n"
"    int y0 = max(0, int(floor(g.y)) - rad), y1 = min(Y - 1, int(ceil(g.y)) + rad);\n"
"    int z0 = max(0, int(floor(g.z)) - rad), z1 = min(Z - 1, int(ceil(g.z)) + rad);\n"
"    for (int z = z0; z <= z1; z++) {\n"
"        float vz = -9.24 + (float(z) + 0.5) * 0.33;\n"
"        float dz2 = (vz - p.z) * (vz - p.z);\n"
"        if (dz2 >= R2) continue;\n"
"        for (int y = y0; y <= y1; y++) {\n"
"            float vy = 4.5 + (float(y) + 0.5) * 0.33;\n"
"            float dyz2 = dz2 + (vy - p.y) * (vy - p.y);\n"
"            if (dyz2 >= R2) continue;\n"
"            for (int x = x0; x <= x1; x++) {\n"
"                float vx = -9.24 + (float(x) + 0.5) * 0.33;\n"
"                float r2 = dyz2 + (vx - p.x) * (vx - p.x);\n"
"                if (r2 >= R2) continue;\n"
"                float u = 1.0 - r2 / R2;\n"
"                float w = u * u * u;\n"
"                uint wi = uint(w * 2048.0);\n"
"                if (wi > 0u) {\n"
"                    int idx = (z * Y + y) * X + x;\n"
"                    atomicAdd(accPhi[idx], wi);\n"
"                    atomicAdd(accTemp[idx], uint(w * T * 64.0));\n"
"                }\n"
"            }\n"
"        }\n"
"    }\n"
"}\n";

/* R3) Resolve atomic sums into smooth float phi & temp + flush bottom base seating */
static const char *CS_RESOLVE_VOL =
"#version 450 core\n"
"layout(local_size_x = 4, local_size_y = 4, local_size_z = 4) in;\n"
"const int X = 56, Y = 84, Z = 56;\n"
"layout(std430, binding = 0) readonly  buffer AccPhi   { uint accPhi[]; };\n"
"layout(std430, binding = 1) readonly  buffer AccTemp  { uint accTemp[]; };\n"
"layout(std430, binding = 2) writeonly buffer PhiOut   { float phiOut[]; };\n"
"layout(std430, binding = 3) writeonly buffer TempOut  { float tempOut[]; };\n"
"uniform float u_isoScale;\n"
"float glassR(float y) {\n"
"    if (y <= 29.8) return mix(3.6, 8.5, clamp((y - 5.2) / 24.6, 0.0, 1.0));\n"
"    if (y <= 31.2) {\n"
"        float t = clamp((y - 29.8) / 1.4, 0.0, 1.0);\n"
"        return mix(8.5, 8.0, t * t);\n"
"    }\n"
"    return mix(8.0, 6.8, clamp((y - 31.2) / 1.0, 0.0, 1.0));\n"
"}\n"
"void main() {\n"
"    int x = int(gl_GlobalInvocationID.x);\n"
"    int y = int(gl_GlobalInvocationID.y);\n"
"    int z = int(gl_GlobalInvocationID.z);\n"
"    if (x >= X || y >= Y || z >= Z) return;\n"
"    int i = (z * Y + y) * X + x;\n"
"    float vx = -9.24 + (float(x) + 0.5) * 0.33;\n"
"    float vy =  4.50 + (float(y) + 0.5) * 0.33;\n"
"    float vz = -9.24 + (float(z) + 0.5) * 0.33;\n"
"    float f = float(accPhi[i]) / 2048.0;\n"
"    float T = f > 0.002 ? clamp((float(accTemp[i]) / 64.0) / f, 24.0, 88.0) : 46.0;\n"
"    float wallClear = glassR(vy) - length(vec2(vx, vz));\n"
"    float botFactor = smoothstep(28.0, 30.8, vy);\n"
"    float wallFade = smoothstep(-0.02, mix(0.55, 0.08, botFactor), wallClear)\n"
"                   * smoothstep(5.18, 5.50, vy);\n"
"    phiOut[i] = clamp((f * wallFade) / max(u_isoScale, 0.1), 0.0, 1.0);\n"
"    tempOut[i] = T;\n"
"}\n";

/* R4) Separable 1D 5-tap binomial Gaussian filter on 56x84x56 render volume (X -> Y -> Z) */
static const char *CS_SMOOTH_1D =
"#version 450 core\n"
"layout(local_size_x = 4, local_size_y = 4, local_size_z = 4) in;\n"
"const int X = 56, Y = 84, Z = 56;\n"
"layout(std430, binding = 0) readonly  buffer InBuf  { float inBuf[]; };\n"
"layout(std430, binding = 1) writeonly buffer OutBuf { float outBuf[]; };\n"
"uniform int u_axis;\n"
"int idx(int x, int y, int z) { return (z * Y + y) * X + x; }\n"
"float rd(int x, int y, int z) {\n"
"    x = clamp(x, 0, X-1); y = clamp(y, 0, Y-1); z = clamp(z, 0, Z-1);\n"
"    return inBuf[idx(x, y, z)];\n"
"}\n"
"void main() {\n"
"    int x = int(gl_GlobalInvocationID.x);\n"
"    int y = int(gl_GlobalInvocationID.y);\n"
"    int z = int(gl_GlobalInvocationID.z);\n"
"    if (x >= X || y >= Y || z >= Z) return;\n"
"    int i = idx(x, y, z);\n"
"    float c = inBuf[i], m2, m1, p1, p2;\n"
"    if (u_axis == 0) {\n"
"        m2 = rd(x-2,y,z); m1 = rd(x-1,y,z); p1 = rd(x+1,y,z); p2 = rd(x+2,y,z);\n"
"    } else if (u_axis == 1) {\n"
"        m2 = rd(x,y-2,z); m1 = rd(x,y-1,z); p1 = rd(x,y+1,z); p2 = rd(x,y+2,z);\n"
"    } else {\n"
"        m2 = rd(x,y,z-2); m1 = rd(x,y,z-1); p1 = rd(x,y,z+1); p2 = rd(x,y,z+2);\n"
"    }\n"
"    outBuf[i] = (m2 + 4.0*m1 + 6.0*c + 4.0*p1 + p2) * 0.0625;\n"
"}\n";

/* R5) Approved Native 210x300 GPU 3D Raymarcher with Bottom-Bulb Translucency & Analytic AA */
static const char *CS_RAYMARCH =
"#version 450 core\n"
"layout(local_size_x = 16, local_size_y = 16) in;\n"
"const int X = 56, Y = 84, Z = 56;\n"
"const int OW = 210, OH = 300;\n"
"layout(std430, binding = 0) readonly  buffer PhiVis  { float phiVis[]; };\n"
"layout(std430, binding = 1) readonly  buffer TempBuf { float temp[]; };\n"
"layout(std430, binding = 2) writeonly buffer OutBuf  { uint outRgba[]; };\n"
"layout(std430, binding = 3) writeonly buffer DepthBuf{ float depthBuf[]; };\n"
"uniform float u_yaw;\n"
"uniform float u_pitch;\n"
"uniform float u_heaterBoost;\n"
"uniform vec3 u_liqCenter;\n"
"uniform vec3 u_liqEdge;\n"
"uniform vec3 u_liqTop;\n"
"uniform vec3 u_waxDark;\n"
"uniform vec3 u_waxMid;\n"
"uniform vec3 u_waxHot;\n"
"uniform vec3 u_glow;\n"
"uniform vec3 u_baseTint;\n"
"uniform vec3 u_metalCol;\n"
"uniform float u_metalSpec;\n"
"uniform float u_glassOpacity;\n"
"\n"
"int idx(int x, int y, int z) { return (z * Y + y) * X + x; }\n"
"float capR(float y) { return mix(2.1, 3.6, clamp((y - 1.0) / 4.2, 0.0, 1.0)); }\n"
"float glassR(float y) {\n"
"    if (y <= 29.8) return mix(3.6, 8.5, clamp((y - 5.2) / 24.6, 0.0, 1.0));\n"
"    if (y <= 31.2) {\n"
"        float t = clamp((y - 29.8) / 1.4, 0.0, 1.0);\n"
"        return mix(8.5, 8.0, t * t);\n"
"    }\n"
"    return mix(8.0, 6.8, clamp((y - 31.2) / 1.0, 0.0, 1.0));\n"
"}\n"
"float baseR(float y) {\n"
"    if (y <= 35.1) return mix(8.0, 3.9, clamp((y - 31.2) / 3.9, 0.0, 1.0));\n"
"    return mix(3.9, 7.6, clamp((y - 35.1) / 3.9, 0.0, 1.0));\n"
"}\n"
"float sdCap(vec3 p)  { return max(length(p.xz) - capR(p.y),  max(1.0 - p.y,  p.y - 5.2)); }\n"
"float sdBase(vec3 p) { return max(length(p.xz) - baseR(p.y), max(31.2 - p.y, p.y - 39.0)); }\n"
"float sdGlass(vec3 p){ return max(length(p.xz) - glassR(p.y),max(5.2 - p.y,  p.y - 32.05)); }\n"
"\n"
"vec2 samplePhiTemp(vec3 p) {\n"
"    vec3 g = vec3((p.x + 9.24) / 0.33 - 0.5, (p.y - 4.50) / 0.33 - 0.5, (p.z + 9.24) / 0.33 - 0.5);\n"
"    if (g.x < 0.0 || g.x >= float(X-1) || g.y < 0.0 || g.y >= float(Y-1) || g.z < 0.0 || g.z >= float(Z-1))\n"
"        return vec2(0.0, 46.0);\n"
"    ivec3 i0 = ivec3(floor(g));\n"
"    ivec3 i1 = min(i0 + 1, ivec3(X-1, Y-1, Z-1));\n"
"    vec3 f = g - vec3(i0);\n"
"    int i000=idx(i0.x,i0.y,i0.z), i100=idx(i1.x,i0.y,i0.z);\n"
"    int i010=idx(i0.x,i1.y,i0.z), i110=idx(i1.x,i1.y,i0.z);\n"
"    int i001=idx(i0.x,i0.y,i1.z), i101=idx(i1.x,i0.y,i1.z);\n"
"    int i011=idx(i0.x,i1.y,i1.z), i111=idx(i1.x,i1.y,i1.z);\n"
"    float p00 = mix(phiVis[i000], phiVis[i100], f.x), p10 = mix(phiVis[i010], phiVis[i110], f.x);\n"
"    float p01 = mix(phiVis[i001], phiVis[i101], f.x), p11 = mix(phiVis[i011], phiVis[i111], f.x);\n"
"    float pv = mix(mix(p00, p10, f.y), mix(p01, p11, f.y), f.z);\n"
"    float t00 = mix(temp[i000], temp[i100], f.x), t10 = mix(temp[i010], temp[i110], f.x);\n"
"    float t01 = mix(temp[i001], temp[i101], f.x), t11 = mix(temp[i011], temp[i111], f.x);\n"
"    float tv = mix(mix(t00, t10, f.y), mix(t01, t11, f.y), f.z);\n"
"    return vec2(pv, tv);\n"
"}\n"
"vec3 waxNormal(vec3 p) {\n"
"    float e = 0.66;\n"
"    float gx = samplePhiTemp(p + vec3(e,0,0)).x - samplePhiTemp(p - vec3(e,0,0)).x;\n"
"    float gy = samplePhiTemp(p + vec3(0,e,0)).x - samplePhiTemp(p - vec3(0,e,0)).x;\n"
"    float gz = samplePhiTemp(p + vec3(0,0,e)).x - samplePhiTemp(p - vec3(0,0,e)).x;\n"
"    vec3 n = -vec3(gx, gy, gz);\n"
"    float l = length(n);\n"
"    return l > 1e-4 ? n / l : vec3(0.0, -1.0, 0.0);\n"
"}\n"
"vec3 metalNormal(vec3 p, bool isCap) {\n"
"    float e = 0.07;\n"
"    if (isCap) return normalize(vec3(sdCap(p+vec3(e,0,0))-sdCap(p-vec3(e,0,0)),\n"
"                                     sdCap(p+vec3(0,e,0))-sdCap(p-vec3(0,e,0)),\n"
"                                     sdCap(p+vec3(0,0,e))-sdCap(p-vec3(0,0,e))));\n"
"    return normalize(vec3(sdBase(p+vec3(e,0,0))-sdBase(p-vec3(e,0,0)),\n"
"                          sdBase(p+vec3(0,e,0))-sdBase(p-vec3(0,e,0)),\n"
"                          sdBase(p+vec3(0,0,e))-sdBase(p-vec3(0,0,e))));\n"
"}\n"
"vec3 shadeMetal(vec3 p, vec3 N, vec3 V, bool isCap) {\n"
"    vec3 L1 = normalize(vec3(-0.55, -0.35, 0.75));\n"
"    vec3 L2 = normalize(vec3( 0.65, -0.15, 0.55));\n"
"    float diff = 0.52 + 0.36 * max(0.0, dot(N, L1)) + 0.14 * max(0.0, dot(N, L2));\n"
"    float spec = pow(max(0.0, dot(N, normalize(L1 + V))), 14.0) * u_metalSpec;\n"
"    float shade = clamp(diff, 0.20, 1.05);\n"
"    vec3 specTint = mix(vec3(1.0), u_metalCol, 0.35) * spec;\n"
"    if (isCap) {\n"
"        if (p.y < 1.5) shade *= 0.88;\n"
"        if (p.y > 4.9) shade *= 0.88;\n"
"        return clamp(u_metalCol * shade + specTint, 0.0, 1.0);\n"
"    } else {\n"
"        if (abs(p.y - 35.1) < 0.32) shade *= 0.64;\n"
"        if (p.y > 38.5) shade *= 0.84;\n"
"        vec3 col = clamp(u_metalCol * 0.99 * shade + specTint, 0.0, 1.0);\n"
"        float lip = clamp(1.0 - (p.y - 31.2) / 1.5, 0.0, 1.0) * 0.28;\n"
"        return mix(col, u_baseTint, lip);\n"
"    }\n"
"}\n"
"vec3 shadeWaxPoint(vec3 pW, vec3 V, float tGlassIn, float waxHitT, vec3 bgCol) {\n"
"    vec2 ptW = samplePhiTemp(pW + (-V) * 0.28);\n"
"    vec3 N = waxNormal(pW);\n"
"    float ndotv = clamp(dot(N, V), 0.0, 1.0);\n"
"    vec3 bulbPos = vec3(0.0, 32.2, 0.0);\n"
"    vec3 toBulb = bulbPos - pW;\n"
"    float dBulb = length(toBulb);\n"
"    vec3 Lbot = toBulb / max(dBulb, 0.001);\n"
"    float bulbAtten = (1.60 + u_heaterBoost * 0.50) / (0.55 + 0.0038 * dBulb * dBulb);\n"
"    float occ = samplePhiTemp(pW + Lbot * 1.1).x\n"
"              + samplePhiTemp(pW + Lbot * 2.5).x\n"
"              + samplePhiTemp(pW + Lbot * 4.4).x;\n"
"    float sssTrans = exp(-occ * 0.28);\n"
"    float ndotb = dot(N, Lbot);\n"
"    float softBot = pow(clamp(ndotb * 0.5 + 0.5, 0.0, 1.0), 1.65);\n"
"    float directBot = softBot * (0.45 + 0.55 * sssTrans) * bulbAtten;\n"
"    float wrapBot = clamp((ndotb + 0.80) / 1.80, 0.0, 1.0) * sssTrans * bulbAtten;\n"
"    float baseGlow = pow(clamp((pW.y - 21.0) / 10.2, 0.0, 1.0), 1.45) * (0.78 + u_heaterBoost * 0.25);\n"
"    float coreForm = pow(ndotv, 0.52);\n"
"    float bodyLit = clamp(0.18 + coreForm * 0.52 + wrapBot * 0.42 + directBot * 0.35 + baseGlow * 0.45, 0.0, 1.0);\n"
"    vec3 deepTone = u_waxDark * 0.74;\n"
"    vec3 wCol = mix(deepTone, u_waxMid, bodyLit);\n"
"    float tHot = clamp((ptW.y - 45.0) / 25.0, 0.0, 1.0);\n"
"    float hotGlow = clamp(directBot * 0.62 + baseGlow * 0.58 + wrapBot * 0.22 * tHot, 0.0, 0.88);\n"
"    wCol = mix(wCol, u_waxHot, hotGlow);\n"
"    float travel = clamp((waxHitT - tGlassIn) / 17.0, 0.0, 1.0);\n"
"    return mix(wCol, bgCol, travel * 0.16);\n"
"}\n"
"void main() {\n"
"    int px = int(gl_GlobalInvocationID.x);\n"
"    int py = int(gl_GlobalInvocationID.y);\n"
"    if (px >= OW || py >= OH) return;\n"
"    float sx = ((float(px) + 0.5) / float(OW)) * 28.0 - 14.0;\n"
"    float sy = ((float(py) + 0.5) / float(OH)) * 40.0;\n"
"    float pixW = 28.0 / float(OW);\n"
"    float yClamp = clamp(sy, 6.0, 30.4);\n"
"    float ghwC = glassR(yClamp);\n"
"    float distOut = length(vec2(max(0.0, abs(sx) - ghwC), abs(sy - yClamp)));\n"
"    float tEnv = (yClamp - 5.2) / 26.0;\n"
"    float edgeGuard = clamp((14.0 - abs(sx)) / 2.2, 0.0, 1.0);\n"
"    float spill = distOut > 0.0 ? exp(-pow(distOut / 2.35, 1.8)) * (0.16 + 0.18 * tEnv) * edgeGuard * (0.45 + 0.55 * u_glassOpacity) : 0.0;\n"
"    vec4 outCol = vec4(u_glow, spill > 0.004 ? spill : 0.0);\n"
"    if (abs(sx) > 10.6 || sy < 0.3 || sy > 39.7) {\n"
"        uint r8 = uint(clamp(round(outCol.r * 255.0), 0.0, 255.0));\n"
"        uint g8 = uint(clamp(round(outCol.g * 255.0), 0.0, 255.0));\n"
"        uint b8 = uint(clamp(round(outCol.b * 255.0), 0.0, 255.0));\n"
"        uint a8 = uint(clamp(round(outCol.a * 255.0), 0.0, 255.0));\n"
"        outRgba[py * OW + px] = r8 | (g8 << 8) | (b8 << 16) | (a8 << 24);\n"
"        depthBuf[py * OW + px] = -1.0;\n"
"        return;\n"
"    }\n"
"    float camDist = 92.0;\n"
"    float cy = cos(u_yaw), sya = sin(u_yaw);\n"
"    float cp = cos(u_pitch), sp = sin(u_pitch);\n"
"    vec3 fwd = vec3(-sya * cp, sp, -cy * cp);\n"
"    vec3 right = vec3(cy, 0.0, -sya);\n"
"    vec3 down = -cross(fwd, right);\n"
"    vec3 target = vec3(0.0, 20.0, 0.0);\n"
"    vec3 ro = target - fwd * camDist;\n"
"    vec3 rd = normalize((target + right * sx + down * (sy - 20.0)) - ro);\n"
"    float tMin = camDist - 14.0;\n"
"    float tMax = camDist + 14.0;\n"
"    float tMetal = 1e9, minMetalD = 1e9, tMinMetal = tMin;\n"
"    bool hitCap = false, minWasCap = false;\n"
"    float t = tMin;\n"
"    for (int s = 0; s < 48; s++) {\n"
"        vec3 p = ro + rd * t;\n"
"        float dc = sdCap(p), db = sdBase(p);\n"
"        float d = min(dc, db);\n"
"        if (d < minMetalD) { minMetalD = d; tMinMetal = t; minWasCap = (dc < db); }\n"
"        if (d < 0.012) { tMetal = t; hitCap = (dc < db); break; }\n"
"        t += max(0.05, d * 0.85);\n"
"        if (t > tMax) break;\n"
"    }\n"
"    float tGlassIn = -1.0, minGlassD = 1e9, tMinGlass = tMin;\n"
"    t = tMin;\n"
"    for (int s = 0; s < 56; s++) {\n"
"        vec3 p = ro + rd * t;\n"
"        float dg = sdGlass(p);\n"
"        if (dg < minGlassD) { minGlassD = dg; tMinGlass = t; }\n"
"        if (dg < 0.012) { tGlassIn = t; break; }\n"
"        t += max(0.06, dg * 0.85);\n"
"        if (t > tMax) break;\n"
"    }\n"
"    float metalCov = (tMetal < 1e8) ? 1.0 : clamp(1.0 - minMetalD / (pixW * 1.15), 0.0, 1.0);\n"
"    float glassCov = (tGlassIn > 0.0) ? 1.0 : clamp(1.0 - minGlassD / (pixW * 1.15), 0.0, 1.0);\n"
"    vec3 lampRgb = vec3(0.0);\n"
"    float lampA = 0.0;\n"
"    float glitDepth = -1.0;\n"
"    if (glassCov > 0.002 && (tGlassIn > 0.0 ? tGlassIn : tMinGlass) < tMetal) {\n"
"        glitDepth = (tGlassIn > 0.0) ? 1e6 : -1.0;\n"
"        float tg = (tGlassIn > 0.0) ? tGlassIn : tMinGlass;\n"
"        vec3 pIn = ro + rd * tg;\n"
"        vec3 gN = normalize(vec3(pIn.x, -0.19 * length(pIn.xz), pIn.z));\n"
"        float viewDot = clamp(abs(dot(gN, -rd)), 0.0, 1.0);\n"
"        float fresnel = clamp(pow(1.0 - viewDot, 1.9) * 0.90, 0.0, 1.0);\n"
"        float tY = clamp((pIn.y - 5.2) / 26.0, 0.0, 1.0);\n"
"        float bFactor = 0.28 + 0.72 * pow(tY, 1.25);\n"
"        vec3 col = mix(mix(u_liqTop, u_liqCenter, bFactor), u_liqEdge, fresnel);\n"
"        float bulbD = length(vec2(length(pIn.xz) * 0.52, (pIn.y - 31.3) * 0.85));\n"
"        float bulb = exp(-pow(bulbD / 6.4, 2.0)) * (0.42 + u_heaterBoost * 0.26);\n"
"        col = mix(col, u_waxHot, bulb);\n"
"        float waxAlpha = 0.0;\n"
"        if (tGlassIn > 0.0) {\n"
"            /* Exact Snell's law entry refraction (air n=1.0 -> water n=1.333):\n"
"               bends rays inward through the curved cylindrical glass wall, naturally magnifying\n"
"               and subtly wrapping wax blobs near the curved edges! */\n"
"            vec3 gNOut = dot(gN, rd) < 0.0 ? gN : -gN;\n"
"            vec3 rdIn = refract(rd, gNOut, 1.0 / 1.333);\n"
"            rdIn = length(rdIn) > 0.01 ? normalize(rdIn) : rd;\n"
"            float dtStep = 0.20;\n"
"            float dm = 0.08;\n"
"            bool hitWax = false;\n"
"            float waxHitD = 0.0;\n"
"            float maxPhi = 0.0, dMaxPhi = dm;\n"
"            for (int s = 0; s < 104; s++) {\n"
"                vec3 p = pIn + rdIn * dm;\n"
"                if (sdGlass(p) > 0.12) break;\n"
"                float pv = samplePhiTemp(p).x;\n"
"                if (pv > maxPhi) { maxPhi = pv; dMaxPhi = dm; }\n"
"                if (pv >= 0.48) {\n"
"                    float lo = dm - dtStep, hi = dm;\n"
"                    for (int b = 0; b < 5; b++) {\n"
"                        float mid = 0.5 * (lo + hi);\n"
"                        if (samplePhiTemp(pIn + rdIn * mid).x >= 0.48) hi = mid; else lo = mid;\n"
"                    }\n"
"                    waxHitD = hi;\n"
"                    hitWax = true;\n"
"                    break;\n"
"                }\n"
"                dm += dtStep;\n"
"            }\n"
"            if (hitWax) {\n"
"                vec3 pW = pIn + rdIn * waxHitD;\n"
"                vec3 wCol = shadeWaxPoint(pW, -rdIn, 0.0, waxHitD, col);\n"
"                vec3 N = waxNormal(pW);\n"
"                float silAA = smoothstep(0.0, 0.16, dot(N, -rdIn));\n"
"                waxAlpha = 0.25 + 0.75 * silAA;\n"
"                glitDepth = tGlassIn + waxHitD;\n"
"                col = mix(col, wCol, waxAlpha);\n"
"            } else if (maxPhi > 0.37) {\n"
"                float aa = smoothstep(0.37, 0.48, maxPhi);\n"
"                vec3 pW = pIn + rdIn * dMaxPhi;\n"
"                vec3 wCol = shadeWaxPoint(pW, -rdIn, 0.0, dMaxPhi, col);\n"
"                waxAlpha = aa * 0.75;\n"
"                if (waxAlpha > 0.45) glitDepth = tGlassIn + dMaxPhi;\n"
"                col = mix(col, wCol, waxAlpha);\n"
"            }\n"
"        }\n"
"        float nxScreen = dot(gN, right);\n"
"        float specEnv = pow(sin(3.14159265 * clamp(tY, 0.02, 0.98)), 0.35);\n"
"        float specL = exp(-pow((nxScreen + 0.68) / 0.082, 2.0)) * 0.72 * specEnv;\n"
"        float specR = exp(-pow((nxScreen - 0.76) / 0.062, 2.0)) * 0.38 * specEnv;\n"
"        col = mix(col, vec3(1.0), specL);\n"
"        col = mix(col, vec3(0.92, 0.97, 1.0), specR);\n"
"        float capSh = pIn.y < 6.1 ? (1.0 - (pIn.y - 5.2) / 0.9) * 0.30 : 0.0;\n"
"        col = mix(col, vec3(0.03, 0.04, 0.07), clamp(capSh, 0.0, 0.34));\n"
"        float wallD = viewDot < 0.30 ? (1.0 - viewDot / 0.30) * 0.30 : 0.0;\n"
"        col = mix(col, vec3(0.05, 0.06, 0.10), wallD);\n"
"        /* Glass-only translucency: metal cap/base and wax stay solid; only liquid glass turns clear,\n"
"           while Fresnel rim, specular reflections, and bottom bulb scatter remain crisp! */\n"
"        float glassShellA = clamp(u_glassOpacity + (1.0 - u_glassOpacity) * (fresnel * 0.56 + (specL + specR) * 0.85 + bulb * 0.30), 0.0, 1.0);\n"
"        lampRgb = col;\n"
"        lampA = glassCov * max(waxAlpha, glassShellA);\n"
"        if (metalCov > 0.002 && lampA < 0.999) {\n"
"            vec3 pM = ro + rd * (tMetal < 1e8 ? tMetal : tMinMetal);\n"
"            vec3 mCol = shadeMetal(pM, metalNormal(pM, tMetal < 1e8 ? hitCap : minWasCap), -rd, tMetal < 1e8 ? hitCap : minWasCap);\n"
"            float outA = lampA + metalCov * (1.0 - lampA);\n"
"            lampRgb = (lampRgb * lampA + mCol * metalCov * (1.0 - lampA)) / max(outA, 1e-4);\n"
"            lampA = outA;\n"
"        }\n"
"    } else if (metalCov > 0.002) {\n"
"        bool isC = (tMetal < 1e8) ? hitCap : minWasCap;\n"
"        vec3 pM = ro + rd * ((tMetal < 1e8) ? tMetal : tMinMetal);\n"
"        lampRgb = shadeMetal(pM, metalNormal(pM, isC), -rd, isC);\n"
"        lampA = metalCov;\n"
"    }\n"
"    float finA = lampA + outCol.a * (1.0 - lampA);\n"
"    vec3 finRgb = finA > 1e-4 ? (lampRgb * lampA + outCol.rgb * outCol.a * (1.0 - lampA)) / finA : vec3(0.0);\n"
"    uint r8 = uint(clamp(round(finRgb.r * 255.0), 0.0, 255.0));\n"
"    uint g8 = uint(clamp(round(finRgb.g * 255.0), 0.0, 255.0));\n"
"    uint b8 = uint(clamp(round(finRgb.b * 255.0), 0.0, 255.0));\n"
"    uint a8 = uint(clamp(round(finA * 255.0), 0.0, 255.0));\n"
"    outRgba[py * OW + px] = r8 | (g8 << 8) | (b8 << 16) | (a8 << 24);\n"
"    depthBuf[py * OW + px] = glitDepth;\n"
"}\n";

/* ==================== 3D FLUID-ADVECTED FLOATING GLITTER ==================== */

static const char *CS_GLITTER_STEP =
"#version 450 core\n"
"layout(local_size_x = 64) in;\n"
"const int NG = 384;\n"
"const int FX = 32, FY = 48, FZ = 32;\n"
"const float FDX = 0.57;\n"
"layout(std430, binding = 0) buffer GlitPos { vec4 gpos[]; };\n"
"layout(std430, binding = 1) buffer GlitRot { vec4 grot[]; };\n"
"layout(std430, binding = 2) readonly buffer FVel { vec4 fvel[]; };\n"
"layout(std430, binding = 3) readonly buffer FPhi { float fphi[]; };\n"
"uniform float u_dt;\n"
"uniform float u_time;\n"
"int fidx(int x, int y, int z) { return (z * FY + y) * FX + x; }\n"
"float glassR(float y) {\n"
"    if (y <= 29.8) return mix(3.6, 8.5, clamp((y - 5.2) / 24.6, 0.0, 1.0));\n"
"    if (y <= 31.2) { float t = clamp((y - 29.8) / 1.4, 0.0, 1.0); return mix(8.5, 8.0, t * t); }\n"
"    return mix(8.0, 6.8, clamp((y - 31.2) / 1.0, 0.0, 1.0));\n"
"}\n"
"vec3 sampleVel(vec3 p) {\n"
"    vec3 g = vec3((p.x + 9.12) / FDX - 0.5, (p.y - 4.80) / FDX - 0.5, (p.z + 9.12) / FDX - 0.5);\n"
"    g = clamp(g, vec3(0.0), vec3(FX - 1.001, FY - 1.001, FZ - 1.001));\n"
"    ivec3 i0 = ivec3(floor(g));\n"
"    ivec3 i1 = min(i0 + 1, ivec3(FX - 1, FY - 1, FZ - 1));\n"
"    vec3 f = g - vec3(i0);\n"
"    vec3 c00 = mix(fvel[fidx(i0.x,i0.y,i0.z)].xyz, fvel[fidx(i1.x,i0.y,i0.z)].xyz, f.x);\n"
"    vec3 c10 = mix(fvel[fidx(i0.x,i1.y,i0.z)].xyz, fvel[fidx(i1.x,i1.y,i0.z)].xyz, f.x);\n"
"    vec3 c01 = mix(fvel[fidx(i0.x,i0.y,i1.z)].xyz, fvel[fidx(i1.x,i0.y,i1.z)].xyz, f.x);\n"
"    vec3 c11 = mix(fvel[fidx(i0.x,i1.y,i1.z)].xyz, fvel[fidx(i1.x,i1.y,i1.z)].xyz, f.x);\n"
"    return mix(mix(c00, c10, f.y), mix(c01, c11, f.y), f.z);\n"
"}\n"
"float samplePhi(vec3 p) {\n"
"    vec3 g = vec3((p.x + 9.12) / FDX - 0.5, (p.y - 4.80) / FDX - 0.5, (p.z + 9.12) / FDX - 0.5);\n"
"    g = clamp(g, vec3(0.0), vec3(FX - 1.001, FY - 1.001, FZ - 1.001));\n"
"    ivec3 i0 = ivec3(floor(g));\n"
"    ivec3 i1 = min(i0 + 1, ivec3(FX - 1, FY - 1, FZ - 1));\n"
"    vec3 f = g - vec3(i0);\n"
"    float p00 = mix(fphi[fidx(i0.x,i0.y,i0.z)], fphi[fidx(i1.x,i0.y,i0.z)], f.x);\n"
"    float p10 = mix(fphi[fidx(i0.x,i1.y,i0.z)], fphi[fidx(i1.x,i1.y,i0.z)], f.x);\n"
"    float p01 = mix(fphi[fidx(i0.x,i0.y,i1.z)], fphi[fidx(i1.x,i0.y,i1.z)], f.x);\n"
"    float p11 = mix(fphi[fidx(i0.x,i1.y,i1.z)], fphi[fidx(i1.x,i1.y,i1.z)], f.x);\n"
"    return mix(mix(p00, p10, f.y), mix(p01, p11, f.y), f.z);\n"
"}\n"
"void main() {\n"
"    int i = int(gl_GlobalInvocationID.x);\n"
"    if (i >= NG) return;\n"
"    vec4 gp = gpos[i];\n"
"    vec4 gr = grot[i];\n"
"    vec3 p = gp.xyz;\n"
"    vec3 n = normalize(gr.xyz);\n"
"    float seed = gp.w;\n"
"    float dt = clamp(u_dt, 0.005, 0.12);\n"
"    vec3 vel = sampleVel(p) * 1.45;\n"
"    float r = length(p.xz);\n"
"    float gR = glassR(p.y);\n"
"    float rNorm = r / max(gR, 1.0);\n"
"    float thermDrift = mix(-0.18, 0.14, smoothstep(0.25, 0.85, rNorm));\n"
"    vel.y += thermDrift;\n"
"    float swirl = 0.08 * sin(u_time * 0.45 + seed * 19.3 + p.y * 0.25);\n"
"    if (r > 0.2) {\n"
"        vec2 tang = vec2(-p.z, p.x) / r;\n"
"        vel.xz += tang * swirl;\n"
"    }\n"
"    p += vel * dt;\n"
"    float phi = samplePhi(p);\n"
"    if (phi > 0.18) {\n"
"        float e = 0.55;\n"
"        vec3 grad = vec3(\n"
"            samplePhi(p + vec3(e,0,0)) - samplePhi(p - vec3(e,0,0)),\n"
"            samplePhi(p + vec3(0,e,0)) - samplePhi(p - vec3(0,e,0)),\n"
"            samplePhi(p + vec3(0,0,e)) - samplePhi(p - vec3(0,0,e))\n"
"        );\n"
"        float gl = length(grad);\n"
"        if (gl > 1e-4) {\n"
"            p -= (grad / gl) * clamp((phi - 0.18) * 1.15, 0.0, 0.85) * dt * 6.0;\n"
"        } else {\n"
"            p.y -= 0.4 * dt;\n"
"        }\n"
"    }\n"
"    if (p.y < 5.70) {\n"
"        p.y = 5.70;\n"
"        if (r > 0.15) p.xz += (p.xz / r) * 0.25 * dt;\n"
"    }\n"
"    if (p.y > 30.85) {\n"
"        p.y = 30.85;\n"
"        if (r > 0.15) p.xz -= (p.xz / r) * 0.35 * dt;\n"
"    }\n"
"    float maxR = max(0.5, glassR(p.y) - 0.36);\n"
"    float r2 = length(p.xz);\n"
"    if (r2 > maxR) p.xz *= maxR / r2;\n"
"    float eV = 0.57;\n"
"    vec3 vxP = sampleVel(p + vec3(eV,0,0)), vxM = sampleVel(p - vec3(eV,0,0));\n"
"    vec3 vyP = sampleVel(p + vec3(0,eV,0)), vyM = sampleVel(p - vec3(0,eV,0));\n"
"    vec3 vzP = sampleVel(p + vec3(0,0,eV)), vzM = sampleVel(p - vec3(0,0,eV));\n"
"    vec3 curl = vec3(\n"
"        (vyP.z - vyM.z) - (vzP.y - vzM.y),\n"
"        (vzP.x - vzM.x) - (vxP.z - vxM.z),\n"
"        (vxP.y - vxM.y) - (vyP.x - vyM.x)\n"
"    ) * (0.5 / eV);\n"
"    vec3 baseSpin = vec3(\n"
"        sin(seed * 37.1 + 0.7),\n"
"        cos(seed * 53.7 + 1.9),\n"
"        sin(seed * 71.3 + 3.1)\n"
"    ) * 0.65;\n"
"    vec3 omega = baseSpin + curl * 0.85;\n"
"    n = normalize(n + cross(omega, n) * dt);\n"
"    gpos[i] = vec4(p, seed);\n"
"    grot[i] = vec4(n, gr.w + dt * (0.7 + 0.5 * fract(seed * 13.7)));\n"
"}\n";

static const char *CS_GLITTER_SPLAT =
"#version 450 core\n"
"layout(local_size_x = 64) in;\n"
"const int NG = 384;\n"
"const int OW = 210, OH = 300;\n"
"layout(std430, binding = 0) readonly buffer GlitPos  { vec4 gpos[]; };\n"
"layout(std430, binding = 1) readonly buffer GlitRot  { vec4 grot[]; };\n"
"layout(std430, binding = 2) readonly buffer DepthBuf { float depthBuf[]; };\n"
"layout(std430, binding = 3) buffer GlitAcc { uint glitAcc[]; };\n"
"uniform int u_activeCount;\n"
"uniform int u_glitterMode;\n"
"uniform float u_glitterSize;\n"
"uniform vec3 u_glitterCol;\n"
"uniform vec3 u_liqCenter;\n"
"uniform vec3 u_waxHot;\n"
"uniform float u_yaw;\n"
"uniform float u_pitch;\n"
"uniform float u_heaterBoost;\n"
"float glassR(float y) {\n"
"    if (y <= 29.8) return mix(3.6, 8.5, clamp((y - 5.2) / 24.6, 0.0, 1.0));\n"
"    if (y <= 31.2) { float t = clamp((y - 29.8) / 1.4, 0.0, 1.0); return mix(8.5, 8.0, t * t); }\n"
"    return mix(8.0, 6.8, clamp((y - 31.2) / 1.0, 0.0, 1.0));\n"
"}\n"
"void main() {\n"
"    int i = int(gl_GlobalInvocationID.x);\n"
"    if (i >= NG || i >= u_activeCount) return;\n"
"    vec4 gp = gpos[i];\n"
"    vec4 gr = grot[i];\n"
"    vec3 p = gp.xyz;\n"
"    vec3 N = normalize(gr.xyz);\n"
"    float seed = gp.w;\n"
"    float camDist = 92.0;\n"
"    float cy = cos(u_yaw), sya = sin(u_yaw);\n"
"    float cp = cos(u_pitch), sp = sin(u_pitch);\n"
"    vec3 fwd = vec3(-sya * cp, sp, -cy * cp);\n"
"    vec3 right = vec3(cy, 0.0, -sya);\n"
"    vec3 down = -cross(fwd, right);\n"
"    vec3 target = vec3(0.0, 20.0, 0.0);\n"
"    vec3 ro = target - fwd * camDist;\n"
"    vec3 rel = p - ro;\n"
"    float tCam = dot(rel, fwd);\n"
"    if (tCam < 10.0) return;\n"
"    float tFlake = length(rel);\n"
"    vec3 V = -rel / tFlake;\n"
"    float xCam = dot(rel, right);\n"
"    float yCam = dot(rel, down);\n"
"    float gR = max(glassR(p.y), 1.0);\n"
"    float rNorm = clamp(abs(xCam) / gR, 0.0, 1.0);\n"
"    float xRef = xCam * (1.0 + 0.14 * (1.0 - rNorm * rNorm));\n"
"    float sx = xRef * (camDist / tCam);\n"
"    float sy = 20.0 + yCam * (camDist / tCam);\n"
"    float fpx = ((sx + 14.0) / 28.0) * float(OW) - 0.5;\n"
"    float fpy = (sy / 40.0) * float(OH) - 0.5;\n"
"    int cpx = int(round(fpx));\n"
"    int cpy = int(round(fpy));\n"
"    if (cpx < 1 || cpx >= OW - 1 || cpy < 1 || cpy >= OH - 1) return;\n"
"    if (dot(N, V) < 0.0) N = -N;\n"
"    float ndotv = clamp(dot(N, V), 0.0, 1.0);\n"
"    vec3 Lkey = normalize(vec3(-0.45, -0.32, 0.83));\n"
"    vec3 Lrim = normalize(vec3( 0.58, -0.18, 0.79));\n"
"    vec3 toBulb = vec3(0.0, 32.2, 0.0) - p;\n"
"    float dBulb = length(toBulb);\n"
"    vec3 Lbulb = toBulb / max(dBulb, 0.001);\n"
"    float bulbAtten = (1.65 + u_heaterBoost * 0.55) / (0.52 + 0.0042 * dBulb * dBulb);\n"
"    float diffKey = abs(dot(N, Lkey));\n"
"    float diffBulb = abs(dot(N, Lbulb)) * bulbAtten;\n"
"    float specKey  = pow(max(0.0, dot(N, normalize(Lkey  + V))), 26.0);\n"
"    float specRim  = pow(max(0.0, dot(N, normalize(Lrim  + V))), 24.0);\n"
"    float specBulb = pow(max(0.0, dot(N, normalize(Lbulb + V))), 16.0) * bulbAtten;\n"
"    float glint = clamp(specKey * 2.1 + specRim * 1.45 + specBulb * 1.55, 0.0, 2.2);\n"
"    vec3 baseCol;\n"
"    if (u_glitterMode == 1) {\n"
"        float phase = ndotv * 2.3 + fract(seed * 7.31) * 3.0 + p.y * 0.04 + gr.w * 0.10;\n"
"        vec3 rainbow = 0.56 + 0.44 * cos(6.2831853 * (phase + vec3(0.0, 0.33, 0.67)));\n"
"        baseCol = mix(rainbow, vec3(1.0), 0.12);\n"
"    } else {\n"
"        baseCol = u_glitterCol;\n"
"    }\n"
"    /* Physical flat mirror foil: uniform die-cut hex flake, moody off-angle, sharp bright flash on mirror alignment (no fake star halo) */\n"
"    float lit = clamp(0.22 + 0.46 * diffKey + 0.34 * diffBulb, 0.16, 1.05);\n"
"    vec3 flashCol = mix(baseCol, vec3(1.0), 0.52);\n"
"    vec3 flakeCol = baseCol * lit + flashCol * glint;\n"
"    flakeCol = mix(flakeCol, u_waxHot, clamp(bulbAtten * 0.18 * (0.4 + 0.6 * diffBulb), 0.0, 0.32));\n"
"    float depthFrac = clamp((tCam - (camDist - gR)) / max(2.0 * gR, 1.0), 0.0, 1.0);\n"
"    flakeCol = mix(flakeCol, mix(flakeCol, u_liqCenter * 1.15, 0.42), depthFrac * 0.72);\n"
"    flakeCol = clamp(flakeCol, 0.0, 1.45);\n"
"    float resScale = float(OW) / 210.0;\n"
"    float perspScale = camDist / tCam;\n"
"    float baseRad = mix(0.58, 1.85, clamp(u_glitterSize, 0.0, 1.0));\n"
"    float radPx = baseRad * (0.95 + 0.10 * fract(seed * 11.17)) * perspScale * resScale;\n"
"    int boxR = int(ceil(radPx + 1.0));\n"
"    if (boxR > 7) boxR = 7;\n"
"    vec2 nProj = vec2(dot(N, right), dot(N, down));\n"
"    float npLen = length(nProj);\n"
"    vec2 uAxis = npLen > 1e-3 ? (nProj / npLen) : vec2(1.0, 0.0);\n"
"    vec2 vAxis = vec2(-uAxis.y, uAxis.x);\n"
"    float squash = max(0.20, ndotv);\n"
"    float baseAlpha = clamp((0.26 + 0.74 * clamp(glint * 0.70, 0.0, 1.0)) * (1.0 - depthFrac * 0.34), 0.14, 1.0);\n"
"    for (int dy = -boxR; dy <= boxR; dy++) {\n"
"        int py = cpy + dy;\n"
"        if (py < 0 || py >= OH) continue;\n"
"        for (int dx = -boxR; dx <= boxR; dx++) {\n"
"            int px = cpx + dx;\n"
"            if (px < 0 || px >= OW) continue;\n"
"            int pid = py * OW + px;\n"
"            float dBuf = depthBuf[pid];\n"
"            if (dBuf < 0.0 || tFlake > dBuf - 0.18) continue;\n"
"            vec2 d = vec2(float(px) - fpx, float(py) - fpy);\n"
"            float du = dot(d, uAxis) / (radPx * squash);\n"
"            float dv = dot(d, vAxis) / radPx;\n"
"            float hexD = max(abs(du), abs(du) * 0.5 + abs(dv) * 0.866);\n"
"            float aaW = 0.55 / max(radPx, 0.55);\n"
"            float core = 1.0 - smoothstep(1.0 - aaW, 1.0 + aaW, hexD);\n"
"            float cov = clamp(core * baseAlpha, 0.0, 1.0);\n"
"            if (cov < 0.01) continue;\n"
"            uint aFix = uint(round(cov * 256.0));\n"
"            uint rFix = uint(round(flakeCol.r * cov * 256.0));\n"
"            uint gFix = uint(round(flakeCol.g * cov * 256.0));\n"
"            uint bFix = uint(round(flakeCol.b * cov * 256.0));\n"
"            int ao = pid * 4;\n"
"            atomicAdd(glitAcc[ao + 0], rFix);\n"
"            atomicAdd(glitAcc[ao + 1], gFix);\n"
"            atomicAdd(glitAcc[ao + 2], bFix);\n"
"            atomicAdd(glitAcc[ao + 3], aFix);\n"
"        }\n"
"    }\n"
"}\n";

static const char *CS_GLITTER_BLEND =
"#version 450 core\n"
"layout(local_size_x = 16, local_size_y = 16) in;\n"
"const int OW = 210, OH = 300;\n"
"layout(std430, binding = 0) buffer OutBuf  { uint outRgba[]; };\n"
"layout(std430, binding = 1) buffer GlitAcc { uint glitAcc[]; };\n"
"void main() {\n"
"    int px = int(gl_GlobalInvocationID.x);\n"
"    int py = int(gl_GlobalInvocationID.y);\n"
"    if (px >= OW || py >= OH) return;\n"
"    int pid = py * OW + px;\n"
"    int ao = pid * 4;\n"
"    uint aFix = glitAcc[ao + 3];\n"
"    if (aFix == 0u) return;\n"
"    float ga = clamp(float(aFix) / 256.0, 0.0, 1.0);\n"
"    vec3 gPremul = vec3(float(glitAcc[ao + 0]), float(glitAcc[ao + 1]), float(glitAcc[ao + 2])) / 256.0;\n"
"    glitAcc[ao + 0] = 0u;\n"
"    glitAcc[ao + 1] = 0u;\n"
"    glitAcc[ao + 2] = 0u;\n"
"    glitAcc[ao + 3] = 0u;\n"
"    uint dstPx = outRgba[pid];\n"
"    vec3 dstRgb = vec3(float(dstPx & 255u), float((dstPx >> 8) & 255u), float((dstPx >> 16) & 255u)) / 255.0;\n"
"    float dstA = float((dstPx >> 24) & 255u) / 255.0;\n"
"    float outA = clamp(ga + dstA * (1.0 - ga), 0.0, 1.0);\n"
"    vec3 outRgb = outA > 1e-4 ? clamp((gPremul + dstRgb * dstA * (1.0 - ga)) / outA, 0.0, 1.0) : dstRgb;\n"
"    uint r8 = uint(clamp(round(outRgb.r * 255.0), 0.0, 255.0));\n"
"    uint g8 = uint(clamp(round(outRgb.g * 255.0), 0.0, 255.0));\n"
"    uint b8 = uint(clamp(round(outRgb.b * 255.0), 0.0, 255.0));\n"
"    uint a8 = uint(clamp(round(outA * 255.0), 0.0, 255.0));\n"
"    outRgba[pid] = r8 | (g8 << 8) | (b8 << 16) | (a8 << 24);\n"
"}\n";

/* ======================== 3D TWO-PHASE ENGINE HOST ======================== */

typedef struct {
    /* Fluid Navier-Stokes shaders (32x48x32) */
    GLuint prog_f_clear, prog_f_splat, prog_f_resolve;
    GLuint prog_f_smooth, prog_f_grad, prog_f_csf;
    GLuint prog_f_advect, prog_f_div, prog_f_sor, prog_f_project;
    /* Wax particle PIC/FLIP + SPH shaders (N=1024) */
    GLuint prog_dens, prog_step;
    /* Render volume shaders (56x84x56 -> 210x300) */
    GLuint prog_clear, prog_splat, prog_resolve, prog_smooth, prog_ray;
    /* Floating 3D glitter shaders (NGLITTER=384) */
    GLuint prog_glit_step, prog_glit_splat, prog_glit_blend;

    /* Wax particle SSBOs */
    GLuint buf_pos[2], buf_vel[2], buf_norm;

    /* 32x48x32 Two-Phase Fluid SSBOs */
    GLuint buf_f_mask;
    GLuint buf_f_acc_w, buf_f_acc_t, buf_f_acc_vx, buf_f_acc_vy, buf_f_acc_vz;
    GLuint buf_f_vel[2], buf_f_vel_old, buf_f_vel_del;
    GLuint buf_f_water_t[2], buf_f_wax_t;
    GLuint buf_f_phi[2], buf_f_grad, buf_f_csf;
    GLuint buf_f_div, buf_f_press;

    /* 56x84x56 Render volume SSBOs */
    GLuint buf_acc_phi, buf_acc_temp;
    GLuint buf_phi_vis[2], buf_temp_vis;
    GLuint buf_out, buf_depth;
    /* 3D Glitter SSBOs */
    GLuint buf_glit_pos, buf_glit_rot, buf_glit_acc;

    int cur;
    int f_vel_cur;
    int f_wt_cur;
    int step_idx;
    float sim_time;
    float h_sph;

    float h_pos[NPART * 4];
    float h_vel[NPART * 4];
    uint32_t h_f_mask[FNVOX];
    float h_f_vel[FNVOX * 4];
    float h_f_wt[FNVOX];
    uint32_t h_rgba[OUT_PIX];
} SimTwoPhase3D;

static GLuint make_ssbo(size_t bytes, const void *data) {
    GLuint b = 0;
    p_glGenBuffers(1, &b);
    p_glBindBuffer(GL_SHADER_STORAGE_BUFFER, b);
    p_glBufferData(GL_SHADER_STORAGE_BUFFER, (GLsizeiptr)bytes, data, GL_DYNAMIC_COPY);
    return b;
}

static uint32_t g_rng = 0x9E3779B9u;
static float frand01(void) {
    g_rng = g_rng * 1664525u + 1013904223u;
    return (float)(g_rng >> 8) * (1.0f / 16777216.0f);
}

static void init_fluid_grid(SimTwoPhase3D *s) {
    const float FDX = 0.57f;
    memset(s->h_f_vel, 0, sizeof(s->h_f_vel));
    for (int z = 0; z < FZ; z++) {
        float vz = -9.12f + (z + 0.5f) * FDX;
        for (int y = 0; y < FY; y++) {
            float vy = 4.80f + (y + 0.5f) * FDX;
            float gR = glass_hw(vy);
            float ty = clampf((vy - 5.2f) / 26.8f, 0.0f, 1.0f);
            for (int x = 0; x < FX; x++) {
                float vx = -9.12f + (x + 0.5f) * FDX;
                int i = (z * FY + y) * FX + x;
                float r = hypotf(vx, vz);
                int inside = (vy >= 5.30f && vy <= 31.95f && r <= gR - 0.12f);
                s->h_f_mask[i] = inside ? 1u : 0u;
                /* Initial realistic stratified water temperature (38C top -> 55C base) */
                s->h_f_wt[i] = lerpf(38.0f, 55.0f, powf(ty, 0.85f));
            }
        }
    }
    p_glBindBuffer(GL_SHADER_STORAGE_BUFFER, s->buf_f_mask);
    p_glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof(s->h_f_mask), s->h_f_mask, GL_DYNAMIC_COPY);

    static float zeros_f[FNVOX];
    memset(zeros_f, 0, sizeof(zeros_f));
    for (int k = 0; k < 2; k++) {
        p_glBindBuffer(GL_SHADER_STORAGE_BUFFER, s->buf_f_vel[k]);
        p_glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof(s->h_f_vel), s->h_f_vel, GL_DYNAMIC_COPY);
        p_glBindBuffer(GL_SHADER_STORAGE_BUFFER, s->buf_f_water_t[k]);
        p_glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof(s->h_f_wt), s->h_f_wt, GL_DYNAMIC_COPY);
    }
    p_glBindBuffer(GL_SHADER_STORAGE_BUFFER, s->buf_f_press);
    p_glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof(zeros_f), zeros_f, GL_DYNAMIC_COPY);
    s->f_vel_cur = 0;
    s->f_wt_cur = 0;
}

static void init_particles_3d(SimTwoPhase3D *s) {
    g_rng = 0x5A17C0DEu;
    s->sim_time = 0.0f;
    s->cur = 0;
    s->step_idx = 0;
    memset(s->h_vel, 0, sizeof(s->h_vel));

    /* Realistic warm lamp in motion: ~55% base pool, ~25% rising mid-blob, ~20% cooling top blob */
    for (int i = 0; i < NPART; i++) {
        float x = 0, y = 29.0f, z = 0, T = 52.0f;
        if (i < 560) {
            float u = frand01(), v = frand01(), w = frand01();
            float r = sqrtf(u) * 5.6f;
            float ang = v * 6.2831853f;
            x = cosf(ang) * r;
            z = sinf(ang) * r;
            float dome = 1.0f - (r * r) / (6.4f * 6.4f);
            y = 31.85f - w * (3.6f * fmaxf(0.18f, dome));
            T = lerpf(48.0f, 66.0f, (y - 27.5f) / 4.2f) + (x > 0.0f ? 6.0f : -4.0f);
        } else if (i < 820) {
            float a = frand01() * 6.2831853f;
            float ct = frand01() * 2.0f - 1.0f;
            float st = sqrtf(fmaxf(0.0f, 1.0f - ct * ct));
            float rr = cbrtf(frand01()) * 2.55f;
            x = -1.6f + rr * st * cosf(a);
            y = 20.5f + rr * ct * 1.15f;
            z =  1.2f + rr * st * sinf(a);
            T = 65.0f;
        } else {
            float a = frand01() * 6.2831853f;
            float ct = frand01() * 2.0f - 1.0f;
            float st = sqrtf(fmaxf(0.0f, 1.0f - ct * ct));
            float rr = cbrtf(frand01()) * 2.15f;
            x =  1.3f + rr * st * cosf(a);
            y = 10.8f + rr * ct;
            z = -1.1f + rr * st * sinf(a);
            T = 38.0f;
        }
        y = clampf(y, 5.8f, 31.85f);
        float max_r = fmaxf(0.6f, glass_hw(y) - 0.85f);
        float r_xz = hypotf(x, z);
        if (r_xz > max_r) { x *= max_r / r_xz; z *= max_r / r_xz; }
        s->h_pos[i * 4 + 0] = x;
        s->h_pos[i * 4 + 1] = y;
        s->h_pos[i * 4 + 2] = z;
        s->h_pos[i * 4 + 3] = T;
    }

    for (int k = 0; k < 2; k++) {
        p_glBindBuffer(GL_SHADER_STORAGE_BUFFER, s->buf_pos[k]);
        p_glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof(s->h_pos), s->h_pos, GL_DYNAMIC_COPY);
        p_glBindBuffer(GL_SHADER_STORAGE_BUFFER, s->buf_vel[k]);
        p_glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof(s->h_vel), s->h_vel, GL_DYNAMIC_COPY);
    }
    init_fluid_grid(s);
}

static void init_glitter_3d(SimTwoPhase3D *s) {
    uint32_t saved_rng = g_rng;
    g_rng = 0x61177E85u;
    float h_gpos[NGLITTER * 4];
    float h_grot[NGLITTER * 4];
    for (int i = 0; i < NGLITTER; i++) {
        /* Distribute uniformly by volume through the conical glass chamber */
        float uY = frand01();
        float y = lerpf(5.85f, 30.65f, powf(uY, 0.72f));
        float maxR = fmaxf(0.55f, glass_hw(y) - 0.45f);
        float r = sqrtf(frand01()) * maxR;
        float ang = frand01() * 6.2831853f;
        h_gpos[i * 4 + 0] = cosf(ang) * r;
        h_gpos[i * 4 + 1] = y;
        h_gpos[i * 4 + 2] = sinf(ang) * r;
        h_gpos[i * 4 + 3] = frand01();
        float ct = frand01() * 2.0f - 1.0f;
        float st = sqrtf(fmaxf(0.0f, 1.0f - ct * ct));
        float phi = frand01() * 6.2831853f;
        h_grot[i * 4 + 0] = st * cosf(phi);
        h_grot[i * 4 + 1] = ct;
        h_grot[i * 4 + 2] = st * sinf(phi);
        h_grot[i * 4 + 3] = frand01() * 6.2831853f;
    }
    p_glBindBuffer(GL_SHADER_STORAGE_BUFFER, s->buf_glit_pos);
    p_glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof(h_gpos), h_gpos, GL_DYNAMIC_COPY);
    p_glBindBuffer(GL_SHADER_STORAGE_BUFFER, s->buf_glit_rot);
    p_glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof(h_grot), h_grot, GL_DYNAMIC_COPY);
    uint32_t *zacc = calloc((size_t)OUT_PIX * 4u, sizeof(uint32_t));
    if (zacc) {
        p_glBindBuffer(GL_SHADER_STORAGE_BUFFER, s->buf_glit_acc);
        p_glBufferData(GL_SHADER_STORAGE_BUFFER, (GLsizeiptr)((size_t)OUT_PIX * 4u * sizeof(uint32_t)), zacc, GL_DYNAMIC_COPY);
        free(zacc);
    }
    g_rng = saved_rng;
}

static void init_sim3d(SimTwoPhase3D *s) {
    memset(s, 0, sizeof(*s));
    s->prog_f_clear   = compile_cs(CS_F_P2G_CLEAR,   "f_clear");
    s->prog_f_splat   = compile_cs(CS_F_P2G_SPLAT,   "f_splat");
    s->prog_f_resolve = compile_cs(CS_F_P2G_RESOLVE, "f_resolve");
    s->prog_f_smooth  = compile_cs(CS_F_SMOOTH_1D,   "f_smooth");
    s->prog_f_grad    = compile_cs(CS_F_GRAD,        "f_grad");
    s->prog_f_csf     = compile_cs(CS_F_CSF,         "f_csf");
    s->prog_f_advect  = compile_cs(CS_F_ADVECT_FORCE,"f_advect");
    s->prog_f_div     = compile_cs(CS_F_DIV,         "f_div");
    s->prog_f_sor     = compile_cs(CS_F_SOR,         "f_sor");
    s->prog_f_project = compile_cs(CS_F_PROJECT,     "f_project");

    s->prog_dens      = compile_cs(CS_SPH_DENSITY,   "sph_dens");
    s->prog_step      = compile_cs(CS_WAX_FLIP_STEP, "wax_flip");

    s->prog_clear     = compile_cs(CS_CLEAR_VOL,     "vol_clear");
    s->prog_splat     = compile_cs(CS_SPLAT_VOL,     "vol_splat");
    s->prog_resolve   = compile_cs(CS_RESOLVE_VOL,   "vol_resolve");
    s->prog_smooth    = compile_cs(CS_SMOOTH_1D,     "vol_smooth");
    s->prog_ray       = compile_cs(CS_RAYMARCH,      "vol_raymarch");
    s->prog_glit_step = compile_cs(CS_GLITTER_STEP,  "glit_step");
    s->prog_glit_splat= compile_cs(CS_GLITTER_SPLAT, "glit_splat");
    s->prog_glit_blend= compile_cs(CS_GLITTER_BLEND, "glit_blend");

    /* Particle SSBOs */
    s->buf_pos[0]   = make_ssbo(sizeof(s->h_pos), NULL);
    s->buf_pos[1]   = make_ssbo(sizeof(s->h_pos), NULL);
    s->buf_vel[0]   = make_ssbo(sizeof(s->h_vel), NULL);
    s->buf_vel[1]   = make_ssbo(sizeof(s->h_vel), NULL);
    s->buf_norm     = make_ssbo(NPART * 4 * sizeof(float), NULL);

    /* 32x48x32 Two-Phase Fluid SSBOs */
    s->buf_f_mask     = make_ssbo(FNVOX * sizeof(uint32_t), NULL);
    s->buf_f_acc_w    = make_ssbo(FNVOX * sizeof(uint32_t), NULL);
    s->buf_f_acc_t    = make_ssbo(FNVOX * sizeof(uint32_t), NULL);
    s->buf_f_acc_vx   = make_ssbo(FNVOX * sizeof(int32_t), NULL);
    s->buf_f_acc_vy   = make_ssbo(FNVOX * sizeof(int32_t), NULL);
    s->buf_f_acc_vz   = make_ssbo(FNVOX * sizeof(int32_t), NULL);
    s->buf_f_vel[0]   = make_ssbo(FNVOX * 4 * sizeof(float), NULL);
    s->buf_f_vel[1]   = make_ssbo(FNVOX * 4 * sizeof(float), NULL);
    s->buf_f_vel_old  = make_ssbo(FNVOX * 4 * sizeof(float), NULL);
    s->buf_f_vel_del  = make_ssbo(FNVOX * 4 * sizeof(float), NULL);
    s->buf_f_water_t[0] = make_ssbo(FNVOX * sizeof(float), NULL);
    s->buf_f_water_t[1] = make_ssbo(FNVOX * sizeof(float), NULL);
    s->buf_f_wax_t    = make_ssbo(FNVOX * sizeof(float), NULL);
    s->buf_f_phi[0]   = make_ssbo(FNVOX * sizeof(float), NULL);
    s->buf_f_phi[1]   = make_ssbo(FNVOX * sizeof(float), NULL);
    s->buf_f_grad     = make_ssbo(FNVOX * 4 * sizeof(float), NULL);
    s->buf_f_csf      = make_ssbo(FNVOX * 4 * sizeof(float), NULL);
    s->buf_f_div      = make_ssbo(FNVOX * sizeof(float), NULL);
    s->buf_f_press    = make_ssbo(FNVOX * sizeof(float), NULL);

    /* 56x84x56 Render Volume SSBOs */
    s->buf_acc_phi    = make_ssbo(NVOX * sizeof(uint32_t), NULL);
    s->buf_acc_temp   = make_ssbo(NVOX * sizeof(uint32_t), NULL);
    s->buf_phi_vis[0] = make_ssbo(NVOX * sizeof(float), NULL);
    s->buf_phi_vis[1] = make_ssbo(NVOX * sizeof(float), NULL);
    s->buf_temp_vis   = make_ssbo(NVOX * sizeof(float), NULL);
    s->buf_out        = make_ssbo(OUT_PIX * sizeof(uint32_t), NULL);
    s->buf_depth      = make_ssbo(OUT_PIX * sizeof(float), NULL);
    s->buf_glit_pos   = make_ssbo(NGLITTER * 4 * sizeof(float), NULL);
    s->buf_glit_rot   = make_ssbo(NGLITTER * 4 * sizeof(float), NULL);
    s->buf_glit_acc   = make_ssbo((size_t)OUT_PIX * 4u * sizeof(uint32_t), NULL);

    init_particles_3d(s);
    init_glitter_3d(s);
}

static inline void dispatch_fluid(void) {
    p_glDispatchCompute(FX / 4, FY / 4, FZ / 4);
    p_glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
}

static inline void dispatch_vol(void) {
    p_glDispatchCompute(VX / 4, VY / 4, VZ / 4);
    p_glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
}

/* Full 3D Two-Phase Step:
   1. P2G: Splat wax parcels onto 32x48x32 fluid grid (phi, waxT, coupled velocity)
   2. 3D Young-Laplace CSF curvature field on 32x48x32
   3. Two-Phase Navier-Stokes Advection + Variable Viscosity + Real Water Thermal Convection + Buoyancy + CSF
   4. Incompressible Red-Black SOR Pressure Projection (div(u) = 0 in sealed conical glass!)
   5. G2P PIC/FLIP + Local SPH Spacing + 1/R Thermal Exchange with Live 3D Water Temperature! */
static void step_twophase_3d(SimTwoPhase3D *s, float dt, float visc, float size_val, float boost) {
    s->sim_time += dt;
    s->step_idx++;
    float sz_u = clampf((size_val - 0.40f) / 0.70f, 0.0f, 1.0f);

    /* Slightly trimmer wax fill (~18-20% bottle volume like a real Mathmos/Lava Lite) so a rising
       alien-head and a descending cool blob have clean water clearance to pass side-by-side in 3D! */
    float h = 1.66f;
    s->h_sph = h;
    float rho_rest = 2.48f;
    float stiff = 98.0f;
    float coh = lerpf(0.011f, 0.017f, sz_u);
    /* Lower Bond number (Bo = drho*g*R^2 / sigma): stronger Young-Laplace capillary pressure
       + freely flowing low-viscosity water -> fat bulbous alien-head crowns & crisp neck pinch-offs! */
    float sigma_grid = lerpf(3.20f, 4.60f, sz_u);
    float curv_part  = lerpf(2.05f, 3.10f, sz_u);
    float nu_water    = 0.020f;
    float nu_wax_hot  = lerpf(0.10f, 0.25f, visc);
    float nu_wax_cool = lerpf(0.24f, 0.44f, visc);
    float visc_hot    = lerpf(0.14f, 0.36f, visc);
    float visc_cool   = lerpf(0.36f, 0.90f, visc);
    float gravity     = lerpf(51.0f, 41.0f, sz_u);
    float splat_r_f   = lerpf(1.24f, 1.40f, sz_u);
    float phi_scale_f = lerpf(1.90f, 2.25f, sz_u);

    /* 1) P2G Clear + Splat + Resolve on 32x48x32 */
    p_glUseProgram(s->prog_f_clear);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, s->buf_f_acc_w);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, s->buf_f_acc_t);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, s->buf_f_acc_vx);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 3, s->buf_f_acc_vy);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 4, s->buf_f_acc_vz);
    dispatch_fluid();

    p_glUseProgram(s->prog_f_splat);
    p_glUniform1f(p_glGetUniformLocation(s->prog_f_splat, "u_splatR"), splat_r_f);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, s->buf_pos[s->cur]);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, s->buf_vel[s->cur]);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, s->buf_f_acc_w);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 3, s->buf_f_acc_t);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 4, s->buf_f_acc_vx);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 5, s->buf_f_acc_vy);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 6, s->buf_f_acc_vz);
    p_glDispatchCompute(NPART / 128, 1, 1);
    p_glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

    p_glUseProgram(s->prog_f_resolve);
    p_glUniform1f(p_glGetUniformLocation(s->prog_f_resolve, "u_phiScale"), phi_scale_f);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, s->buf_f_mask);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, s->buf_f_acc_w);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, s->buf_f_acc_t);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 3, s->buf_f_acc_vx);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 4, s->buf_f_acc_vy);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 5, s->buf_f_acc_vz);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 6, s->buf_f_vel[s->f_vel_cur]);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 7, s->buf_f_vel_old);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 8, s->buf_f_phi[0]);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 9, s->buf_f_wax_t);
    dispatch_fluid();

    /* 2) Smooth phi (1 pass X->Y->Z) + 3D Young-Laplace CSF curvature on 32x48x32 */
    p_glUseProgram(s->prog_f_smooth);
    GLint loc_fax = p_glGetUniformLocation(s->prog_f_smooth, "u_axis");
    p_glUniform1i(loc_fax, 0);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, s->buf_f_phi[0]);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, s->buf_f_phi[1]);
    dispatch_fluid();
    p_glUniform1i(loc_fax, 1);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, s->buf_f_phi[1]);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, s->buf_f_phi[0]);
    dispatch_fluid();
    p_glUniform1i(loc_fax, 2);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, s->buf_f_phi[0]);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, s->buf_f_phi[1]);
    dispatch_fluid();

    p_glUseProgram(s->prog_f_grad);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, s->buf_f_phi[1]);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, s->buf_f_grad);
    dispatch_fluid();

    p_glUseProgram(s->prog_f_csf);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, s->buf_f_grad);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, s->buf_f_csf);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, s->buf_f_phi[1]);
    dispatch_fluid();

    /* 3) Two-Phase Navier-Stokes Advection + Variable Viscosity + Water Convection + Buoyancy + CSF */
    int f_vel_star = 1 - s->f_vel_cur;
    int f_wt_nxt   = 1 - s->f_wt_cur;
    p_glUseProgram(s->prog_f_advect);
    p_glUniform1f(p_glGetUniformLocation(s->prog_f_advect, "u_dt"), dt);
    p_glUniform1f(p_glGetUniformLocation(s->prog_f_advect, "u_time"), s->sim_time);
    p_glUniform1f(p_glGetUniformLocation(s->prog_f_advect, "u_gravity"), gravity);
    p_glUniform1f(p_glGetUniformLocation(s->prog_f_advect, "u_sigma"), sigma_grid);
    p_glUniform1f(p_glGetUniformLocation(s->prog_f_advect, "u_nuWater"), nu_water);
    p_glUniform1f(p_glGetUniformLocation(s->prog_f_advect, "u_nuWaxHot"), nu_wax_hot);
    p_glUniform1f(p_glGetUniformLocation(s->prog_f_advect, "u_nuWaxCool"), nu_wax_cool);
    p_glUniform1f(p_glGetUniformLocation(s->prog_f_advect, "u_boost"), boost);
    p_glUniform1f(p_glGetUniformLocation(s->prog_f_advect, "u_sizeU"), sz_u);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, s->buf_f_mask);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, s->buf_f_vel[s->f_vel_cur]);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, s->buf_f_vel[f_vel_star]);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 3, s->buf_f_water_t[s->f_wt_cur]);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 4, s->buf_f_water_t[f_wt_nxt]);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 5, s->buf_f_phi[1]);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 6, s->buf_f_wax_t);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 7, s->buf_f_csf);
    dispatch_fluid();
    s->f_wt_cur = f_wt_nxt;

    /* 4) Incompressible Projection: Divergence -> 12 Red-Black SOR pairs (24 passes) -> Subtract grad(p) */
    p_glUseProgram(s->prog_f_div);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, s->buf_f_mask);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, s->buf_f_vel[f_vel_star]);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, s->buf_f_div);
    dispatch_fluid();

    p_glUseProgram(s->prog_f_sor);
    GLint loc_col = p_glGetUniformLocation(s->prog_f_sor, "u_color");
    p_glUniform1f(p_glGetUniformLocation(s->prog_f_sor, "u_dt"), dt);
    p_glUniform1f(p_glGetUniformLocation(s->prog_f_sor, "u_omega"), 1.62f);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, s->buf_f_mask);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, s->buf_f_div);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, s->buf_f_press);
    for (int it = 0; it < 16; it++) {
        p_glUniform1i(loc_col, 0);
        dispatch_fluid();
        p_glUniform1i(loc_col, 1);
        dispatch_fluid();
    }

    p_glUseProgram(s->prog_f_project);
    p_glUniform1f(p_glGetUniformLocation(s->prog_f_project, "u_dt"), dt);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, s->buf_f_mask);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, s->buf_f_press);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, s->buf_f_vel[f_vel_star]);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 3, s->buf_f_vel_old);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 4, s->buf_f_vel[s->f_vel_cur]);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 5, s->buf_f_vel_del);
    dispatch_fluid();

    /* 5) Wax Parcel Density + Hybrid PIC/FLIP Transfer + Real Water Thermal Exchange */
    p_glUseProgram(s->prog_dens);
    p_glUniform1f(p_glGetUniformLocation(s->prog_dens, "u_h"), h);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, s->buf_pos[s->cur]);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, s->buf_norm);
    p_glDispatchCompute(NPART / 128, 1, 1);
    p_glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

    int nxt = 1 - s->cur;
    p_glUseProgram(s->prog_step);
    p_glUniform1f(p_glGetUniformLocation(s->prog_step, "u_dt"), dt);
    p_glUniform1f(p_glGetUniformLocation(s->prog_step, "u_time"), s->sim_time);
    p_glUniform1f(p_glGetUniformLocation(s->prog_step, "u_h"), h);
    p_glUniform1f(p_glGetUniformLocation(s->prog_step, "u_rhoRest"), rho_rest);
    p_glUniform1f(p_glGetUniformLocation(s->prog_step, "u_stiff"), stiff);
    p_glUniform1f(p_glGetUniformLocation(s->prog_step, "u_coh"), coh);
    p_glUniform1f(p_glGetUniformLocation(s->prog_step, "u_curv"), curv_part);
    p_glUniform1f(p_glGetUniformLocation(s->prog_step, "u_viscHot"), visc_hot);
    p_glUniform1f(p_glGetUniformLocation(s->prog_step, "u_viscCool"), visc_cool);
    p_glUniform1f(p_glGetUniformLocation(s->prog_step, "u_flipAlpha"), 0.72f);
    p_glUniform1f(p_glGetUniformLocation(s->prog_step, "u_boost"), boost);
    p_glUniform1f(p_glGetUniformLocation(s->prog_step, "u_sizeU"), sz_u);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, s->buf_pos[s->cur]);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, s->buf_vel[s->cur]);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, s->buf_norm);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 3, s->buf_pos[nxt]);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 4, s->buf_vel[nxt]);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 5, s->buf_f_vel[s->f_vel_cur]);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 6, s->buf_f_vel_del);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 7, s->buf_f_water_t[s->f_wt_cur]);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 8, s->buf_f_csf);
    p_glDispatchCompute(NPART / 128, 1, 1);
    p_glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
    s->cur = nxt;

    /* 6. Advect & tumble 3D glitter micro-flakes in the live Navier-Stokes water currents */
    p_glUseProgram(s->prog_glit_step);
    p_glUniform1f(p_glGetUniformLocation(s->prog_glit_step, "u_dt"), dt);
    p_glUniform1f(p_glGetUniformLocation(s->prog_glit_step, "u_time"), s->sim_time);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, s->buf_glit_pos);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, s->buf_glit_rot);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, s->buf_f_vel[s->f_vel_cur]);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 3, s->buf_f_phi[0]);
    p_glDispatchCompute((NGLITTER + 63) / 64, 1, 1);
    p_glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
}

typedef struct {
    const char *id;
    float rgb[3];
    float spec;
} MetalFinish;

static const MetalFinish METALS[4] = {
    { "silver", {0.92f, 0.92f, 0.94f}, 0.32f },
    { "black",  {0.20f, 0.20f, 0.23f}, 0.20f },
    { "brass",  {0.88f, 0.72f, 0.34f}, 0.44f },
    { "copper", {0.86f, 0.49f, 0.33f}, 0.40f },
};

static const MetalFinish *find_metal(const char *buf) {
    for (int i = 0; i < 4; i++) {
        char pat[48];
        snprintf(pat, sizeof(pat), "\"metal\":\"%s\"", METALS[i].id);
        if (strstr(buf, pat)) return &METALS[i];
        snprintf(pat, sizeof(pat), "\"metal\": \"%s\"", METALS[i].id);
        if (strstr(buf, pat)) return &METALS[i];
    }
    return &METALS[0];
}

static void render_twophase_3d(SimTwoPhase3D *s, float yaw, float pitch, float size_val, float boost,
                               const Palette *pal, const MetalFinish *metal, float glass_opacity,
                               float glitter_density, float glitter_size, int glitter_mode, const float glitter_rgb[3]) {
    if (!metal) metal = &METALS[0];
    static const float def_glit[3] = {0.93f, 0.95f, 1.0f};
    if (!glitter_rgb) glitter_rgb = def_glit;
    glass_opacity = clampf(glass_opacity, 0.08f, 1.0f);
    glitter_density = clampf(glitter_density, 0.0f, 1.0f);
    glitter_size = clampf(glitter_size, 0.0f, 1.0f);
    float sz_u = clampf((size_val - 0.40f) / 0.70f, 0.0f, 1.0f);
    float splat_r = lerpf(1.62f, 1.88f, sz_u);
    float iso_scale = lerpf(3.05f, 3.60f, sz_u);

    p_glUseProgram(s->prog_clear);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, s->buf_acc_phi);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, s->buf_acc_temp);
    dispatch_vol();

    p_glUseProgram(s->prog_splat);
    p_glUniform1f(p_glGetUniformLocation(s->prog_splat, "u_splatR"), splat_r);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, s->buf_pos[s->cur]);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, s->buf_acc_phi);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, s->buf_acc_temp);
    p_glDispatchCompute(NPART / 128, 1, 1);
    p_glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

    p_glUseProgram(s->prog_resolve);
    p_glUniform1f(p_glGetUniformLocation(s->prog_resolve, "u_isoScale"), iso_scale);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, s->buf_acc_phi);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, s->buf_acc_temp);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, s->buf_phi_vis[0]);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 3, s->buf_temp_vis);
    dispatch_vol();

    /* Double 3D Gaussian smooth (X->Y->Z x2) for a smooth glass-silk wax surface */
    p_glUseProgram(s->prog_smooth);
    GLint loc_ax = p_glGetUniformLocation(s->prog_smooth, "u_axis");
    for (int pass = 0; pass < 2; pass++) {
        GLuint a = (pass == 0) ? s->buf_phi_vis[0] : s->buf_phi_vis[1];
        GLuint b = (pass == 0) ? s->buf_phi_vis[1] : s->buf_phi_vis[0];
        p_glUniform1i(loc_ax, 0);
        p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, a);
        p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, b);
        dispatch_vol();
        p_glUniform1i(loc_ax, 1);
        p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, b);
        p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, a);
        dispatch_vol();
        p_glUniform1i(loc_ax, 2);
        p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, a);
        p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, b);
        dispatch_vol();
    }

    p_glUseProgram(s->prog_ray);
    p_glUniform1f(p_glGetUniformLocation(s->prog_ray, "u_yaw"), yaw);
    p_glUniform1f(p_glGetUniformLocation(s->prog_ray, "u_pitch"), pitch);
    p_glUniform1f(p_glGetUniformLocation(s->prog_ray, "u_heaterBoost"), boost);
    p_glUniform3f(p_glGetUniformLocation(s->prog_ray, "u_liqCenter"), pal->liq_center[0], pal->liq_center[1], pal->liq_center[2]);
    p_glUniform3f(p_glGetUniformLocation(s->prog_ray, "u_liqEdge"), pal->liq_edge[0], pal->liq_edge[1], pal->liq_edge[2]);
    p_glUniform3f(p_glGetUniformLocation(s->prog_ray, "u_liqTop"), pal->liq_top[0], pal->liq_top[1], pal->liq_top[2]);
    p_glUniform3f(p_glGetUniformLocation(s->prog_ray, "u_waxDark"), pal->wax_dark[0], pal->wax_dark[1], pal->wax_dark[2]);
    p_glUniform3f(p_glGetUniformLocation(s->prog_ray, "u_waxMid"), pal->wax_mid[0], pal->wax_mid[1], pal->wax_mid[2]);
    p_glUniform3f(p_glGetUniformLocation(s->prog_ray, "u_waxHot"), pal->wax_hot[0], pal->wax_hot[1], pal->wax_hot[2]);
    p_glUniform3f(p_glGetUniformLocation(s->prog_ray, "u_glow"), pal->glow[0], pal->glow[1], pal->glow[2]);
    p_glUniform3f(p_glGetUniformLocation(s->prog_ray, "u_baseTint"), pal->base_tint[0], pal->base_tint[1], pal->base_tint[2]);
    p_glUniform3f(p_glGetUniformLocation(s->prog_ray, "u_metalCol"), metal->rgb[0], metal->rgb[1], metal->rgb[2]);
    p_glUniform1f(p_glGetUniformLocation(s->prog_ray, "u_metalSpec"), metal->spec);
    p_glUniform1f(p_glGetUniformLocation(s->prog_ray, "u_glassOpacity"), glass_opacity);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, s->buf_phi_vis[0]);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, s->buf_temp_vis);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, s->buf_out);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 3, s->buf_depth);
    p_glDispatchCompute((OUT_W + 15) / 16, (OUT_H + 15) / 16, 1);
    p_glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT | GL_BUFFER_UPDATE_BARRIER_BIT);

    int active_glit = (int)roundf(glitter_density * (float)NGLITTER);
    if (active_glit > 0) {
        p_glUseProgram(s->prog_glit_splat);
        p_glUniform1i(p_glGetUniformLocation(s->prog_glit_splat, "u_activeCount"), active_glit);
        p_glUniform1i(p_glGetUniformLocation(s->prog_glit_splat, "u_glitterMode"), glitter_mode ? 1 : 0);
        p_glUniform1f(p_glGetUniformLocation(s->prog_glit_splat, "u_glitterSize"), glitter_size);
        p_glUniform3f(p_glGetUniformLocation(s->prog_glit_splat, "u_glitterCol"), glitter_rgb[0], glitter_rgb[1], glitter_rgb[2]);
        p_glUniform3f(p_glGetUniformLocation(s->prog_glit_splat, "u_liqCenter"), pal->liq_center[0], pal->liq_center[1], pal->liq_center[2]);
        p_glUniform3f(p_glGetUniformLocation(s->prog_glit_splat, "u_waxHot"), pal->wax_hot[0], pal->wax_hot[1], pal->wax_hot[2]);
        p_glUniform1f(p_glGetUniformLocation(s->prog_glit_splat, "u_yaw"), yaw);
        p_glUniform1f(p_glGetUniformLocation(s->prog_glit_splat, "u_pitch"), pitch);
        p_glUniform1f(p_glGetUniformLocation(s->prog_glit_splat, "u_heaterBoost"), boost);
        p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, s->buf_glit_pos);
        p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, s->buf_glit_rot);
        p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, s->buf_depth);
        p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 3, s->buf_glit_acc);
        p_glDispatchCompute((active_glit + 63) / 64, 1, 1);
        p_glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

        p_glUseProgram(s->prog_glit_blend);
        p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, s->buf_out);
        p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, s->buf_glit_acc);
        p_glDispatchCompute((OUT_W + 15) / 16, (OUT_H + 15) / 16, 1);
        p_glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT | GL_BUFFER_UPDATE_BARRIER_BIT);
    }

    p_glBindBuffer(GL_SHADER_STORAGE_BUFFER, s->buf_out);
    p_glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof(s->h_rgba), s->h_rgba);
}

/* Ground-truth two-phase telemetry (wax blobs + real 3D water flow & temperature!) */
static int analyze_twophase(SimTwoPhase3D *s, float *out_avg_t, float *out_max_t, float *out_com_y,
                            float *out_top_p, float *out_mid_p, float *out_bot_p,
                            int *out_orphans, int *out_nans, char *sizes_str, size_t sizes_cap,
                            float *out_w_spd, float *out_w_tmin, float *out_w_tmax) {
    p_glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
    p_glBindBuffer(GL_SHADER_STORAGE_BUFFER, s->buf_pos[s->cur]);
    p_glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof(s->h_pos), s->h_pos);

    if (out_w_spd || out_w_tmin || out_w_tmax) {
        p_glBindBuffer(GL_SHADER_STORAGE_BUFFER, s->buf_f_vel[s->f_vel_cur]);
        p_glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof(s->h_f_vel), s->h_f_vel);
        p_glBindBuffer(GL_SHADER_STORAGE_BUFFER, s->buf_f_water_t[s->f_wt_cur]);
        p_glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof(s->h_f_wt), s->h_f_wt);
        double spd_sum = 0.0; int wcnt = 0;
        float tmin = 999.0f, tmax = -999.0f;
        for (int i = 0; i < FNVOX; i++) {
            if (!s->h_f_mask[i]) continue;
            float phi = s->h_f_vel[i * 4 + 3];
            float wt = s->h_f_wt[i];
            if (wt < tmin) tmin = wt;
            if (wt > tmax) tmax = wt;
            if (phi < 0.05f) {
                float ux = s->h_f_vel[i * 4 + 0], uy = s->h_f_vel[i * 4 + 1], uz = s->h_f_vel[i * 4 + 2];
                spd_sum += sqrtf(ux * ux + uy * uy + uz * uz);
                wcnt++;
            }
        }
        if (out_w_spd)  *out_w_spd  = wcnt > 0 ? (float)(spd_sum / wcnt) : 0.0f;
        if (out_w_tmin) *out_w_tmin = tmin;
        if (out_w_tmax) *out_w_tmax = tmax;
    }

    double t_sum = 0, y_sum = 0;
    float max_t = 20.0f;
    int top_c = 0, mid_c = 0, bot_c = 0, nans = 0;
    for (int i = 0; i < NPART; i++) {
        float x = s->h_pos[i * 4 + 0], y = s->h_pos[i * 4 + 1], z = s->h_pos[i * 4 + 2], T = s->h_pos[i * 4 + 3];
        if (!isfinite(x) || !isfinite(y) || !isfinite(z) || !isfinite(T)) { nans++; continue; }
        t_sum += T; y_sum += y;
        if (T > max_t) max_t = T;
        if (y < 13.5f) top_c++;
        else if (y < 23.0f) mid_c++;
        else bot_c++;
    }
    if (out_avg_t) *out_avg_t = (float)(t_sum / NPART);
    if (out_max_t) *out_max_t = max_t;
    if (out_com_y) *out_com_y = (float)(y_sum / NPART);
    if (out_top_p) *out_top_p = (float)top_c * 100.0f / NPART;
    if (out_mid_p) *out_mid_p = (float)mid_c * 100.0f / NPART;
    if (out_bot_p) *out_bot_p = (float)bot_c * 100.0f / NPART;
    if (out_nans)  *out_nans  = nans;

    uint8_t vis[NPART];
    int q[NPART];
    int comp_sizes[64];
    int n_comp = 0, orphans = 0;
    memset(vis, 0, sizeof(vis));
    float link_d = s->h_sph * 0.94f;
    float link2 = link_d * link_d;

    for (int i = 0; i < NPART; i++) {
        if (vis[i]) continue;
        int head = 0, tail = 0;
        q[tail++] = i;
        vis[i] = 1;
        while (head < tail) {
            int u = q[head++];
            float ux = s->h_pos[u * 4 + 0], uy = s->h_pos[u * 4 + 1], uz = s->h_pos[u * 4 + 2];
            for (int v = 0; v < NPART; v++) {
                if (vis[v]) continue;
                float dx = ux - s->h_pos[v * 4 + 0];
                float dy = uy - s->h_pos[v * 4 + 1];
                float dz = uz - s->h_pos[v * 4 + 2];
                if (dx * dx + dy * dy + dz * dz < link2) {
                    vis[v] = 1;
                    q[tail++] = v;
                }
            }
        }
        if (tail >= 16) {
            if (n_comp < 64) comp_sizes[n_comp++] = tail;
        } else {
            orphans += tail;
        }
    }
    for (int a = 0; a < n_comp; a++) {
        for (int b = a + 1; b < n_comp; b++) {
            if (comp_sizes[b] > comp_sizes[a]) {
                int tmp = comp_sizes[a]; comp_sizes[a] = comp_sizes[b]; comp_sizes[b] = tmp;
            }
        }
    }
    if (out_orphans) *out_orphans = orphans;
    if (sizes_str && sizes_cap > 0) {
        size_t pos = 0;
        pos += (size_t)snprintf(sizes_str + pos, sizes_cap - pos, "[");
        for (int a = 0; a < n_comp && a < 6 && pos + 8 < sizes_cap; a++) {
            pos += (size_t)snprintf(sizes_str + pos, sizes_cap - pos, "%s%d", a ? "," : "", comp_sizes[a]);
        }
        snprintf(sizes_str + pos, sizes_cap - pos, "]");
    }
    return n_comp;
}

static int parse_hex_color(const char *buf, const char *key, float out[3]) {
    char pat[48];
    snprintf(pat, sizeof(pat), "\"%s\":\"#", key);
    const char *p = strstr(buf, pat);
    if (!p) {
        snprintf(pat, sizeof(pat), "\"%s\": \"#", key);
        p = strstr(buf, pat);
    }
    if (!p) return 0;
    const char *h = strchr(p, '#');
    if (!h || strlen(h) < 7) return 0;
    unsigned int rgb = 0;
    if (sscanf(h + 1, "%6x", &rgb) != 1) return 0;
    out[0] = ((rgb >> 16) & 0xFFu) / 255.0f;
    out[1] = ((rgb >> 8) & 0xFFu) / 255.0f;
    out[2] = (rgb & 0xFFu) / 255.0f;
    return 1;
}

static void build_custom_palette(const float wax[3], const float liq[3], Palette *out) {
    out->id = "custom";
    const float hot_white[3] = {1.00f, 0.96f, 0.94f};
    for (int c = 0; c < 3; c++) {
        out->liq_center[c] = clampf(liq[c], 0.0f, 1.0f);
        out->liq_edge[c]   = clampf(liq[c] * 0.36f, 0.0f, 1.0f);
        out->liq_top[c]    = clampf(liq[c] * 0.72f, 0.0f, 1.0f);
        out->wax_mid[c]    = clampf(wax[c], 0.0f, 1.0f);
        out->wax_dark[c]   = clampf(wax[c] * 0.56f, 0.0f, 1.0f);
        out->wax_hot[c]    = clampf(lerpf(wax[c], hot_white[c], 0.62f), 0.0f, 1.0f);
        out->glow[c]       = clampf(lerpf(liq[c], wax[c], 0.45f) * 1.15f, 0.0f, 1.0f);
        out->base_tint[c]  = clampf(wax[c] * 0.92f, 0.0f, 1.0f);
    }
}

static const Palette *find_palette(const char *buf, Palette *custom_storage) {
    /* If custom hex colors are supplied, match any exact curated studio preset first,
       otherwise synthesize a full physically-shaded 8-color palette from waxHex + liqHex! */
    float wax[3], liq[3];
    if (custom_storage && parse_hex_color(buf, "waxHex", wax) && parse_hex_color(buf, "liqHex", liq)) {
        for (int i = 0; i < 5; i++) {
            float dw = fabsf(wax[0] - PALETTES[i].wax_mid[0])
                     + fabsf(wax[1] - PALETTES[i].wax_mid[1])
                     + fabsf(wax[2] - PALETTES[i].wax_mid[2]);
            float dl = fabsf(liq[0] - PALETTES[i].liq_center[0])
                     + fabsf(liq[1] - PALETTES[i].liq_center[1])
                     + fabsf(liq[2] - PALETTES[i].liq_center[2]);
            if (dw < 0.03f && dl < 0.03f) return &PALETTES[i];
        }
        build_custom_palette(wax, liq, custom_storage);
        return custom_storage;
    }
    for (int i = 0; i < 5; i++) {
        char needle[48];
        snprintf(needle, sizeof(needle), "\"palette\":\"%s\"", PALETTES[i].id);
        if (strstr(buf, needle)) return &PALETTES[i];
        snprintf(needle, sizeof(needle), "\"palette\": \"%s\"", PALETTES[i].id);
        if (strstr(buf, needle)) return &PALETTES[i];
    }
    return &PALETTES[0];
}

int main(int argc, char **argv) {
    signal(SIGTERM, on_signal);
    signal(SIGINT, on_signal);
    init_headless_gl();

    static SimTwoPhase3D sim;
    init_sim3d(&sim);

    if (argc >= 2 && strcmp(argv[1], "--capture") == 0) {
        int warmup  = argc >= 3 ? atoi(argv[2]) : 2650;
        int nframes = argc >= 4 ? atoi(argv[3]) : 90;
        int spf     = argc >= 5 ? atoi(argv[4]) : 5;
        const char *prefix = argc >= 6 ? argv[5] : "/tmp/mt_cap";
        int pal_idx = argc >= 7 ? atoi(argv[6]) : 0;
        float glass_op = argc >= 8 ? clampf(strtof(argv[7], NULL), 0.10f, 1.0f) : 1.0f;
        int metal_idx = argc >= 9 ? atoi(argv[8]) : 0;
        float glit_dens = argc >= 10 ? clampf(strtof(argv[9], NULL), 0.0f, 1.0f) : 0.0f;
        int glit_mode = (argc >= 11 && strcmp(argv[10], "iridescent") == 0) ? 1 : 0;
        float glit_rgb[3] = {0.93f, 0.95f, 1.0f};
        if (argc >= 12 && argv[11][0] == '#' && strlen(argv[11]) >= 7) {
            unsigned int rgb = 0;
            if (sscanf(argv[11] + 1, "%6x", &rgb) == 1) {
                glit_rgb[0] = ((rgb >> 16) & 0xFFu) / 255.0f;
                glit_rgb[1] = ((rgb >> 8) & 0xFFu) / 255.0f;
                glit_rgb[2] = (rgb & 0xFFu) / 255.0f;
            }
        }
        float glit_size = argc >= 13 ? clampf(strtof(argv[12], NULL), 0.0f, 1.0f) : 0.28f;
        if (pal_idx < 0 || pal_idx > 4) pal_idx = 0;
        if (metal_idx < 0 || metal_idx > 3) metal_idx = 0;
        float size_val = 0.62f, visc = 0.50f;
        for (int k = 0; k < warmup; k++) {
            step_twophase_3d(&sim, 0.065f, visc, size_val, 0.0f);
        }
        for (int f = 0; f < nframes; f++) {
            for (int s = 0; s < spf; s++) {
                step_twophase_3d(&sim, 0.065f, visc, size_val, 0.0f);
            }
            float yaw = 0.10f * sinf((float)f * 6.2831853f / (float)nframes);
            render_twophase_3d(&sim, yaw, 0.08f, size_val, 0.0f, &PALETTES[pal_idx], &METALS[metal_idx], glass_op,
                               glit_dens, glit_size, glit_mode, glit_rgb);
            char path[512];
            snprintf(path, sizeof(path), "%s_%04d.rgba", prefix, f);
            FILE *fp = fopen(path, "wb");
            if (fp) { fwrite(sim.h_rgba, 1, sizeof(sim.h_rgba), fp); fclose(fp); }
        }
        p_glFinish();
        printf("Captured %d frames (warmup=%d, spf=%d, pal=%s)\n", nframes, warmup, spf, PALETTES[pal_idx].id);
        return 0;
    }

    if (argc >= 2 && strcmp(argv[1], "--bench") == 0) {
        int steps = argc >= 3 ? atoi(argv[2]) : 2400;
        const char *prefix = (argc >= 4 && strcmp(argv[3], "-") != 0) ? argv[3] : NULL;
        float visc = argc >= 5 ? clampf(strtof(argv[4], NULL), 0.0f, 1.0f) : 0.50f;
        int pal_idx = argc >= 6 ? atoi(argv[5]) : 0;
        float size_val = argc >= 7 ? clampf(strtof(argv[6], NULL), 0.40f, 1.35f) : 0.62f;
        int mode_seq = (argc >= 8 && strcmp(argv[7], "seq") == 0);
        if (pal_idx < 0 || pal_idx > 4) pal_idx = 0;

        printf("3D Two-Phase NS+FLIP Renderer: %s | N=%d | Fluid=%dx%dx%d | Vol=%dx%dx%d | Out=%dx%d\n",
               (const char *)p_glGetString(GL_RENDERER), NPART, FX, FY, FZ, VX, VY, VZ, OUT_W, OUT_H);

        int snap_idx = 0;
        int snap_start = mode_seq ? (steps - 8 * 80) : (steps / 3);
        int snap_every = mode_seq ? 80 : ((steps - snap_start) / 8);
        if (snap_start < 0) snap_start = 0;
        if (snap_every < 1) snap_every = 1;
        double t0 = now_sec();

        for (int k = 1; k <= steps; k++) {
            step_twophase_3d(&sim, 0.065f, visc, size_val, 0.0f);
            if (k >= snap_start && ((k - snap_start) % snap_every == 0) && snap_idx < 8) {
                float avg_t = 0, max_t = 0, com_y = 0, top_p = 0, mid_p = 0, bot_p = 0;
                float w_spd = 0, w_tmin = 0, w_tmax = 0;
                int orphans = 0, nans = 0;
                char sbuf[64];
                int nblobs = analyze_twophase(&sim, &avg_t, &max_t, &com_y, &top_p, &mid_p, &bot_p,
                                              &orphans, &nans, sbuf, sizeof(sbuf),
                                              &w_spd, &w_tmin, &w_tmax);
                float yaw = mode_seq ? (0.12f * snap_idx) : ((float)snap_idx * (6.2831853f / 8.0f));
                render_twophase_3d(&sim, yaw, 0.08f, size_val, 0.0f, &PALETTES[pal_idx], &METALS[0], 1.0f, 0.0f, 0.28f, 0, NULL);
                printf("step %4d (t=%5.1f) | blobs=%d %-18s orph=%2d | T/M/B=%2.0f/%2.0f/%2.0f%% | comY=%5.2f | waxT=%4.1f/%4.1fC | H2O v=%.3f T=%.0f..%.0fC | nan=%d\n",
                       k, sim.sim_time, nblobs, sbuf, orphans, top_p, mid_p, bot_p, com_y, avg_t, max_t, w_spd, w_tmin, w_tmax, nans);
                if (prefix) {
                    char path[512];
                    snprintf(path, sizeof(path), "%s_%d.rgba", prefix, snap_idx++);
                    FILE *fp = fopen(path, "wb");
                    if (fp) { fwrite(sim.h_rgba, 1, sizeof(sim.h_rgba), fp); fclose(fp); }
                } else {
                    snap_idx++;
                }
            }
        }
        p_glFinish();
        double dt_wall = now_sec() - t0;

        double tr0 = now_sec();
        for (int r = 0; r < 20; r++) {
            step_twophase_3d(&sim, 0.065f, visc, size_val, 0.0f);
            step_twophase_3d(&sim, 0.065f, visc, size_val, 0.0f);
            render_twophase_3d(&sim, r * 0.1f, 0.08f, size_val, 0.0f, &PALETTES[pal_idx], &METALS[0], 1.0f, 0.0f, 0.28f, 0, NULL);
        }
        p_glFinish();
        double full_ms = (now_sec() - tr0) * 1000.0 / 20.0;
        printf("Done %d steps in %.3f s (%.3f ms/step) | Full 2-substep + 210x300 render: %.2f ms/frame\n",
               steps, dt_wall, dt_wall * 1000.0 / steps, full_ms);
        return 0;
    }

    /* Live daemon mode — private per-user runtime directory ($XDG_RUNTIME_DIR/magmatray) */
    char def_dir[256], def_shm[320], def_ctrl[320], bar_path[384], bar_tmp[400];
    const char *xdg = getenv("XDG_RUNTIME_DIR");
    if (xdg && xdg[0] == '/') {
        snprintf(def_dir, sizeof(def_dir), "%s/magmatray", xdg);
    } else {
        snprintf(def_dir, sizeof(def_dir), "/tmp/magmatray-%u", (unsigned)getuid());
    }
    mkdir(def_dir, 0700);
    snprintf(def_shm, sizeof(def_shm), "%s/3d.bin", def_dir);
    snprintf(def_ctrl, sizeof(def_ctrl), "%s/ctrl.json", def_dir);

    const char *shm_path = (argc >= 3 && strcmp(argv[1], "--daemon") == 0) ? argv[2] : def_shm;
    const char *ctrl_path = (argc >= 4) ? argv[3] : def_ctrl;
    {
        const char *slash = strrchr(shm_path, '/');
        if (slash) {
            size_t dlen = (size_t)(slash - shm_path);
            if (dlen >= sizeof(def_dir)) dlen = sizeof(def_dir) - 1;
            memcpy(def_dir, shm_path, dlen);
            def_dir[dlen] = '\0';
        }
        snprintf(bar_path, sizeof(bar_path), "%s/3d-bar.bin", def_dir);
        snprintf(bar_tmp, sizeof(bar_tmp), "%s/3d-bar.bin.tmp", def_dir);
    }

    int fd = open(shm_path, O_CREAT | O_RDWR, 0600);
    if (fd < 0 || ftruncate(fd, (off_t)SHM3D_TOTAL) != 0) return 1;
    uint8_t *mem = mmap(NULL, SHM3D_TOTAL, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (mem == MAP_FAILED) { close(fd); return 1; }

    Shm3DHeader *hdr = (Shm3DHeader *)mem;
    uint32_t *rgba_out = (uint32_t *)(mem + sizeof(Shm3DHeader));
    memset(hdr, 0, sizeof(Shm3DHeader));
    hdr->magic = SHM3D_MAGIC;
    hdr->version = 3;
    hdr->width = OUT_W;
    hdr->height = OUT_H;

    float c_speed = 0.28f, c_visc = 0.50f, c_size = 0.62f, c_boost = 0.0f, c_glass_op = 1.0f;
    float c_glit_dens = 0.0f, c_glit_size = 0.28f;
    int c_glit_mode = 0; /* 0 = custom metallic color, 1 = iridescent */
    float c_glit_rgb[3] = {0.93f, 0.95f, 1.0f};
    float c_yaw = 0.0f, c_pitch = 0.08f, auto_spin = 0.0f;
    float cur_yaw = 0.0f;
    int c_paused = 0;
    const Palette *c_pal = &PALETTES[0];
    const MetalFinish *c_metal = &METALS[0];
    Palette custom_pal;
    memset(&custom_pal, 0, sizeof(custom_pal));
    uint32_t c_hb = 0, last_hb = 0;
    double last_hb_change = now_sec();
    float avg_t = 54.0f, max_t = 70.0f;
    int nans = 0;
    float last_r_yaw = -999.0f, last_r_pitch = -999.0f, last_r_size = -1.0f, last_r_op = -1.0f;
    float last_r_glit_d = -1.0f, last_r_glit_s = -1.0f, last_r_glit_r = -1.0f, last_r_glit_g = -1.0f, last_r_glit_b = -1.0f;
    int last_r_glit_m = -1;
    const Palette *last_r_pal = NULL;
    const MetalFinish *last_r_metal = NULL;
    float last_r_wax0 = -1.0f, last_r_liq0 = -1.0f;

    {
        FILE *cf0 = fopen(ctrl_path, "rb");
        if (cf0) {
            char buf[1024];
            size_t nr = fread(buf, 1, sizeof(buf) - 1, cf0);
            fclose(cf0);
            buf[nr] = '\0';
            char *p;
            if ((p = strstr(buf, "\"speed\":"))) c_speed = clampf(strtof(p + 8, NULL), 0.05f, 0.85f);
            if ((p = strstr(buf, "\"visc\":")))  c_visc  = clampf(strtof(p + 7, NULL), 0.0f, 1.0f);
            if ((p = strstr(buf, "\"size\":")))  c_size  = clampf(strtof(p + 7, NULL), 0.40f, 1.35f);
            if ((p = strstr(buf, "\"yaw\":")))   c_yaw   = strtof(p + 6, NULL);
            if ((p = strstr(buf, "\"pitch\":"))) c_pitch = clampf(strtof(p + 8, NULL), -0.45f, 0.45f);
            if ((p = strstr(buf, "\"autoSpin\":"))) auto_spin = (strstr(p + 11, "true") == p + 11) ? 1.0f : 0.0f;
            if ((p = strstr(buf, "\"floatOpacity\":"))) c_glass_op = clampf(strtof(p + 15, NULL), 0.10f, 1.0f);
            if ((p = strstr(buf, "\"glitterDensity\":"))) c_glit_dens = clampf(strtof(p + 17, NULL), 0.0f, 1.0f);
            if ((p = strstr(buf, "\"glitterSize\":"))) c_glit_size = clampf(strtof(p + 14, NULL), 0.0f, 1.0f);
            c_glit_mode = (strstr(buf, "\"glitterMode\":\"iridescent\"") || strstr(buf, "\"glitterMode\": \"iridescent\"")) ? 1 : 0;
            parse_hex_color(buf, "glitterHex", c_glit_rgb);
            c_pal = find_palette(buf, &custom_pal);
            c_metal = find_metal(buf);
        }
    }

    /* Fast warm-up so water convection & wax plumes are already alive on launch */
    for (int w = 0; w < 180; w++) {
        step_twophase_3d(&sim, 0.065f, c_visc, c_size, 0.0f);
    }

    int poll_div = 0;
    while (g_running) {
        double f0 = now_sec();
        if (c_paused || (poll_div++ % 2) == 0) {
            FILE *cf = fopen(ctrl_path, "rb");
            if (cf) {
                char buf[1024];
                size_t nr = fread(buf, 1, sizeof(buf) - 1, cf);
                fclose(cf);
                buf[nr] = '\0';
                char *p;
                if ((p = strstr(buf, "\"speed\":"))) c_speed = clampf(strtof(p + 8, NULL), 0.05f, 0.85f);
                if ((p = strstr(buf, "\"visc\":")))  c_visc  = clampf(strtof(p + 7, NULL), 0.0f, 1.0f);
                if ((p = strstr(buf, "\"size\":")))  c_size  = clampf(strtof(p + 7, NULL), 0.40f, 1.35f);
                if ((p = strstr(buf, "\"boost\":"))) c_boost = clampf(strtof(p + 8, NULL), 0.0f, 2.2f);
                if ((p = strstr(buf, "\"yaw\":")))   c_yaw   = strtof(p + 6, NULL);
                if ((p = strstr(buf, "\"pitch\":"))) c_pitch = clampf(strtof(p + 8, NULL), -0.45f, 0.45f);
                if ((p = strstr(buf, "\"autoSpin\":"))) auto_spin = (strstr(p + 11, "true") == p + 11) ? 1.0f : 0.0f;
                if ((p = strstr(buf, "\"paused\":"))) c_paused = (strstr(p + 9, "true") == p + 9);
                if ((p = strstr(buf, "\"floatOpacity\":"))) c_glass_op = clampf(strtof(p + 15, NULL), 0.10f, 1.0f);
                if ((p = strstr(buf, "\"glitterDensity\":"))) c_glit_dens = clampf(strtof(p + 17, NULL), 0.0f, 1.0f);
            if ((p = strstr(buf, "\"glitterSize\":"))) c_glit_size = clampf(strtof(p + 14, NULL), 0.0f, 1.0f);
                c_glit_mode = (strstr(buf, "\"glitterMode\":\"iridescent\"") || strstr(buf, "\"glitterMode\": \"iridescent\"")) ? 1 : 0;
                parse_hex_color(buf, "glitterHex", c_glit_rgb);
                if ((p = strstr(buf, "\"hb\":"))) c_hb = (uint32_t)strtoul(p + 5, NULL, 10);
                c_pal = find_palette(buf, &custom_pal);
                c_metal = find_metal(buf);
                if (strstr(buf, "\"mode\":\"cfd3d\"") == NULL && strstr(buf, "\"mode\": \"cfd3d\"") == NULL) {
                    break;
                }
            }
        }

        if (c_hb != last_hb) { last_hb = c_hb; last_hb_change = f0; }
        else if (f0 - last_hb_change > 15.0) break;

        float su = clampf((c_speed - 0.05f) / 0.80f, 0.0f, 1.0f);
        if (auto_spin > 0.5f && !c_paused) {
            cur_yaw += lerpf(0.0025f, 0.010f, su);
        }
        float total_yaw = c_yaw + cur_yaw;

        int visual_dirty = (!c_paused)
            || (fabsf(total_yaw - last_r_yaw) > 1e-4f)
            || (fabsf(c_pitch - last_r_pitch) > 1e-4f)
            || (fabsf(c_size - last_r_size) > 1e-4f)
            || (fabsf(c_glass_op - last_r_op) > 1e-4f)
            || (fabsf(c_glit_dens - last_r_glit_d) > 1e-4f)
            || (fabsf(c_glit_size - last_r_glit_s) > 1e-4f)
            || (c_glit_mode != last_r_glit_m)
            || (fabsf(c_glit_rgb[0] - last_r_glit_r) > 1e-4f)
            || (fabsf(c_glit_rgb[1] - last_r_glit_g) > 1e-4f)
            || (fabsf(c_glit_rgb[2] - last_r_glit_b) > 1e-4f)
            || (c_pal != last_r_pal)
            || (c_metal != last_r_metal)
            || (fabsf(c_pal->wax_mid[0] - last_r_wax0) > 1e-4f)
            || (fabsf(c_pal->liq_center[0] - last_r_liq0) > 1e-4f);

        if (c_paused && !visual_dirty) {
            /* True zero-GPU sleep when paused (manual, battery, or fullscreen) */
            usleep(140000);
            continue;
        }

        if (!c_paused) {
            float total_dt = 0.014f + 0.056f * su + 0.230f * su * su;
            int substeps = (int)ceilf(total_dt / 0.075f);
            if (substeps < 1) substeps = 1;
            if (substeps > 4) substeps = 4;
            float dt = total_dt / (float)substeps;
            for (int ss = 0; ss < substeps; ss++) {
                step_twophase_3d(&sim, dt, c_visc, c_size, c_boost);
            }
            if ((hdr->frame_seq % 8) == 0) {
                analyze_twophase(&sim, &avg_t, &max_t, NULL, NULL, NULL, NULL, NULL, &nans, NULL, 0, NULL, NULL, NULL);
                if (nans > 0) init_particles_3d(&sim);
            }
        }

        render_twophase_3d(&sim, total_yaw, c_pitch, c_size, c_boost, c_pal, c_metal, c_glass_op,
                           c_glit_dens, c_glit_size, c_glit_mode, c_glit_rgb);
        last_r_yaw = total_yaw; last_r_pitch = c_pitch; last_r_size = c_size; last_r_op = c_glass_op;
        last_r_glit_d = c_glit_dens; last_r_glit_s = c_glit_size; last_r_glit_m = c_glit_mode;
        last_r_glit_r = c_glit_rgb[0]; last_r_glit_g = c_glit_rgb[1]; last_r_glit_b = c_glit_rgb[2];
        last_r_pal = c_pal; last_r_metal = c_metal;
        last_r_wax0 = c_pal->wax_mid[0]; last_r_liq0 = c_pal->liq_center[0];
        memcpy(rgba_out, sim.h_rgba, sizeof(sim.h_rgba));
        hdr->avg_wax_temp = avg_t;
        hdr->max_wax_temp = max_t;
        hdr->cur_yaw = total_yaw;
        hdr->cur_pitch = c_pitch;
        hdr->gpu_ms = (float)((now_sec() - f0) * 1000.0);
        __sync_synchronize();
        hdr->frame_seq++;

        if ((hdr->frame_seq % 2) == 0 || c_paused) {
            uint8_t bar_buf[16 + 28 * 40 * 4];
            uint32_t *bh = (uint32_t *)bar_buf;
            bh[0] = SHM3D_MAGIC; bh[1] = 28; bh[2] = 40; bh[3] = hdr->frame_seq;
            uint8_t *src = (uint8_t *)sim.h_rgba;
            uint8_t *dst = bar_buf + 16;
            for (int dy = 0; dy < 40; dy++) {
                int y0 = (dy * OUT_H) / 40, y1 = ((dy + 1) * OUT_H) / 40;
                for (int dx = 0; dx < 28; dx++) {
                    int x0 = (dx * OUT_W) / 28, x1 = ((dx + 1) * OUT_W) / 28;
                    uint32_t r = 0, g = 0, b = 0, a = 0, cnt = 0;
                    for (int sy = y0; sy < y1; sy++) {
                        for (int sx = x0; sx < x1; sx++) {
                            int o = (sy * OUT_W + sx) * 4;
                            uint32_t pa = src[o + 3];
                            r += src[o] * pa; g += src[o + 1] * pa; b += src[o + 2] * pa; a += pa; cnt++;
                        }
                    }
                    int bo = (dy * 28 + dx) * 4;
                    if (a > 0) {
                        dst[bo] = (uint8_t)(r / a); dst[bo + 1] = (uint8_t)(g / a);
                        dst[bo + 2] = (uint8_t)(b / a); dst[bo + 3] = (uint8_t)(a / cnt);
                    } else {
                        dst[bo] = dst[bo + 1] = dst[bo + 2] = dst[bo + 3] = 0;
                    }
                }
            }
            int bfd = open(bar_tmp, O_CREAT | O_WRONLY | O_TRUNC, 0600);
            if (bfd >= 0) {
                (void)!write(bfd, bar_buf, sizeof(bar_buf));
                close(bfd);
                rename(bar_tmp, bar_path);
            }
        }

        double elapsed = now_sec() - f0;
        if (elapsed < 0.034) usleep((useconds_t)((0.034 - elapsed) * 1e6));
    }

    munmap(mem, SHM3D_TOTAL);
    close(fd);
    p_eglMakeCurrent(g_dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
    p_eglDestroyContext(g_dpy, g_ctx);
    p_eglTerminate(g_dpy);
    return 0;
}
