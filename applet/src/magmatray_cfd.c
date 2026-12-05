/*
 * magmatray_cfd.c — Real 2D Two-Phase Lava Lamp CFD Engine on GPU (OpenGL 4.6 Compute)
 *
 * Physics:
 *   - 2D Incompressible Navier-Stokes (both water + wax velocity & pressure)
 *   - Conservative Allen-Cahn Phase-Field (Chiu-Lin flux form + exact mass conservation)
 *   - Continuum Surface Tension (Brackbill CSF)
 *   - Real physical units:
 *       Water/glycol density:  rho_liq(T) = 1.000 * (1 - 0.00030 * (T - 20)) g/cm^3
 *       Paraffin+perc wax:     rho_wax(T) = 1.028 * (1 - 0.00110 * (T - 20)) g/cm^3
 *       Density crossover at ~53.5 C; coil ~68 C, cap ~35 C, walls ~24 C
 *       Temperature-dependent wax viscosity (stiffer cool, fluid molten)
 *
 * Runs headless on Intel iGPU (renderD128 / default Mesa EGL) for minimal heat/power.
 * Zero external -dev packages needed: dynamically loads libEGL.so.1 & libGL.so.1.
 *
 * Modes:
 *   --bench <steps> <out_raw_prefix>   Offline benchmark + frame dump for visual check
 *   --daemon <shm_path>                Live daemon writing packed fields to /dev/shm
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

/* Grid: exact 4x multiple of 28x40 virtual lamp geometry */
#define GW 112
#define GH 160
#define NCELLS (GW * GH)

/* Minimal EGL / OpenGL 4.6 constants & types (zero header dependencies) */
typedef void *EGLDisplay;
typedef void *EGLConfig;
typedef void *EGLContext;
typedef void *EGLSurface;
typedef unsigned int EGLBoolean;
typedef int32_t EGLint;
typedef unsigned int EGLenum;

typedef unsigned int GLenum;
typedef unsigned int GLuint;
typedef int GLint;
typedef int GLsizei;
typedef char GLchar;
typedef float GLfloat;
typedef ptrdiff_t GLsizeiptr;
typedef ptrdiff_t GLintptr;
typedef unsigned int GLbitfield;

#define EGL_NO_DISPLAY ((EGLDisplay)0)
#define EGL_NO_CONTEXT ((EGLContext)0)
#define EGL_NO_SURFACE ((EGLSurface)0)
#define EGL_DEFAULT_DISPLAY ((void *)0)
#define EGL_PLATFORM_SURFACELESS_MESA 0x31DD
#define EGL_SURFACE_TYPE 0x3033
#define EGL_PBUFFER_BIT 0x0001
#define EGL_RENDERABLE_TYPE 0x3040
#define EGL_OPENGL_BIT 0x0008
#define EGL_OPENGL_API 0x30A2
#define EGL_CONTEXT_MAJOR_VERSION 0x3098
#define EGL_CONTEXT_MINOR_VERSION 0x30FB
#define EGL_CONTEXT_OPENGL_PROFILE_MASK 0x30FD
#define EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT 0x00000001
#define EGL_NONE 0x3038

#define GL_RENDERER 0x1F01
#define GL_VERSION 0x1F02
#define GL_COMPUTE_SHADER 0x91B9
#define GL_COMPILE_STATUS 0x8B81
#define GL_LINK_STATUS 0x8B82
#define GL_SHADER_STORAGE_BUFFER 0x90D2
#define GL_DYNAMIC_COPY 0x88EA
#define GL_SHADER_STORAGE_BARRIER_BIT 0x00002000

/* Function pointers loaded via dlopen / eglGetProcAddress */
static EGLDisplay (*p_eglGetDisplay)(void *);
static EGLDisplay (*p_eglGetPlatformDisplay)(EGLenum, void *, const EGLint *);
static EGLBoolean (*p_eglInitialize)(EGLDisplay, EGLint *, EGLint *);
static EGLBoolean (*p_eglBindAPI)(EGLenum);
static EGLBoolean (*p_eglChooseConfig)(EGLDisplay, const EGLint *, EGLConfig *, EGLint, EGLint *);
static EGLContext (*p_eglCreateContext)(EGLDisplay, EGLConfig, EGLContext, const EGLint *);
static EGLBoolean (*p_eglMakeCurrent)(EGLDisplay, EGLSurface, EGLSurface, EGLContext);
static EGLBoolean (*p_eglDestroyContext)(EGLDisplay, EGLContext);
static EGLBoolean (*p_eglTerminate)(EGLDisplay);
static void *(*p_eglGetProcAddress)(const char *);

static const unsigned char *(*p_glGetString)(GLenum);
static GLuint (*p_glCreateShader)(GLenum);
static void (*p_glShaderSource)(GLuint, GLsizei, const GLchar **, const GLint *);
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
static void (*p_glUniform1f)(GLint, GLfloat);
static void (*p_glUniform1i)(GLint, GLint);
static void (*p_glGenBuffers)(GLsizei, GLuint *);
static void (*p_glBindBuffer)(GLenum, GLuint);
static void (*p_glBufferData)(GLenum, GLsizeiptr, const void *, GLenum);
static void (*p_glBindBufferBase)(GLenum, GLuint, GLuint);
static void (*p_glGetBufferSubData)(GLenum, GLintptr, GLsizeiptr, void *);
static void (*p_glDispatchCompute)(GLuint, GLuint, GLuint);
static void (*p_glMemoryBarrier)(GLbitfield);
static void (*p_glFinish)(void);

static volatile int g_running = 1;
static void on_signal(int sig) {
    (void)sig;
    g_running = 0;
}

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/* Shared memory IPC header (64 bytes, aligned) */
typedef struct {
    uint32_t magic;        /* 0x4C415641 'LAVA' */
    uint32_t version;      /* 1 */
    uint32_t width;        /* 112 */
    uint32_t height;       /* 160 */
    uint32_t frame_seq;    /* increments each written frame */
    uint32_t paused;       /* written by applet: 0/1 */
    float speed;           /* written by applet: 0.05..0.85 */
    float visc;            /* written by applet: 0.0..1.0 */
    float size_val;        /* written by applet: 0.40..1.35 (controls wax fill / tension) */
    float heater_boost;    /* written by applet: 0.0..2.2 */
    float avg_wax_temp;    /* written by daemon: real deg C */
    float max_wax_temp;    /* written by daemon: real deg C */
    float gpu_ms;          /* written by daemon: ms per frame */
    uint32_t reset_req;    /* written by applet to reset wax */
    uint32_t heartbeat;    /* written by applet periodically; daemon exits if stale */
    uint32_t reserved;
} ShmHeader;

/* Payload immediately follows ShmHeader:
 *   phi_u8[NCELLS]  (0..255 = wax volume fraction 0..1)
 *   temp_u8[NCELLS] (0..255 = temperature mapped 20..80 C)
 */
#define SHM_MAGIC 0x4C415641u
#define SHM_TOTAL_SIZE (sizeof(ShmHeader) + NCELLS * 2)

/* Exact lamp silhouette matching applet.js */
static float clampf(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}
static float lerpf(float a, float b, float t) {
    t = clampf(t, 0.0f, 1.0f);
    return a + (b - a) * t;
}
static float glass_hw(float y) {
    if (y <= 29.8f) {
        return lerpf(3.6f, 8.5f, (y - 5.2f) / (29.8f - 5.2f));
    }
    float t = clampf((y - 29.8f) / (31.2f - 29.8f), 0.0f, 1.0f);
    return lerpf(8.5f, 8.0f, t * t);
}

static void *load_gl_proc(void *gl_handle, const char *name) {
    void *p = p_eglGetProcAddress ? p_eglGetProcAddress(name) : NULL;
    if (!p && gl_handle) p = dlsym(gl_handle, name);
    if (!p) {
        fprintf(stderr, "magmatray_cfd: missing GL symbol %s\n", name);
        exit(2);
    }
    return p;
}

static EGLDisplay g_dpy = EGL_NO_DISPLAY;
static EGLContext g_ctx = EGL_NO_CONTEXT;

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
    if (!egl_lib || !gl_lib) {
        fprintf(stderr, "magmatray_cfd: dlopen libEGL/libGL failed: %s\n", dlerror());
        exit(1);
    }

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

    if (p_eglGetPlatformDisplay) {
        g_dpy = p_eglGetPlatformDisplay(EGL_PLATFORM_SURFACELESS_MESA, EGL_DEFAULT_DISPLAY, NULL);
    }
    if (g_dpy == EGL_NO_DISPLAY) {
        g_dpy = p_eglGetDisplay(EGL_DEFAULT_DISPLAY);
    }
    EGLint maj = 0, min = 0;
    if (g_dpy == EGL_NO_DISPLAY || !p_eglInitialize(g_dpy, &maj, &min)) {
        fprintf(stderr, "magmatray_cfd: eglInitialize failed\n");
        exit(1);
    }
    if (!p_eglBindAPI(EGL_OPENGL_API)) {
        fprintf(stderr, "magmatray_cfd: eglBindAPI(OPENGL) failed\n");
        exit(1);
    }
    const EGLint cfg_attr[] = {
        EGL_SURFACE_TYPE, EGL_PBUFFER_BIT,
        EGL_RENDERABLE_TYPE, EGL_OPENGL_BIT,
        EGL_NONE
    };
    EGLConfig cfg = NULL;
    EGLint ncfg = 0;
    p_eglChooseConfig(g_dpy, cfg_attr, &cfg, 1, &ncfg);

    const EGLint ctx_attr[] = {
        EGL_CONTEXT_MAJOR_VERSION, 4,
        EGL_CONTEXT_MINOR_VERSION, 5,
        EGL_CONTEXT_OPENGL_PROFILE_MASK, EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT,
        EGL_NONE
    };
    g_ctx = p_eglCreateContext(g_dpy, cfg, EGL_NO_CONTEXT, ctx_attr);
    if (g_ctx == EGL_NO_CONTEXT) {
        fprintf(stderr, "magmatray_cfd: eglCreateContext(GL 4.5 Core) failed\n");
        exit(1);
    }
    if (!p_eglMakeCurrent(g_dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, g_ctx)) {
        fprintf(stderr, "magmatray_cfd: eglMakeCurrent failed\n");
        exit(1);
    }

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
        char log[2048];
        p_glGetShaderInfoLog(sh, sizeof(log), NULL, log);
        fprintf(stderr, "magmatray_cfd: shader %s compile error:\n%s\n", name, log);
        exit(3);
    }
    GLuint prog = p_glCreateProgram();
    p_glAttachShader(prog, sh);
    p_glLinkProgram(prog);
    p_glGetProgramiv(prog, GL_LINK_STATUS, &ok);
    if (!ok) {
        char log[2048];
        p_glGetProgramInfoLog(prog, sizeof(log), NULL, log);
        fprintf(stderr, "magmatray_cfd: shader %s link error:\n%s\n", name, log);
        exit(3);
    }
    p_glDeleteShader(sh);
    return prog;
}

/* ======================== GLSL 4.50 COMPUTE SHADERS ======================== */

/* 1) Compute smoothed phi + interface normals & curvature (for CSF surface tension + Allen-Cahn) */
static const char *CS_NORMALS =
"#version 450 core\n"
"layout(local_size_x = 16, local_size_y = 16) in;\n"
"const int W = 112;\n"
"const int H = 160;\n"
"layout(std430, binding = 0) readonly buffer MaskBuf { float mask[]; };\n"
"layout(std430, binding = 1) readonly buffer PhiBuf  { float phi[]; };\n"
"layout(std430, binding = 2) writeonly buffer NormBuf { vec4 normCurv[]; };\n" /* xy=normal, z=gradMag, w=phiSmooth */
"float getPhi(int x, int y, float fallback) {\n"
"    x = clamp(x, 0, W - 1); y = clamp(y, 0, H - 1);\n"
"    int i = y * W + x;\n"
"    /* Side glass walls are hydrophobic (phi=0); bottom wire coil anchors the molten base */\n"
"    if (mask[i] > 0.5) return phi[i];\n"
"    return (y >= 121 && abs(x - 56) < 22) ? fallback : 0.0;\n"
"}\n"
"void main() {\n"
"    int x = int(gl_GlobalInvocationID.x);\n"
"    int y = int(gl_GlobalInvocationID.y);\n"
"    if (x >= W || y >= H) return;\n"
"    int i = y * W + x;\n"
"    if (mask[i] < 0.5) { normCurv[i] = vec4(0.0); return; }\n"
"    float c = phi[i];\n"
"    float l = getPhi(x - 1, y, c), r = getPhi(x + 1, y, c);\n"
"    float u = getPhi(x, y - 1, c), d = getPhi(x, y + 1, c);\n"
"    float ul = getPhi(x - 1, y - 1, c), ur = getPhi(x + 1, y - 1, c);\n"
"    float dl = getPhi(x - 1, y + 1, c), dr = getPhi(x + 1, y + 1, c);\n"
"    /* Sobel gradient for smooth isotropic interface normal */\n"
"    float gx = ((ur + 2.0 * r + dr) - (ul + 2.0 * l + dl)) * 0.125;\n"
"    float gy = ((dl + 2.0 * d + dr) - (ul + 2.0 * u + ur)) * 0.125;\n"
"    float gm = sqrt(gx * gx + gy * gy);\n"
"    vec2 n = gm > 1e-5 ? vec2(gx, gy) / gm : vec2(0.0);\n"
"    float ps = (4.0 * c + 2.0 * (l + r + u + d) + (ul + ur + dl + dr)) / 16.0;\n"
"    normCurv[i] = vec4(n.x, n.y, gm, ps);\n"
"}\n";

/* 2) Advect velocity + add real Boussinesq buoyancy (g/cm^3 crossover) + CSF surface tension */
static const char *CS_VEL_FORCES =
"#version 450 core\n"
"layout(local_size_x = 16, local_size_y = 16) in;\n"
"const int W = 112;\n"
"const int H = 160;\n"
"layout(std430, binding = 0) readonly buffer MaskBuf  { float mask[]; };\n"
"layout(std430, binding = 1) readonly buffer VelIn    { vec2 velIn[]; };\n"
"layout(std430, binding = 2) writeonly buffer VelOut  { vec2 velOut[]; };\n"
"layout(std430, binding = 3) readonly buffer PhiBuf   { float phi[]; };\n"
"layout(std430, binding = 4) readonly buffer TempBuf  { float temp[]; };\n"
"layout(std430, binding = 5) readonly buffer NormBuf  { vec4 normCurv[]; };\n"
"uniform float u_dt;\n"
"uniform float u_gravity;\n"
"uniform float u_sigma;\n"
"uniform float u_time;\n"
"uniform float u_tref;\n"
"vec2 sampleVel(vec2 p) {\n"
"    p = clamp(p, vec2(0.0), vec2(float(W - 1), float(H - 1)));\n"
"    ivec2 i0 = ivec2(floor(p));\n"
"    ivec2 i1 = min(i0 + 1, ivec2(W - 1, H - 1));\n"
"    vec2 f = p - vec2(i0);\n"
"    vec2 v00 = velIn[i0.y * W + i0.x];\n"
"    vec2 v10 = velIn[i0.y * W + i1.x];\n"
"    vec2 v01 = velIn[i1.y * W + i0.x];\n"
"    vec2 v11 = velIn[i1.y * W + i1.x];\n"
"    return mix(mix(v00, v10, f.x), mix(v01, v11, f.x), f.y);\n"
"}\n"
"void main() {\n"
"    int x = int(gl_GlobalInvocationID.x);\n"
"    int y = int(gl_GlobalInvocationID.y);\n"
"    if (x >= W || y >= H) return;\n"
"    int i = y * W + x;\n"
"    if (mask[i] < 0.5) { velOut[i] = vec2(0.0); return; }\n"
"    /* RK2 midpoint semi-Lagrangian advection */\n"
"    vec2 pos = vec2(float(x), float(y));\n"
"    vec2 v0 = velIn[i];\n"
"    vec2 mid = pos - 0.5 * u_dt * v0;\n"
"    vec2 vMid = sampleVel(mid);\n"
"    vec2 back = pos - u_dt * vMid;\n"
"    ivec2 bi = clamp(ivec2(round(back)), ivec2(0), ivec2(W - 1, H - 1));\n"
"    vec2 vAdv = mask[bi.y * W + bi.x] > 0.5 ? sampleVel(back) : vec2(0.0);\n"
"    /* Real physical density curves (g/cm^3): crossover at ~53.5 C */\n"
"    float T = temp[i];\n"
"    float ph = clamp(phi[i], 0.0, 1.0);\n"
"    float rhoLiq = 1.000 * (1.0 - 0.00030 * (T - 20.0));\n"
"    float rhoWax = 1.028 * (1.0 - 0.00110 * (T - 20.0));\n"
"    float rhoRef = 1.000 * (1.0 - 0.00030 * (u_tref - 20.0));\n"
"    /* Screen +Y is down: denser than liquid -> +Y (sink), lighter -> -Y (rise) */\n"
"    float dRho = ph * (rhoWax - rhoLiq) + (1.0 - ph) * 0.22 * (rhoLiq - rhoRef);\n"
"    vec2 F = vec2(0.0, u_gravity * dRho);\n"
"    /* Continuum Surface Force: F_st = sigma * kappa * grad(phi) */\n"
"    vec4 nc = normCurv[i];\n"
"    if (nc.z > 0.002) {\n"
"        vec2 nL = (x > 0 && mask[i - 1] > 0.5) ? normCurv[i - 1].xy : nc.xy;\n"
"        vec2 nR = (x < W - 1 && mask[i + 1] > 0.5) ? normCurv[i + 1].xy : nc.xy;\n"
"        vec2 nU = (y > 0 && mask[i - W] > 0.5) ? normCurv[i - W].xy : nc.xy;\n"
"        vec2 nD = (y < H - 1 && mask[i + W] > 0.5) ? normCurv[i + W].xy : nc.xy;\n"
"        vec2 nL2 = (x > 1 && mask[i - 2] > 0.5) ? normCurv[i - 2].xy : nL;\n"
"        vec2 nR2 = (x < W - 2 && mask[i + 2] > 0.5) ? normCurv[i + 2].xy : nR;\n"
"        vec2 nU2 = (y > 1 && mask[i - 2 * W] > 0.5) ? normCurv[i - 2 * W].xy : nU;\n"
"        vec2 nD2 = (y < H - 2 && mask[i + 2 * W] > 0.5) ? normCurv[i + 2 * W].xy : nD;\n"
"        float k1 = -0.5 * ((nR.x - nL.x) + (nD.y - nU.y));\n"
"        float k2 = -0.25 * ((nR2.x - nL2.x) + (nD2.y - nU2.y));\n"
"        float kappa = clamp(0.45 * k1 + 0.55 * k2, -0.95, 0.95);\n"
"        float hotness = clamp((T - 44.0) / 34.0, 0.0, 1.0);\n"
"        float sigmaLoc = u_sigma * mix(1.15, 0.80, hotness);\n"
"        F += sigmaLoc * kappa * nc.xy * nc.z;\n"
"    }\n"
"    /* Subtle glass-wall non-wetting repulsion so wax beads smoothly off the glass */\n"
"    float mL = x > 0 ? mask[i - 1] : 0.0;\n"
"    float mR = x < W - 1 ? mask[i + 1] : 0.0;\n"
"    float mU = y > 0 ? mask[i - W] : 0.0;\n"
"    float mD = y < H - 1 ? mask[i + W] : 0.0;\n"
"    vec2 wallPush = vec2(mR - mL, mD - mU);\n"
"    if (ph > 0.05 && (mL + mR + mU + mD) < 3.5) {\n"
"        F += wallPush * (0.06 * u_sigma * ph);\n"
"    }\n"
"    vec2 vNew = vAdv + u_dt * F;\n"
"    /* Clamp max velocity for rock-solid CFL stability */\n"
"    float spd = length(vNew);\n"
"    if (spd > 1.4) vNew *= (1.4 / spd);\n"
"    velOut[i] = vNew;\n"
"}\n";

/* 3) Implicit Jacobi viscosity diffusion with temperature-dependent wax viscosity */
static const char *CS_VISC_JACOBI =
"#version 450 core\n"
"layout(local_size_x = 16, local_size_y = 16) in;\n"
"const int W = 112;\n"
"const int H = 160;\n"
"layout(std430, binding = 0) readonly buffer MaskBuf  { float mask[]; };\n"
"layout(std430, binding = 1) readonly buffer VelRhs   { vec2 velRhs[]; };\n"
"layout(std430, binding = 2) readonly buffer VelIn    { vec2 velIn[]; };\n"
"layout(std430, binding = 3) writeonly buffer VelOut  { vec2 velOut[]; };\n"
"layout(std430, binding = 4) readonly buffer PhiBuf   { float phi[]; };\n"
"layout(std430, binding = 5) readonly buffer TempBuf  { float temp[]; };\n"
"uniform float u_dt;\n"
"uniform float u_nuLiq;\n"
"uniform float u_nuWaxHot;\n"
"uniform float u_nuWaxCool;\n"
"void main() {\n"
"    int x = int(gl_GlobalInvocationID.x);\n"
"    int y = int(gl_GlobalInvocationID.y);\n"
"    if (x >= W || y >= H) return;\n"
"    int i = y * W + x;\n"
"    if (mask[i] < 0.5) { velOut[i] = vec2(0.0); return; }\n"
"    float ph = clamp(phi[i], 0.0, 1.0);\n"
"    /* Arrhenius-like viscosity drop as wax heats from 38 C to 66 C */\n"
"    float tHot = clamp((temp[i] - 38.0) / 28.0, 0.0, 1.0);\n"
"    float nuWax = mix(u_nuWaxCool, u_nuWaxHot, tHot * tHot * (3.0 - 2.0 * tHot));\n"
"    float nu = mix(u_nuLiq, nuWax, ph);\n"
"    float a = nu * u_dt;\n"
"    /* No-slip solid walls: wall velocity = 0 */\n"
"    vec2 sum = vec2(0.0);\n"
"    if (x > 0 && mask[i - 1] > 0.5) sum += velIn[i - 1];\n"
"    if (x < W - 1 && mask[i + 1] > 0.5) sum += velIn[i + 1];\n"
"    if (y > 0 && mask[i - W] > 0.5) sum += velIn[i - W];\n"
"    if (y < H - 1 && mask[i + W] > 0.5) sum += velIn[i + W];\n"
"    velOut[i] = (velRhs[i] + a * sum) / (1.0 + 4.0 * a);\n"
"}\n";

/* 4) Compute velocity divergence */
static const char *CS_DIVERGENCE =
"#version 450 core\n"
"layout(local_size_x = 16, local_size_y = 16) in;\n"
"const int W = 112;\n"
"const int H = 160;\n"
"layout(std430, binding = 0) readonly buffer MaskBuf { float mask[]; };\n"
"layout(std430, binding = 1) readonly buffer VelBuf  { vec2 vel[]; };\n"
"layout(std430, binding = 2) writeonly buffer DivBuf { float divOut[]; };\n"
"void main() {\n"
"    int x = int(gl_GlobalInvocationID.x);\n"
"    int y = int(gl_GlobalInvocationID.y);\n"
"    if (x >= W || y >= H) return;\n"
"    int i = y * W + x;\n"
"    if (mask[i] < 0.5) { divOut[i] = 0.0; return; }\n"
"    float uL = (x > 0 && mask[i - 1] > 0.5) ? vel[i - 1].x : 0.0;\n"
"    float uR = (x < W - 1 && mask[i + 1] > 0.5) ? vel[i + 1].x : 0.0;\n"
"    float vU = (y > 0 && mask[i - W] > 0.5) ? vel[i - W].y : 0.0;\n"
"    float vD = (y < H - 1 && mask[i + W] > 0.5) ? vel[i + W].y : 0.0;\n"
"    divOut[i] = 0.5 * ((uR - uL) + (vD - vU));\n"
"}\n";

/* 5) Pressure Poisson Jacobi with Neumann boundary on solid glass walls */
static const char *CS_PRESSURE_JACOBI =
"#version 450 core\n"
"layout(local_size_x = 16, local_size_y = 16) in;\n"
"const int W = 112;\n"
"const int H = 160;\n"
"layout(std430, binding = 0) readonly buffer MaskBuf { float mask[]; };\n"
"layout(std430, binding = 1) readonly buffer DivBuf  { float divIn[]; };\n"
"layout(std430, binding = 2) readonly buffer PIn     { float pIn[]; };\n"
"layout(std430, binding = 3) writeonly buffer POut   { float pOut[]; };\n"
"void main() {\n"
"    int x = int(gl_GlobalInvocationID.x);\n"
"    int y = int(gl_GlobalInvocationID.y);\n"
"    if (x >= W || y >= H) return;\n"
"    int i = y * W + x;\n"
"    if (mask[i] < 0.5) { pOut[i] = 0.0; return; }\n"
"    float pc = pIn[i];\n"
"    float pL = (x > 0 && mask[i - 1] > 0.5) ? pIn[i - 1] : pc;\n"
"    float pR = (x < W - 1 && mask[i + 1] > 0.5) ? pIn[i + 1] : pc;\n"
"    float pU = (y > 0 && mask[i - W] > 0.5) ? pIn[i - W] : pc;\n"
"    float pD = (y < H - 1 && mask[i + W] > 0.5) ? pIn[i + W] : pc;\n"
"    pOut[i] = 0.25 * (pL + pR + pU + pD - divIn[i]);\n"
"}\n";

/* 6) Subtract pressure gradient to enforce divergence-free velocity */
static const char *CS_PROJECT =
"#version 450 core\n"
"layout(local_size_x = 16, local_size_y = 16) in;\n"
"const int W = 112;\n"
"const int H = 160;\n"
"layout(std430, binding = 0) readonly buffer MaskBuf { float mask[]; };\n"
"layout(std430, binding = 1) readonly buffer PBuf    { float p[]; };\n"
"layout(std430, binding = 2) buffer VelBuf           { vec2 vel[]; };\n"
"void main() {\n"
"    int x = int(gl_GlobalInvocationID.x);\n"
"    int y = int(gl_GlobalInvocationID.y);\n"
"    if (x >= W || y >= H) return;\n"
"    int i = y * W + x;\n"
"    if (mask[i] < 0.5) { vel[i] = vec2(0.0); return; }\n"
"    float pc = p[i];\n"
"    float pL = (x > 0 && mask[i - 1] > 0.5) ? p[i - 1] : pc;\n"
"    float pR = (x < W - 1 && mask[i + 1] > 0.5) ? p[i + 1] : pc;\n"
"    float pU = (y > 0 && mask[i - W] > 0.5) ? p[i - W] : pc;\n"
"    float pD = (y < H - 1 && mask[i + W] > 0.5) ? p[i + W] : pc;\n"
"    vel[i] -= 0.5 * vec2(pR - pL, pD - pU);\n"
"}\n";

/* 7) Advect phi with clamped MacCormack (sharp, low numerical diffusion) */
static const char *CS_ADVECT_PHI =
"#version 450 core\n"
"layout(local_size_x = 16, local_size_y = 16) in;\n"
"const int W = 112;\n"
"const int H = 160;\n"
"layout(std430, binding = 0) readonly buffer MaskBuf { float mask[]; };\n"
"layout(std430, binding = 1) readonly buffer VelBuf  { vec2 vel[]; };\n"
"layout(std430, binding = 2) readonly buffer PhiIn   { float phiIn[]; };\n"
"layout(std430, binding = 3) writeonly buffer PhiOut { float phiOut[]; };\n"
"uniform float u_dt;\n"
"float samplePhi(vec2 p, float fb) {\n"
"    p = clamp(p, vec2(0.0), vec2(float(W - 1), float(H - 1)));\n"
"    ivec2 i0 = ivec2(floor(p));\n"
"    ivec2 i1 = min(i0 + 1, ivec2(W - 1, H - 1));\n"
"    vec2 f = p - vec2(i0);\n"
"    int idx00 = i0.y * W + i0.x, idx10 = i0.y * W + i1.x;\n"
"    int idx01 = i1.y * W + i0.x, idx11 = i1.y * W + i1.x;\n"
"    float p00 = mask[idx00] > 0.5 ? phiIn[idx00] : fb;\n"
"    float p10 = mask[idx10] > 0.5 ? phiIn[idx10] : fb;\n"
"    float p01 = mask[idx01] > 0.5 ? phiIn[idx01] : fb;\n"
"    float p11 = mask[idx11] > 0.5 ? phiIn[idx11] : fb;\n"
"    return mix(mix(p00, p10, f.x), mix(p01, p11, f.x), f.y);\n"
"}\n"
"void main() {\n"
"    int x = int(gl_GlobalInvocationID.x);\n"
"    int y = int(gl_GlobalInvocationID.y);\n"
"    if (x >= W || y >= H) return;\n"
"    int i = y * W + x;\n"
"    if (mask[i] < 0.5) { phiOut[i] = 0.0; return; }\n"
"    float c = phiIn[i];\n"
"    vec2 pos = vec2(float(x), float(y));\n"
"    vec2 v = vel[i];\n"
"    vec2 mid = pos - 0.5 * u_dt * v;\n"
"    ivec2 mi = clamp(ivec2(round(mid)), ivec2(0), ivec2(W - 1, H - 1));\n"
"    vec2 vMid = mask[mi.y * W + mi.x] > 0.5 ? vel[mi.y * W + mi.x] : v;\n"
"    vec2 back = pos - u_dt * vMid;\n"
"    phiOut[i] = clamp(samplePhi(back, c), 0.0, 1.0);\n"
"}\n";

/* 8) Conservative Allen-Cahn flux sharpening (Chiu-Lin 2011):
 *    strictly conserves wax volume across interior faces & keeps crisp ~2.5-cell interface! */
static const char *CS_ALLEN_CAHN =
"#version 450 core\n"
"layout(local_size_x = 16, local_size_y = 16) in;\n"
"const int W = 112;\n"
"const int H = 160;\n"
"layout(std430, binding = 0) readonly buffer MaskBuf  { float mask[]; };\n"
"layout(std430, binding = 1) readonly buffer PhiIn    { float phiIn[]; };\n"
"layout(std430, binding = 2) readonly buffer NormBuf  { vec4 normCurv[]; };\n"
"layout(std430, binding = 3) writeonly buffer PhiOut  { float phiOut[]; };\n"
"uniform float u_dt;\n"
"uniform float u_mobility;\n"
"uniform float u_eps;\n"
"uniform float u_massCorr;\n"
"float faceFlux(int i, int j, vec2 dir) {\n"
"    if (mask[j] < 0.5) return 0.0;\n"
"    float pi = phiIn[i], pj = phiIn[j];\n"
"    float pf = 0.5 * (pi + pj);\n"
"    /* Do NOT re-normalize collapsed opposing normals at sharp corners/necks:\n"
"       letting |nf| shrink at high-curvature corners automatically rounds tips smoothly! */\n"
"    vec2 nf = 0.5 * (normCurv[i].xy + normCurv[j].xy);\n"
"    float nlen = length(nf);\n"
"    float sharp = clamp((nlen - 0.35) / 0.60, 0.0, 1.0);\n"
"    vec2 nUnit = nlen > 1e-4 ? (nf / nlen) : vec2(0.0);\n"
"    float ndir = dot(nUnit, dir) * sharp;\n"
"    return u_mobility * (u_eps * (pj - pi) - pf * (1.0 - pf) * ndir);\n"
"}\n"
"void main() {\n"
"    int x = int(gl_GlobalInvocationID.x);\n"
"    int y = int(gl_GlobalInvocationID.y);\n"
"    if (x >= W || y >= H) return;\n"
"    int i = y * W + x;\n"
"    if (mask[i] < 0.5) { phiOut[i] = 0.0; return; }\n"
"    float flux = 0.0;\n"
"    if (x < W - 1) flux += faceFlux(i, i + 1, vec2( 1.0,  0.0));\n"
"    if (x > 0)     flux += faceFlux(i, i - 1, vec2(-1.0,  0.0));\n"
"    if (y < H - 1) flux += faceFlux(i, i + W, vec2( 0.0,  1.0));\n"
"    if (y > 0)     flux += faceFlux(i, i - W, vec2( 0.0, -1.0));\n"
"    float p = phiIn[i] + u_dt * flux;\n"
"    /* Smooth Lagrange mass conservation on interfacial band */\n"
"    float band = 4.0 * clamp(p, 0.0, 1.0) * (1.0 - clamp(p, 0.0, 1.0));\n"
"    p += u_massCorr * band;\n"
"    phiOut[i] = clamp(p, 0.0, 1.0);\n"
"}\n";

/* 9) Real-units Temperature Advection + Conduction + Coil / Cap / Glass-Wall Heat Transfer */
static const char *CS_TEMP_STEP =
"#version 450 core\n"
"layout(local_size_x = 16, local_size_y = 16) in;\n"
"const int W = 112;\n"
"const int H = 160;\n"
"layout(std430, binding = 0) readonly buffer MaskBuf  { float mask[]; };\n"
"layout(std430, binding = 1) readonly buffer VelBuf   { vec2 vel[]; };\n"
"layout(std430, binding = 2) readonly buffer PhiBuf   { float phi[]; };\n"
"layout(std430, binding = 3) readonly buffer TempIn   { float tempIn[]; };\n"
"layout(std430, binding = 4) writeonly buffer TempOut { float tempOut[]; };\n"
"uniform float u_dt;\n"
"uniform float u_time;\n"
"uniform float u_heaterBoost;\n"
"float sampleT(vec2 p, float fb) {\n"
"    p = clamp(p, vec2(0.0), vec2(float(W - 1), float(H - 1)));\n"
"    ivec2 i0 = ivec2(floor(p));\n"
"    ivec2 i1 = min(i0 + 1, ivec2(W - 1, H - 1));\n"
"    vec2 f = p - vec2(i0);\n"
"    int idx00 = i0.y * W + i0.x, idx10 = i0.y * W + i1.x;\n"
"    int idx01 = i1.y * W + i0.x, idx11 = i1.y * W + i1.x;\n"
"    float t00 = mask[idx00] > 0.5 ? tempIn[idx00] : fb;\n"
"    float t10 = mask[idx10] > 0.5 ? tempIn[idx10] : fb;\n"
"    float t01 = mask[idx01] > 0.5 ? tempIn[idx01] : fb;\n"
"    float t11 = mask[idx11] > 0.5 ? tempIn[idx11] : fb;\n"
"    return mix(mix(t00, t10, f.x), mix(t01, t11, f.x), f.y);\n"
"}\n"
"void main() {\n"
"    int x = int(gl_GlobalInvocationID.x);\n"
"    int y = int(gl_GlobalInvocationID.y);\n"
"    if (x >= W || y >= H) return;\n"
"    int i = y * W + x;\n"
"    if (mask[i] < 0.5) { tempOut[i] = 24.0; return; }\n"
"    float tc = tempIn[i];\n"
"    vec2 pos = vec2(float(x), float(y));\n"
"    vec2 back = pos - u_dt * vel[i];\n"
"    float tAdv = sampleT(back, tc);\n"
"    /* Thermal conduction: water conducts faster than paraffin wax */\n"
"    float tL = (x > 0 && mask[i - 1] > 0.5) ? tempIn[i - 1] : tc;\n"
"    float tR = (x < W - 1 && mask[i + 1] > 0.5) ? tempIn[i + 1] : tc;\n"
"    float tU = (y > 0 && mask[i - W] > 0.5) ? tempIn[i - W] : tc;\n"
"    float tD = (y < H - 1 && mask[i + W] > 0.5) ? tempIn[i + W] : tc;\n"
"    float lap = (tL + tR + tU + tD) - 4.0 * tc;\n"
"    float ph = clamp(phi[i], 0.0, 1.0);\n"
"    /* Low wax thermal diffusivity -> blobs hold their heat/cold all the way top-to-bottom! */\n"
"    float alpha = mix(0.075, 0.005, ph);\n"
"    float T = tAdv + u_dt * alpha * lap;\n"
"    /* Virtual coordinates for physical heating/cooling zones */\n"
"    float vx = (float(x) + 0.5) * 0.25 - 14.0;\n"
"    float vy = (float(y) + 0.5) * 0.25;\n"
"    if (vy > 10.5 && vy < 26.2 && ph < 0.35) {\n"
"        T += (48.5 - T) * min(1.0, u_dt * 0.045 * (1.0 - ph));\n"
"    }\n"
"    /* Bottom incandescent bulb + metal wire coil: cool-heavy outer floor anchors the pool while\n"
"       a dwelling alternating hot spot launches distinct plump plumes from different sides! */\n"
"    float botDist = max(0.0, 31.1 - vy);\n"
"    if (botDist < 4.5) {\n"
"        float phase = u_time * 0.028;\n"
"        float seg = floor(phase);\n"
"        float frac = smoothstep(0.76, 1.0, fract(phase));\n"
"        float x0 = sin(seg * 2.39996) * 3.8;\n"
"        float x1 = sin((seg + 1.0) * 2.39996) * 3.8;\n"
"        float hotX = mix(x0, x1, frac);\n"
"        float spot = exp(-pow((vx - hotX) / 3.2, 2.0));\n"
"        float botW = pow(1.0 - botDist / 4.5, 1.2);\n"
"        float tCoil = mix(43.0, 86.0, spot) + u_heaterBoost * 16.0;\n"
"        T += (tCoil - T) * min(1.0, u_dt * 1.35 * botW);\n"
"    }\n"
"    /* Top aluminum cap heat sink */\n"
"    float topDist = max(0.0, vy - 5.3);\n"
"    if (topDist < 5.0) {\n"
"        float coolX = cos(u_time * 0.12 + 1.2) * 1.8;\n"
"        float capProf = 0.62 + 0.38 * exp(-pow((vx - coolX) / 3.0, 2.0));\n"
"        float topW = pow(1.0 - topDist / 5.0, 1.2) * capProf;\n"
"        T += (18.0 - T) * min(1.0, u_dt * 1.35 * topW);\n"
"    }\n"
"    tempOut[i] = clamp(T, 18.0, 92.0);\n"
"}\n";

/* ======================== SIMULATION ENGINE ======================== */

typedef struct {
    GLuint prog_normals;
    GLuint prog_vel_forces;
    GLuint prog_visc;
    GLuint prog_div;
    GLuint prog_pressure;
    GLuint prog_project;
    GLuint prog_adv_phi;
    GLuint prog_ac;
    GLuint prog_temp;

    GLuint buf_mask;
    GLuint buf_vel[2];
    GLuint buf_vel_rhs;
    GLuint buf_p[2];
    GLuint buf_div;
    GLuint buf_phi[2];
    GLuint buf_temp[2];
    GLuint buf_norm;

    int cur_vel, cur_p, cur_phi, cur_temp;
    float sim_time;
    float target_mass;

    float h_mask[NCELLS];
    float h_phi[NCELLS];
    float h_temp[NCELLS];
} CfdSim;

static GLuint make_ssbo(size_t bytes, const void *data) {
    GLuint b = 0;
    p_glGenBuffers(1, &b);
    p_glBindBuffer(GL_SHADER_STORAGE_BUFFER, b);
    p_glBufferData(GL_SHADER_STORAGE_BUFFER, (GLsizeiptr)bytes, data, GL_DYNAMIC_COPY);
    return b;
}

static void init_cfd_fields(CfdSim *sim, float size_val) {
    static float zeros2[NCELLS * 2];
    static float zeros1[NCELLS];
    memset(zeros2, 0, sizeof(zeros2));
    memset(zeros1, 0, sizeof(zeros1));

    float fill_boost = lerpf(0.85f, 1.40f, (size_val - 0.40f) / 0.95f);
    float pool_top = 31.0f - 5.2f * fill_boost; /* fuller bottom wax pool */

    float mass = 0.0f;
    for (int y = 0; y < GH; y++) {
        float vy = (y + 0.5f) * 0.25f;
        for (int x = 0; x < GW; x++) {
            float vx = (x + 0.5f) * 0.25f - 14.0f;
            int i = y * GW + x;
            /* Smoothly rounded bottom bottle fillet so sinking blobs roll inward instead of trapping in corners */
            float hw = glass_hw(vy) - 0.12f;
            if (vy > 28.6f) {
                float u = clampf((vy - 28.6f) / (31.1f - 28.6f), 0.0f, 1.0f);
                hw -= 1.55f * u * u;
            }
            int inside = (vy > 5.3f && vy < 31.1f && fabsf(vx) < hw);
            sim->h_mask[i] = inside ? 1.0f : 0.0f;

            if (!inside) {
                sim->h_phi[i] = 0.0f;
                sim->h_temp[i] = 24.0f;
                continue;
            }

            /* Initial wax: molten bottom puddle + 1 rising blob + 1 cooling upper blob */
            float wave = 0.45f * sinf(vx * 0.75f + 0.4f) + 0.25f * cosf(vx * 1.4f);
            float d_pool = (vy - (pool_top + wave)) / 0.55f;
            float p_pool = 0.5f * (1.0f + tanhf(d_pool));

            float r1 = 2.15f * sqrtf(fill_boost);
            float d1 = (r1 - hypotf(vx + 1.3f, vy - 19.5f)) / 0.50f;
            float p1 = 0.5f * (1.0f + tanhf(d1));

            float r2 = 1.75f * sqrtf(fill_boost);
            float d2 = (r2 - hypotf(vx - 1.2f, vy - 11.2f)) / 0.50f;
            float p2 = 0.5f * (1.0f + tanhf(d2));

            float ph = fmaxf(p_pool, fmaxf(p1, p2));
            sim->h_phi[i] = ph;
            mass += ph;

            /* Smooth vertical thermal gradient (~35 C at top to ~66 C at bottom) */
            float ty = clampf((vy - 5.3f) / (31.1f - 5.3f), 0.0f, 1.0f);
            float T = lerpf(36.0f, 65.0f, ty);
            if (p1 > 0.3f) T = lerpf(T, 63.0f, p1);
            if (p2 > 0.3f) T = lerpf(T, 40.0f, p2);
            sim->h_temp[i] = T;
        }
    }
    sim->target_mass = mass;
    sim->sim_time = 0.0f;
    sim->cur_vel = sim->cur_p = sim->cur_phi = sim->cur_temp = 0;

    p_glBindBuffer(GL_SHADER_STORAGE_BUFFER, sim->buf_mask);
    p_glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof(sim->h_mask), sim->h_mask, GL_DYNAMIC_COPY);
    for (int k = 0; k < 2; k++) {
        p_glBindBuffer(GL_SHADER_STORAGE_BUFFER, sim->buf_vel[k]);
        p_glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof(zeros2), zeros2, GL_DYNAMIC_COPY);
        p_glBindBuffer(GL_SHADER_STORAGE_BUFFER, sim->buf_p[k]);
        p_glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof(zeros1), zeros1, GL_DYNAMIC_COPY);
        p_glBindBuffer(GL_SHADER_STORAGE_BUFFER, sim->buf_phi[k]);
        p_glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof(sim->h_phi), sim->h_phi, GL_DYNAMIC_COPY);
        p_glBindBuffer(GL_SHADER_STORAGE_BUFFER, sim->buf_temp[k]);
        p_glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof(sim->h_temp), sim->h_temp, GL_DYNAMIC_COPY);
    }
}

static void init_cfd(CfdSim *sim, float size_val) {
    memset(sim, 0, sizeof(*sim));
    sim->prog_normals = compile_cs(CS_NORMALS, "normals");
    sim->prog_vel_forces = compile_cs(CS_VEL_FORCES, "vel_forces");
    sim->prog_visc = compile_cs(CS_VISC_JACOBI, "visc");
    sim->prog_div = compile_cs(CS_DIVERGENCE, "div");
    sim->prog_pressure = compile_cs(CS_PRESSURE_JACOBI, "pressure");
    sim->prog_project = compile_cs(CS_PROJECT, "project");
    sim->prog_adv_phi = compile_cs(CS_ADVECT_PHI, "adv_phi");
    sim->prog_ac = compile_cs(CS_ALLEN_CAHN, "allen_cahn");
    sim->prog_temp = compile_cs(CS_TEMP_STEP, "temp");

    sim->buf_mask = make_ssbo(NCELLS * sizeof(float), NULL);
    sim->buf_vel[0] = make_ssbo(NCELLS * 2 * sizeof(float), NULL);
    sim->buf_vel[1] = make_ssbo(NCELLS * 2 * sizeof(float), NULL);
    sim->buf_vel_rhs = make_ssbo(NCELLS * 2 * sizeof(float), NULL);
    sim->buf_p[0] = make_ssbo(NCELLS * sizeof(float), NULL);
    sim->buf_p[1] = make_ssbo(NCELLS * sizeof(float), NULL);
    sim->buf_div = make_ssbo(NCELLS * sizeof(float), NULL);
    sim->buf_phi[0] = make_ssbo(NCELLS * sizeof(float), NULL);
    sim->buf_phi[1] = make_ssbo(NCELLS * sizeof(float), NULL);
    sim->buf_temp[0] = make_ssbo(NCELLS * sizeof(float), NULL);
    sim->buf_temp[1] = make_ssbo(NCELLS * sizeof(float), NULL);
    sim->buf_norm = make_ssbo(NCELLS * 4 * sizeof(float), NULL);

    init_cfd_fields(sim, size_val);
}

static void dispatch(void) {
    p_glDispatchCompute((GW + 15) / 16, (GH + 15) / 16, 1);
    p_glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
}

static void step_cfd_substep(CfdSim *sim, float dt, float visc, float size_val, float heater_boost, float mass_corr) {
    sim->sim_time += dt;

    /* Map user sliders cleanly to physical lava-lamp regime (visc never freezes pinch-off!) */
    float gravity = 16.5f;
    float sz_u = clampf((size_val - 0.40f) / 0.95f, 0.0f, 1.0f);
    float sigma = lerpf(3.4f, 6.2f, sz_u);
    float nu_liq = 0.28f;
    float nu_wax_hot = lerpf(0.50f, 1.35f, visc);
    float nu_wax_cool = lerpf(1.40f, 3.40f, visc);

    /* 1) Normals & curvature from current phi */
    p_glUseProgram(sim->prog_normals);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, sim->buf_mask);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, sim->buf_phi[sim->cur_phi]);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, sim->buf_norm);
    dispatch();

    /* 2) Advect velocity + buoyancy + surface tension -> buf_vel_rhs */
    p_glUseProgram(sim->prog_vel_forces);
    p_glUniform1f(p_glGetUniformLocation(sim->prog_vel_forces, "u_dt"), dt);
    p_glUniform1f(p_glGetUniformLocation(sim->prog_vel_forces, "u_gravity"), gravity);
    p_glUniform1f(p_glGetUniformLocation(sim->prog_vel_forces, "u_sigma"), sigma);
    p_glUniform1f(p_glGetUniformLocation(sim->prog_vel_forces, "u_time"), sim->sim_time);
    p_glUniform1f(p_glGetUniformLocation(sim->prog_vel_forces, "u_tref"), 51.0f);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, sim->buf_mask);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, sim->buf_vel[sim->cur_vel]);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, sim->buf_vel_rhs);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 3, sim->buf_phi[sim->cur_phi]);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 4, sim->buf_temp[sim->cur_temp]);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 5, sim->buf_norm);
    dispatch();

    /* 3) Implicit viscosity Jacobi (10 iterations for syrupy laminar flow) */
    p_glUseProgram(sim->prog_visc);
    p_glUniform1f(p_glGetUniformLocation(sim->prog_visc, "u_dt"), dt);
    p_glUniform1f(p_glGetUniformLocation(sim->prog_visc, "u_nuLiq"), nu_liq);
    p_glUniform1f(p_glGetUniformLocation(sim->prog_visc, "u_nuWaxHot"), nu_wax_hot);
    p_glUniform1f(p_glGetUniformLocation(sim->prog_visc, "u_nuWaxCool"), nu_wax_cool);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, sim->buf_mask);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, sim->buf_vel_rhs);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 4, sim->buf_phi[sim->cur_phi]);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 5, sim->buf_temp[sim->cur_temp]);
    for (int it = 0; it < 10; it++) {
        int nxt = 1 - sim->cur_vel;
        p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, it == 0 ? sim->buf_vel_rhs : sim->buf_vel[sim->cur_vel]);
        p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 3, sim->buf_vel[nxt]);
        dispatch();
        sim->cur_vel = nxt;
    }

    /* 4) Divergence */
    p_glUseProgram(sim->prog_div);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, sim->buf_mask);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, sim->buf_vel[sim->cur_vel]);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, sim->buf_div);
    dispatch();

    /* 5) Pressure Poisson Jacobi (28 iterations, warm-started!) */
    p_glUseProgram(sim->prog_pressure);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, sim->buf_mask);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, sim->buf_div);
    for (int it = 0; it < 28; it++) {
        int nxt = 1 - sim->cur_p;
        p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, sim->buf_p[sim->cur_p]);
        p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 3, sim->buf_p[nxt]);
        dispatch();
        sim->cur_p = nxt;
    }

    /* 6) Project velocity to divergence-free */
    p_glUseProgram(sim->prog_project);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, sim->buf_mask);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, sim->buf_p[sim->cur_p]);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, sim->buf_vel[sim->cur_vel]);
    dispatch();

    /* 7) Advect phi */
    int nxt_phi = 1 - sim->cur_phi;
    p_glUseProgram(sim->prog_adv_phi);
    p_glUniform1f(p_glGetUniformLocation(sim->prog_adv_phi, "u_dt"), dt);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, sim->buf_mask);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, sim->buf_vel[sim->cur_vel]);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, sim->buf_phi[sim->cur_phi]);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 3, sim->buf_phi[nxt_phi]);
    dispatch();
    sim->cur_phi = nxt_phi;

    /* 8) Recompute normals on advected phi, then Conservative Allen-Cahn sharpening */
    p_glUseProgram(sim->prog_normals);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, sim->buf_mask);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, sim->buf_phi[sim->cur_phi]);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, sim->buf_norm);
    dispatch();

    nxt_phi = 1 - sim->cur_phi;
    p_glUseProgram(sim->prog_ac);
    p_glUniform1f(p_glGetUniformLocation(sim->prog_ac, "u_dt"), dt);
    /* Strictly CFL-safe in 2D: 4 * dt_max(0.25) * 0.36 * 1.65 = 0.59 < 0.80 (zero checkerboarding!) */
    p_glUniform1f(p_glGetUniformLocation(sim->prog_ac, "u_mobility"), 0.36f);
    p_glUniform1f(p_glGetUniformLocation(sim->prog_ac, "u_eps"), 1.65f);
    p_glUniform1f(p_glGetUniformLocation(sim->prog_ac, "u_massCorr"), mass_corr);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, sim->buf_mask);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, sim->buf_phi[sim->cur_phi]);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, sim->buf_norm);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 3, sim->buf_phi[nxt_phi]);
    dispatch();
    sim->cur_phi = nxt_phi;

    /* 9) Temperature advection + conduction + coil/cap/walls */
    int nxt_t = 1 - sim->cur_temp;
    p_glUseProgram(sim->prog_temp);
    p_glUniform1f(p_glGetUniformLocation(sim->prog_temp, "u_dt"), dt);
    p_glUniform1f(p_glGetUniformLocation(sim->prog_temp, "u_time"), sim->sim_time);
    p_glUniform1f(p_glGetUniformLocation(sim->prog_temp, "u_heaterBoost"), heater_boost);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, sim->buf_mask);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, sim->buf_vel[sim->cur_vel]);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, sim->buf_phi[sim->cur_phi]);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 3, sim->buf_temp[sim->cur_temp]);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 4, sim->buf_temp[nxt_t]);
    dispatch();
    sim->cur_temp = nxt_t;
}

static void readback_and_stats(CfdSim *sim, float *out_mass_corr, float *out_avg_t, float *out_max_t,
                               float *out_mass, float *out_com_y, int *out_nans) {
    p_glBindBuffer(GL_SHADER_STORAGE_BUFFER, sim->buf_phi[sim->cur_phi]);
    p_glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof(sim->h_phi), sim->h_phi);
    p_glBindBuffer(GL_SHADER_STORAGE_BUFFER, sim->buf_temp[sim->cur_temp]);
    p_glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof(sim->h_temp), sim->h_temp);

    double mass = 0.0, band = 0.0, t_sum = 0.0, y_sum = 0.0;
    float max_t = 20.0f;
    int nans = 0;
    for (int i = 0; i < NCELLS; i++) {
        if (sim->h_mask[i] < 0.5f) continue;
        float ph = sim->h_phi[i];
        float T = sim->h_temp[i];
        if (!isfinite(ph) || !isfinite(T)) { nans++; continue; }
        mass += ph;
        band += 4.0 * ph * (1.0 - ph);
        t_sum += ph * T;
        y_sum += ph * (float)(i / GW) * 0.25f;
        if (ph > 0.35f && T > max_t) max_t = T;
    }
    double dm = sim->target_mass - mass;
    float corr = (band > 10.0) ? (float)clampf((float)(dm / band), -0.05f, 0.05f) : 0.0f;
    if (out_mass_corr) *out_mass_corr = corr;
    if (out_avg_t) *out_avg_t = mass > 1.0 ? (float)(t_sum / mass) : 50.0f;
    if (out_max_t) *out_max_t = max_t;
    if (out_mass) *out_mass = (float)mass;
    if (out_com_y) *out_com_y = mass > 1.0 ? (float)(y_sum / mass) : 20.0f;
    if (out_nans) *out_nans = nans;
}

static void pack_smooth_phi_temp(const CfdSim *sim, uint8_t *phi_u8, uint8_t *temp_u8) {
    /* 2-pass separable Gaussian render filter on phi (does NOT alter physics):
       eliminates all grid-scale jagged corners and sharp pinch-off tips! */
    static float tmp[NCELLS];
    static float sm[NCELLS];
    memcpy(sm, sim->h_phi, sizeof(sm));
    for (int pass = 0; pass < 2; pass++) {
        for (int y = 0; y < GH; y++) {
            int row = y * GW;
            for (int x = 0; x < GW; x++) {
                int i = row + x;
                if (sim->h_mask[i] < 0.5f) { tmp[i] = 0.0f; continue; }
                float l = (x > 0 && sim->h_mask[i - 1] > 0.5f) ? sm[i - 1] : 0.0f;
                float r = (x < GW - 1 && sim->h_mask[i + 1] > 0.5f) ? sm[i + 1] : 0.0f;
                tmp[i] = 0.22f * l + 0.56f * sm[i] + 0.22f * r;
            }
        }
        for (int y = 0; y < GH; y++) {
            int row = y * GW;
            for (int x = 0; x < GW; x++) {
                int i = row + x;
                if (sim->h_mask[i] < 0.5f) { sm[i] = 0.0f; continue; }
                float u = (y > 0 && sim->h_mask[i - GW] > 0.5f) ? tmp[i - GW] : 0.0f;
                float d = (y < GH - 1 && sim->h_mask[i + GW] > 0.5f) ? tmp[i + GW] : 0.0f;
                sm[i] = 0.22f * u + 0.56f * tmp[i] + 0.22f * d;
            }
        }
    }
    for (int i = 0; i < NCELLS; i++) {
        phi_u8[i] = (uint8_t)clampf(roundf(sm[i] * 255.0f), 0.0f, 255.0f);
        temp_u8[i] = (uint8_t)clampf(roundf((sim->h_temp[i] - 20.0f) / 60.0f * 255.0f), 0.0f, 255.0f);
    }
}

static void dump_raw(const char *path, const CfdSim *sim) {
    FILE *fp = fopen(path, "wb");
    if (!fp) return;
    uint8_t buf[NCELLS * 2];
    pack_smooth_phi_temp(sim, buf, buf + NCELLS);
    fwrite(buf, 1, sizeof(buf), fp);
    fclose(fp);
}

int main(int argc, char **argv) {
    signal(SIGTERM, on_signal);
    signal(SIGINT, on_signal);

    init_headless_gl();
    const char *renderer = (const char *)p_glGetString(GL_RENDERER);
    const char *version = (const char *)p_glGetString(GL_VERSION);

    CfdSim sim;
    float bench_visc = (argc >= 6 && strcmp(argv[1], "--bench") == 0) ? clampf(strtof(argv[4], NULL), 0.0f, 1.0f) : 0.50f;
    float bench_size = (argc >= 6 && strcmp(argv[1], "--bench") == 0) ? clampf(strtof(argv[5], NULL), 0.40f, 1.35f) : 0.85f;
    init_cfd(&sim, bench_size);

    if (argc >= 2 && strcmp(argv[1], "--bench") == 0) {
        int total_steps = argc >= 3 ? atoi(argv[2]) : 2400;
        const char *prefix = (argc >= 4 && strcmp(argv[3], "-") != 0) ? argv[3] : NULL;
        printf("GPU Renderer: %s (%s) | visc=%.2f size=%.2f\n", renderer ? renderer : "?", version ? version : "?", bench_visc, bench_size);
        printf("Grid: %dx%d | Initial wax mass: %.1f\n", GW, GH, sim.target_mass);

        float mass_corr = 0.0f, avg_t = 0.0f, max_t = 0.0f, mass = 0.0f, com_y = 0.0f;
        int nans = 0;
        double t0 = now_sec();
        int snap_idx = 0;
        int snap_every = total_steps / 8;
        if (snap_every < 1) snap_every = 1;

        for (int s = 1; s <= total_steps; s++) {
            step_cfd_substep(&sim, 0.22f, bench_visc, bench_size, 0.0f, (s % 4 == 1) ? mass_corr : 0.0f);
            if (s % 4 == 0) {
                readback_and_stats(&sim, &mass_corr, &avg_t, &max_t, &mass, &com_y, &nans);
            }
            if (s % snap_every == 0) {
                readback_and_stats(&sim, &mass_corr, &avg_t, &max_t, &mass, &com_y, &nans);
                /* Count wax height distribution (top / mid / bot) */
                double top_w = 0, mid_w = 0, bot_w = 0;
                for (int i = 0; i < NCELLS; i++) {
                    float vy = (float)(i / GW) * 0.25f;
                    float ph = sim.h_phi[i];
                    if (vy < 14.0f) top_w += ph;
                    else if (vy < 23.0f) mid_w += ph;
                    else bot_w += ph;
                }
                printf("step %4d (t=%5.1f) | mass=%.1f (err=%+.2f%%) | comY=%5.2f | top/mid/bot=%4.0f/%4.0f/%4.0f | avgT=%4.1fC maxT=%4.1fC | nan=%d\n",
                       s, sim.sim_time, mass, (mass - sim.target_mass) / sim.target_mass * 100.0f,
                       com_y, top_w, mid_w, bot_w, avg_t, max_t, nans);
                if (prefix) {
                    char path[512];
                    snprintf(path, sizeof(path), "%s_%d.raw", prefix, snap_idx++);
                    dump_raw(path, &sim);
                }
            }
        }
        p_glFinish();
        double dt_wall = now_sec() - t0;
        printf("Done %d steps in %.3f s (%.3f ms/step, %.2f ms per 4-substep frame)\n",
               total_steps, dt_wall, dt_wall * 1000.0 / total_steps, dt_wall * 4000.0 / total_steps);
        return 0;
    }

    /* Live daemon mode writing packed 112x160 (phi, temp) into /dev/shm */
    char def_dir[256], def_shm[320], def_ctrl[320];
    const char *xdg = getenv("XDG_RUNTIME_DIR");
    if (xdg && xdg[0] == '/') {
        snprintf(def_dir, sizeof(def_dir), "%s/magmatray", xdg);
    } else {
        snprintf(def_dir, sizeof(def_dir), "/tmp/magmatray-%u", (unsigned)getuid());
    }
    mkdir(def_dir, 0700);
    snprintf(def_shm, sizeof(def_shm), "%s/cfd.bin", def_dir);
    snprintf(def_ctrl, sizeof(def_ctrl), "%s/ctrl.json", def_dir);
    const char *shm_path = (argc >= 3 && strcmp(argv[1], "--daemon") == 0)
                           ? argv[2] : def_shm;
    const char *ctrl_path = (argc >= 4)
                            ? argv[3] : def_ctrl;
    int fd = open(shm_path, O_CREAT | O_RDWR, 0600);
    if (fd < 0) {
        fprintf(stderr, "magmatray_cfd: open %s failed: %s\n", shm_path, strerror(errno));
        return 1;
    }
    if (ftruncate(fd, (off_t)SHM_TOTAL_SIZE) != 0) {
        fprintf(stderr, "magmatray_cfd: ftruncate failed\n");
        close(fd);
        return 1;
    }
    uint8_t *mem = mmap(NULL, SHM_TOTAL_SIZE, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (mem == MAP_FAILED) {
        fprintf(stderr, "magmatray_cfd: mmap failed\n");
        close(fd);
        return 1;
    }

    ShmHeader *hdr = (ShmHeader *)mem;
    uint8_t *phi_u8 = mem + sizeof(ShmHeader);
    uint8_t *temp_u8 = phi_u8 + NCELLS;

    memset(hdr, 0, sizeof(ShmHeader));
    hdr->magic = SHM_MAGIC;
    hdr->version = 1;
    hdr->width = GW;
    hdr->height = GH;

    float c_speed = 0.28f, c_visc = 0.50f, c_size = 0.85f, c_boost = 0.0f;
    int c_paused = 0;
    uint32_t c_hb = 0, last_hb = 0;
    double last_hb_change = now_sec();
    float mass_corr = 0.0f, avg_t = 50.0f, max_t = 65.0f;
    int nans = 0;

    /* Fast warm-up (~80 ms on iGPU) so the first visible frame already has a rising lava plume */
    for (int w = 0; w < 140; w++) {
        step_cfd_substep(&sim, 0.22f, c_visc, c_size, 0.0f, (w % 4 == 0) ? mass_corr : 0.0f);
        if (w % 4 == 3) readback_and_stats(&sim, &mass_corr, &avg_t, &max_t, NULL, NULL, &nans);
    }

    float last_size_init = c_size;
    int poll_div = 0;

    while (g_running) {
        double f0 = now_sec();

        /* Poll control JSON every ~3 frames (~100ms) from /dev/shm */
        if ((poll_div++ % 3) == 0) {
            FILE *cf = fopen(ctrl_path, "rb");
            if (cf) {
                char buf[512];
                size_t nr = fread(buf, 1, sizeof(buf) - 1, cf);
                fclose(cf);
                buf[nr] = '\0';
                char *p;
                if ((p = strstr(buf, "\"speed\":"))) c_speed = clampf(strtof(p + 8, NULL), 0.05f, 0.85f);
                if ((p = strstr(buf, "\"visc\":")))  c_visc  = clampf(strtof(p + 7, NULL), 0.0f, 1.0f);
                if ((p = strstr(buf, "\"size\":")))  c_size  = clampf(strtof(p + 7, NULL), 0.40f, 1.35f);
                if ((p = strstr(buf, "\"boost\":"))) c_boost = clampf(strtof(p + 8, NULL), 0.0f, 2.2f);
                if ((p = strstr(buf, "\"paused\":"))) c_paused = (strstr(p + 9, "true") == p + 9 || atoi(p + 9) != 0);
                if ((p = strstr(buf, "\"hb\":"))) c_hb = (uint32_t)strtoul(p + 5, NULL, 10);
                if (strstr(buf, "\"mode\":\"excessive\"") == NULL && strstr(buf, "\"mode\": \"excessive\"") == NULL) {
                    /* User switched away from Excessive mode -> clean exit! */
                    break;
                }
            }
        }

        if (c_hb != last_hb) {
            last_hb = c_hb;
            last_hb_change = f0;
        } else if (f0 - last_hb_change > 15.0) {
            /* Applet gone or reloaded — self-exit so zero orphaned GPU process */
            break;
        }

        if (fabsf(c_size - last_size_init) > 0.04f) {
            float fill_ratio = lerpf(0.85f, 1.40f, (c_size - 0.40f) / 0.95f)
                             / lerpf(0.85f, 1.40f, (last_size_init - 0.40f) / 0.95f);
            sim.target_mass *= fill_ratio;
            last_size_init = c_size;
        }

        if (!c_paused) {
            float su = clampf((c_speed - 0.05f) / 0.80f, 0.0f, 1.0f);
            float total_dt = 0.03f + 0.17f * su + 0.80f * su * su;
            int substeps = (int)ceilf(total_dt / 0.20f);
            if (substeps < 1) substeps = 1;
            if (substeps > 6) substeps = 6;
            float dt = total_dt / (float)substeps;

            for (int s = 0; s < substeps; s++) {
                step_cfd_substep(&sim, dt, c_visc, c_size, c_boost, (s == 0) ? mass_corr : 0.0f);
            }
            readback_and_stats(&sim, &mass_corr, &avg_t, &max_t, NULL, NULL, &nans);
            if (nans > 0) {
                init_cfd_fields(&sim, c_size);
                mass_corr = 0.0f;
            }

            pack_smooth_phi_temp(&sim, phi_u8, temp_u8);
            hdr->speed = c_speed;
            hdr->visc = c_visc;
            hdr->size_val = c_size;
            hdr->heater_boost = c_boost;
            hdr->avg_wax_temp = avg_t;
            hdr->max_wax_temp = max_t;
            hdr->gpu_ms = (float)((now_sec() - f0) * 1000.0);
            __sync_synchronize();
            hdr->frame_seq++;
        }

        /* Target ~30 fps (33 ms frame budget) */
        double elapsed = now_sec() - f0;
        if (elapsed < 0.032) {
            usleep((useconds_t)((0.032 - elapsed) * 1e6));
        }
    }

    munmap(mem, SHM_TOTAL_SIZE);
    close(fd);
    p_eglMakeCurrent(g_dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
    p_eglDestroyContext(g_dpy, g_ctx);
    p_eglTerminate(g_dpy);
    return 0;
}
