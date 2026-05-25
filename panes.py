"""
Colored Panes — three overlapping 2D fluid simulations, each a different color,
composited with alpha blending.

The panes don't physically interact: they share screen space but not physics.
Each pane has its own velocity field and its own dye scalar, so each color stays
in its own "layer" — like three sheets of stained glass stacked in front of you.

Ambient motion is driven by a slowly-evolving curl-noise force field per pane
(smooth, divergence-free, organic). Mouse-poke interaction is a future addition.

Controls:
    Esc / Q  - quit
    R        - reset / re-seed
    1 / 2 / 3 - toggle background / middle / foreground pane visibility
    P        - cycle through color/blend presets
"""

import sys
import colorsys
import numpy as np
import pygame
from scipy.ndimage import map_coordinates, gaussian_filter


# ============================================================
# CONFIG
# ============================================================

NX, NY = 140, 140
SCALE = 5
WIDTH, HEIGHT = NX*SCALE, NY*SCALE

DT = 0.08
JACOBI_ITERS = 30

# Motion parameters are the same across presets (per pane slot). Presets only
# change appearance — base color, blend mode, opacity, and hue-shift speed.
PANE_MOTION = [
    # Background — slow, thick, blurred
    dict(viscosity=0.012, dye_diff=0.0010, force=2.4, noise_speed=0.0015,
         dye_init_pattern='diag1'),
    # Middle
    dict(viscosity=0.008, dye_diff=0.0006, force=3.0, noise_speed=0.0025,
         dye_init_pattern='diag2'),
    # Foreground — faster, thinner, sharper
    dict(viscosity=0.005, dye_diff=0.0003, force=3.6, noise_speed=0.0040,
         dye_init_pattern='blob'),
]

DEFAULT_BG = (0.05, 0.05, 0.08)  # near-black behind everything by default

# Presets. Each has a name, background color, and three pane appearance dicts.
# Pane dict: color, blend, opacity, blur, hue_shift (hue revolutions per second).
PRESETS = [
    dict(name='stained glass', bg=(0.05, 0.05, 0.08), panes=[
        dict(color=(0.10, 0.30, 0.85), blend='normal',   opacity=0.85, blur=1.0, hue_shift=0.005),
        dict(color=(0.85, 0.15, 0.20), blend='multiply', opacity=0.95, blur=0.6, hue_shift=0.008),
        dict(color=(1.00, 0.85, 0.30), blend='screen',   opacity=0.85, blur=0.3, hue_shift=0.012),
    ]),
    dict(name='oil slick', bg=(0.05, 0.05, 0.08), panes=[
        dict(color=(0.55, 0.10, 0.75), blend='normal',     opacity=0.80, blur=1.0, hue_shift=0.020),
        dict(color=(0.10, 0.80, 0.70), blend='add',        opacity=0.55, blur=0.6, hue_shift=0.030),
        dict(color=(0.95, 0.30, 0.60), blend='difference', opacity=0.70, blur=0.3, hue_shift=0.040),
    ]),
    dict(name='CRT phosphor', bg=(0.02, 0.02, 0.04), panes=[
        dict(color=(1.00, 0.10, 0.10), blend='add', opacity=0.65, blur=0.9, hue_shift=0.0),
        dict(color=(0.10, 1.00, 0.10), blend='add', opacity=0.65, blur=0.7, hue_shift=0.0),
        dict(color=(0.10, 0.30, 1.00), blend='add', opacity=0.65, blur=0.5, hue_shift=0.0),
    ]),
    dict(name='watercolor', bg=(0.05, 0.05, 0.08), panes=[
        dict(color=(0.20, 0.45, 0.85), blend='normal', opacity=0.65, blur=1.4, hue_shift=0.003),
        dict(color=(0.75, 0.25, 0.85), blend='normal', opacity=0.60, blur=0.9, hue_shift=0.004),
        dict(color=(0.95, 0.40, 0.30), blend='normal', opacity=0.75, blur=0.4, hue_shift=0.005),
    ]),
    dict(name='neon', bg=(0.02, 0.02, 0.05), panes=[
        dict(color=(0.50, 0.05, 0.80), blend='normal', opacity=0.80, blur=0.9, hue_shift=0.008),
        dict(color=(1.00, 0.20, 0.70), blend='screen', opacity=0.80, blur=0.6, hue_shift=0.010),
        dict(color=(0.20, 0.95, 0.95), blend='screen', opacity=0.85, blur=0.3, hue_shift=0.012),
    ]),
    # Film print = CMY subtractive. Starts from white paper; each layer subtracts.
    dict(name='film print', bg=(0.96, 0.95, 0.92), panes=[
        dict(color=(0.95, 0.95, 0.20), blend='multiply', opacity=0.85, blur=1.0, hue_shift=0.0),  # yellow
        dict(color=(0.95, 0.20, 0.95), blend='multiply', opacity=0.85, blur=0.7, hue_shift=0.0),  # magenta
        dict(color=(0.20, 0.95, 0.95), blend='multiply', opacity=0.85, blur=0.4, hue_shift=0.0),  # cyan
    ]),
    # X-ray: saturated primaries hammered through difference mode.
    # Where panes overlap with complement colors, the math produces near-white flashes;
    # where they overlap with same-hue colors, the math drives toward black. The result
    # is a high-contrast, negative-film, can't-quite-place-the-colors look.
    dict(name='x-ray', bg=(0.10, 0.10, 0.14), panes=[
        dict(color=(0.10, 0.30, 1.00), blend='normal',     opacity=0.95, blur=1.0, hue_shift=0.015),
        dict(color=(1.00, 0.95, 0.10), blend='difference', opacity=0.95, blur=0.7, hue_shift=0.020),
        dict(color=(1.00, 0.10, 0.85), blend='difference', opacity=0.95, blur=0.4, hue_shift=0.025),
    ]),
]

NOISE_KEYFRAMES = 6  # number of smoothed noise frames each pane cycles through


# ============================================================
# Grid operators (shared across panes)
# ============================================================

def diffuse(field, k, dt, iters=2):
    if k <= 0:
        return field
    out = field
    for _ in range(iters):
        fp = np.pad(out, 1, mode='edge')
        n = fp[:-2, 1:-1]; s = fp[2:, 1:-1]
        w = fp[1:-1, :-2]; e = fp[1:-1, 2:]
        lap = (n + s + e + w) - 4.0 * out
        out = out + k * dt * lap
    return out


def divergence(u, v):
    du = np.zeros_like(u); dv = np.zeros_like(v)
    du[1:-1, 1:-1] = (u[1:-1, 2:] - u[1:-1, :-2]) * 0.5
    dv[1:-1, 1:-1] = (v[2:, 1:-1] - v[:-2, 1:-1]) * 0.5
    return du + dv


def project(u, v):
    div = divergence(u, v)
    p = np.zeros_like(u)
    for _ in range(JACOBI_ITERS):
        pp = np.pad(p, 1, mode='edge')
        neighbors = pp[:-2, 1:-1] + pp[2:, 1:-1] + pp[1:-1, :-2] + pp[1:-1, 2:]
        p = 0.25 * (neighbors - div)
    pp = np.pad(p, 1, mode='edge')
    gx = (pp[1:-1, 2:] - pp[1:-1, :-2]) * 0.5
    gy = (pp[2:, 1:-1] - pp[:-2, 1:-1]) * 0.5
    return u - gx, v - gy


def apply_walls(u, v):
    u[0, :] = 0; u[-1, :] = 0; u[:, 0] = 0; u[:, -1] = 0
    v[0, :] = 0; v[-1, :] = 0; v[:, 0] = 0; v[:, -1] = 0
    return u, v


def advect(field, u, v, dt):
    ny, nx = field.shape
    yy, xx = np.mgrid[0:ny, 0:nx].astype(np.float32)
    bx = xx - dt * u
    by = yy - dt * v
    return map_coordinates(field, [by, bx], order=1, mode='nearest')


# ============================================================
# Ambient force from curl noise
# ============================================================
# Each pane has a stack of pre-generated smooth-noise keyframes. Every step we
# smoothly interpolate between two adjacent keyframes using the pane's own
# time counter. The curl (90°-rotated gradient) of that scalar field gives a
# divergence-free 2D vector field — exactly the kind of organic, swirly, slow
# flow you want for ambient motion with no buoyancy or external driver.

def make_noise_keyframes(rng):
    frames = []
    for _ in range(NOISE_KEYFRAMES):
        raw = rng.standard_normal((NY, NX)).astype(np.float32)
        smoothed = gaussian_filter(raw, sigma=8.0)
        smoothed -= smoothed.mean()
        s = smoothed.std()
        if s > 0:
            smoothed /= s
        frames.append(smoothed)
    return frames


def interpolated_noise(frames, t):
    n = len(frames)
    i0 = int(t) % n
    i1 = (i0 + 1) % n
    frac = t - int(t)
    s = frac * frac * (3 - 2 * frac)  # smoothstep for clean transitions
    return frames[i0] * (1 - s) + frames[i1] * s


def curl_force(noise_field):
    """Curl of a 2D scalar = rotated gradient. Result is divergence-free."""
    pad = np.pad(noise_field, 1, mode='edge')
    gx = (pad[1:-1, 2:] - pad[1:-1, :-2]) * 0.5
    gy = (pad[2:, 1:-1] - pad[:-2, 1:-1]) * 0.5
    return gy, -gx  # 90° rotation: (gx, gy) → (gy, -gx)


# ============================================================
# Blend modes & hue shift
# ============================================================

def blend(src, dst, mode):
    """Photoshop-style blend. src and dst are (NY,NX,3) in [0,1]."""
    if mode == 'normal':
        return src
    if mode == 'multiply':
        return src * dst
    if mode == 'screen':
        return 1.0 - (1.0 - src) * (1.0 - dst)
    if mode == 'add':
        return np.minimum(src + dst, 1.0)
    if mode == 'difference':
        return np.abs(src - dst)
    if mode == 'overlay':
        return np.where(dst < 0.5, 2 * src * dst, 1.0 - 2 * (1.0 - src) * (1.0 - dst))
    return src


def hue_shifted(rgb, delta_hue):
    """Shift an (r,g,b) tuple's hue by delta_hue (in [0,1] revolutions)."""
    h, l, s = colorsys.rgb_to_hls(*rgb)
    h = (h + delta_hue) % 1.0
    return colorsys.hls_to_rgb(h, l, s)


# ============================================================
# Dye initial patterns
# ============================================================

def init_dye(pattern):
    yy, xx = np.mgrid[0:NY, 0:NX].astype(np.float32)
    cx, cy = NX / 2, NY / 2
    if pattern == 'diag1':
        d = (xx + yy) / (NX + NY)
        dye = np.sin(d * 8) * 0.5 + 0.5
    elif pattern == 'diag2':
        d = (xx - yy) / NX + 0.5
        dye = np.cos(d * 7) * 0.5 + 0.5
    elif pattern == 'blob':
        r = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        dye = np.exp(-(r / (NX * 0.25)) ** 2)
    else:
        dye = np.zeros((NY, NX), dtype=np.float32)
    return np.clip(dye, 0, 1).astype(np.float32)


# ============================================================
# Pane
# ============================================================

class Pane:
    def __init__(self, motion, appearance, seed):
        rng = np.random.default_rng(seed)
        self.motion = motion
        self.appearance = appearance
        self.u = np.zeros((NY, NX), dtype=np.float32)
        self.v = np.zeros((NY, NX), dtype=np.float32)
        self.dye = init_dye(motion['dye_init_pattern'])
        self.noise_frames = make_noise_keyframes(rng)
        self.noise_t = 0.0

    def set_appearance(self, appearance):
        """Swap the appearance dict (color/blend/opacity/blur/hue_shift) live."""
        self.appearance = appearance

    def step(self):
        p = self.motion
        self.noise_t += p['noise_speed']
        noise = interpolated_noise(self.noise_frames, self.noise_t)
        fx, fy = curl_force(noise)
        self.u = self.u + p['force'] * fx * DT
        self.v = self.v + p['force'] * fy * DT

        self.u = diffuse(self.u, p['viscosity'], DT, iters=2)
        self.v = diffuse(self.v, p['viscosity'], DT, iters=2)
        self.u, self.v = apply_walls(self.u, self.v)

        self.u, self.v = project(self.u, self.v)
        self.u, self.v = apply_walls(self.u, self.v)

        u_new = advect(self.u, self.u, self.v, DT)
        v_new = advect(self.v, self.u, self.v, DT)
        self.u, self.v = u_new, v_new
        self.u, self.v = apply_walls(self.u, self.v)

        self.dye = advect(self.dye, self.u, self.v, DT)
        self.dye = diffuse(self.dye, p['dye_diff'], DT, iters=1)
        self.dye = np.clip(self.dye, 0, 1)


# ============================================================
# Rendering
# ============================================================

def composite(panes, visible, t, bg_color):
    """Back-to-front blend over bg_color with per-pane blend modes and hue shift."""
    out = np.broadcast_to(np.array(bg_color, dtype=np.float32),
                          (NY, NX, 3)).copy()
    for i, pane in enumerate(panes):
        if not visible[i]:
            continue
        a = pane.appearance
        # Hue-shifted base color
        color = np.array(hue_shifted(a['color'], a['hue_shift'] * t),
                         dtype=np.float32)
        dye_blurred = gaussian_filter(pane.dye, sigma=a['blur'])
        alpha = np.clip(dye_blurred * a['opacity'], 0, 1)[..., None]
        src = np.broadcast_to(color[None, None, :], (NY, NX, 3))
        blended = blend(src, out, a['blend'])
        out = alpha * blended + (1.0 - alpha) * out
    return (np.clip(out, 0, 1) * 255).astype(np.uint8)


# ============================================================
# Main
# ============================================================

def make_panes(preset_idx, seed_base):
    preset = PRESETS[preset_idx]
    return [Pane(PANE_MOTION[i], preset['panes'][i], seed=seed_base + i * 1000)
            for i in range(3)]


def main():
    pygame.init()
    pygame.display.set_caption("Colored Panes")
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    clock = pygame.time.Clock()
    font = pygame.font.SysFont(None, max(22, WIDTH // 28))

    preset_idx = 0
    panes = make_panes(preset_idx, seed_base=7)
    visible = [True, True, True]
    frame = 0
    t = 0.0  # seconds (drives hue shift)

    while True:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                pygame.quit(); sys.exit()
            elif ev.type == pygame.KEYDOWN:
                if ev.key in (pygame.K_ESCAPE, pygame.K_q):
                    pygame.quit(); sys.exit()
                elif ev.key == pygame.K_r:
                    panes = make_panes(preset_idx, seed_base=frame)
                elif ev.key == pygame.K_1:
                    visible[0] = not visible[0]
                elif ev.key == pygame.K_2:
                    visible[1] = not visible[1]
                elif ev.key == pygame.K_3:
                    visible[2] = not visible[2]
                elif ev.key == pygame.K_p:
                    preset_idx = (preset_idx + 1) % len(PRESETS)
                    # Keep velocity/dye state; swap appearance only
                    for i in range(3):
                        panes[i].set_appearance(PRESETS[preset_idx]['panes'][i])

        for pane in panes:
            pane.step()

        rgb = composite(panes, visible, t, PRESETS[preset_idx]['bg'])
        surf = pygame.surfarray.make_surface(rgb.swapaxes(0, 1))
        surf = pygame.transform.smoothscale(surf, (WIDTH, HEIGHT))
        screen.blit(surf, (0, 0))

        # Preset label, top-left
        label_text = f"[P] {PRESETS[preset_idx]['name']}"
        label = font.render(label_text, True, (240, 240, 240))
        shadow = font.render(label_text, True, (0, 0, 0))
        screen.blit(shadow, (11, 9))
        screen.blit(label, (10, 8))

        pygame.display.flip()
        clock.tick(60)
        frame += 1
        t += 1.0 / 60.0


if __name__ == "__main__":
    main()
