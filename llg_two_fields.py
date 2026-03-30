"""
LLG Equation — Undamped Precession (alpha = 0)
Comparison: H_ext = 0.1 T  vs  H_ext = 0.5 T
==============================================
dM/dt = -gamma * (M x H_eff)   [alpha = 0]

Analytical solution (H along x, M0 at 45 deg in xy-plane):
    Mx(t) = Ms / sqrt(2)                      [constant]
    My(t) = (Ms / sqrt(2)) * cos(omega0 * t)
    Mz(t) = -(Ms / sqrt(2)) * sin(omega0 * t)
    omega0 = gamma * mu0 * H

Dependencies: numpy, matplotlib
Run:  python llg_two_fields.py
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.animation import FuncAnimation
from mpl_toolkits.mplot3d import Axes3D

# ─────────────────────────────────────────────────────────────
# PHYSICAL CONSTANTS & PARAMETERS
# ─────────────────────────────────────────────────────────────
mu0   = 4 * np.pi * 1e-7          # permeability of free space (H/m)
gamma = 1.76e11                    # gyromagnetic ratio (rad / s / T)  — electron
Ms    = 1.0                        # normalised saturation magnetisation
alpha = 0.0                        # no damping

FIELDS = {
    "H = 0.1 T": 0.1,
    "H = 0.5 T": 0.5,
}
COLORS = {
    "H = 0.1 T": {"main": "#5b8dee", "my": "#7ec8e3", "mz": "#b8d4f0"},
    "H = 0.5 T": {"main": "#e07c3a", "my": "#f0b87e", "mz": "#f5d3a8"},
}
LINESTYLES = {"H = 0.1 T": "-", "H = 0.5 T": "--"}

# ─────────────────────────────────────────────────────────────
# COMPUTE SOLUTIONS FOR EACH FIELD
# ─────────────────────────────────────────────────────────────
def analytical_solution(H_T, N=2000):
    omega0  = gamma * mu0 * H_T
    T_prec  = 2 * np.pi / omega0
    t       = np.linspace(0, 3 * T_prec, N)
    Mx      = (Ms / np.sqrt(2)) * np.ones(N)
    My      = (Ms / np.sqrt(2)) * np.cos(omega0 * t)
    Mz      = -(Ms / np.sqrt(2)) * np.sin(omega0 * t)
    return dict(t=t, Mx=Mx, My=My, Mz=Mz,
                omega0=omega0, T_prec=T_prec, H_T=H_T)

def rk4_solve(H_T, N=2000):
    """RK4 numerical verification."""
    omega0 = gamma * mu0 * H_T
    T_prec = 2 * np.pi / omega0
    t      = np.linspace(0, 3 * T_prec, N)
    dt     = t[1] - t[0]
    H_vec  = np.array([H_T, 0.0, 0.0])
    M      = np.zeros((N, 3))
    M[0]   = [Ms / np.sqrt(2), Ms / np.sqrt(2), 0.0]
    for i in range(1, N):
        def rhs(m): return -gamma * mu0 * np.cross(m, H_vec)
        m = M[i-1]
        k1 = rhs(m);            k2 = rhs(m + 0.5*dt*k1)
        k3 = rhs(m + 0.5*dt*k2); k4 = rhs(m + dt*k3)
        M[i] = m + (dt/6)*(k1 + 2*k2 + 2*k3 + k4)
        M[i] *= Ms / np.linalg.norm(M[i])   # renormalise
    return M

results = {}
for label, H in FIELDS.items():
    sol = analytical_solution(H)
    sol["M_num"] = rk4_solve(H)
    results[label] = sol
    print(f"{label}:  omega0 = {sol['omega0']/1e9:.4f} GHz  |  "
          f"T_prec = {sol['T_prec']*1e9:.4f} ns")

# ─────────────────────────────────────────────────────────────
# FIGURE 1 — comprehensive comparison
# ─────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(16, 11), facecolor='#0d0f14')
fig.suptitle(
    r'LLG Undamped Precession ($\alpha = 0$) — '
    r'Comparison: $\mu_0 H_{ext}$ = 0.1 T vs 0.5 T'
    '\n'
    r'$\mathbf{H}_{ext} \| \hat{x}$,   $\mathbf{M}(0)$ at 45° in xy-plane,   '
    r'$\gamma = 1.76 \times 10^{11}$ rad/s/T',
    color='#e8eaf0', fontsize=12, y=0.98
)

spine_col = '#2a2e3a'

def style_ax(ax, title='', xlabel='', ylabel=''):
    ax.set_facecolor('#13161d')
    for sp in ax.spines.values():
        sp.set_color(spine_col)
    ax.tick_params(colors='#6b7280', labelsize=8.5)
    ax.xaxis.label.set_color('#9aacbe')
    ax.yaxis.label.set_color('#9aacbe')
    ax.set_title(title, color='#b0c4d8', fontsize=10, pad=6)
    ax.set_xlabel(xlabel, fontsize=9)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.grid(True, color='#1e2330', linewidth=0.6)

gs = gridspec.GridSpec(3, 4, figure=fig,
                       hspace=0.52, wspace=0.38,
                       left=0.06, right=0.97, top=0.91, bottom=0.07)

# ── Row 0: 3D cone for each field ────────────────────────────
for col_idx, (label, sol) in enumerate(results.items()):
    c = COLORS[label]
    ax = fig.add_subplot(gs[0, col_idx*2 : col_idx*2+2], projection='3d')
    ax.set_facecolor('#13161d')
    ax.set_title(f'3D Precession — {label}', color='#b0c4d8', fontsize=10, pad=6)

    # cone lines
    for ph in np.linspace(0, 2*np.pi, 24, endpoint=False):
        ax.plot([0, Ms/np.sqrt(2)],
                [0, np.cos(ph)/np.sqrt(2)],
                [0, -np.sin(ph)/np.sqrt(2)],
                color=c['main'], alpha=0.07, linewidth=0.6)

    # precession circle
    ph_c = np.linspace(0, 2*np.pi, 300)
    ax.plot((Ms/np.sqrt(2))*np.ones(300),
            np.cos(ph_c)/np.sqrt(2),
            -np.sin(ph_c)/np.sqrt(2),
            color=c['main'], alpha=0.3, linewidth=1.2, linestyle='--')

    # trajectory
    ax.plot(sol['Mx'], sol['My'], sol['Mz'],
            color=c['main'], linewidth=1.4, alpha=0.85)

    # axes
    for v, lbl, ac in [([1.2,0,0],'H,x','#5b8dee'),
                        ([0,1.2,0],'y','#e07c3a'),
                        ([0,0,1.2],'z','#3ab87a')]:
        ax.quiver(0,0,0,*v, color=ac, linewidth=1.0, alpha=0.55,
                  arrow_length_ratio=0.15)
        ax.text(*[1.1*x for x in v], lbl, color=ac, fontsize=8)

    ax.set_xlim(-0.1, 1.1); ax.set_ylim(-1,1); ax.set_zlim(-1,1)
    ax.xaxis.pane.fill = False; ax.yaxis.pane.fill = False; ax.zaxis.pane.fill = False
    ax.xaxis.pane.set_edgecolor(spine_col)
    ax.yaxis.pane.set_edgecolor(spine_col)
    ax.zaxis.pane.set_edgecolor(spine_col)
    ax.tick_params(colors='#6b7280', labelsize=6.5)

    # key info box
    info = (f"ω₀ = {sol['omega0']/1e9:.3f} GHz\n"
            f"T  = {sol['T_prec']*1e9:.3f} ns")
    ax.text2D(0.02, 0.96, info, transform=ax.transAxes,
              color=c['main'], fontsize=8,
              verticalalignment='top',
              bbox=dict(boxstyle='round,pad=0.3', facecolor='#13161d',
                        edgecolor=c['main']+'55', alpha=0.85))

# ── Row 1: component time traces (normalised time t/T_prec) ──
ax_mx = fig.add_subplot(gs[1, 0])
ax_my = fig.add_subplot(gs[1, 1])
ax_mz = fig.add_subplot(gs[1, 2])
ax_mg = fig.add_subplot(gs[1, 3])

style_ax(ax_mx, 'Mx vs time', r'$t / T_{prec}$', r'$M_x / M_s$')
style_ax(ax_my, 'My vs time', r'$t / T_{prec}$', r'$M_y / M_s$')
style_ax(ax_mz, 'Mz vs time', r'$t / T_{prec}$', r'$M_z / M_s$')
style_ax(ax_mg, r'$|\mathbf{M}|^2$ conservation', r'$t / T_{prec}$', r'$|\mathbf{M}|^2$')

for label, sol in results.items():
    c = COLORS[label]
    ls = LINESTYLES[label]
    tau = sol['t'] / sol['T_prec']   # normalised time
    Mmag2 = sol['Mx']**2 + sol['My']**2 + sol['Mz']**2
    ax_mx.plot(tau, sol['Mx'], color=c['main'], lw=1.8, ls=ls, label=label)
    ax_my.plot(tau, sol['My'], color=c['main'], lw=1.8, ls=ls, label=label)
    ax_mz.plot(tau, sol['Mz'], color=c['main'], lw=1.8, ls=ls, label=label)
    ax_mg.plot(tau, Mmag2,     color=c['main'], lw=1.8, ls=ls, label=label)

ax_mx.axhline(1/np.sqrt(2), color='#6b7280', lw=0.7, ls=':', alpha=0.6)
ax_mg.axhline(1.0,           color='#3ab87a', lw=0.8, ls=':', alpha=0.7)
ax_mg.set_ylim(0.98, 1.02)

for ax in [ax_mx, ax_my, ax_mz, ax_mg]:
    ax.legend(fontsize=7.5, facecolor='#1a1e28', edgecolor=spine_col,
              labelcolor='#c8d0e0', loc='upper right')

# ── Row 2: absolute time traces + frequency comparison ───────
ax_t1 = fig.add_subplot(gs[2, :2])
ax_t2 = fig.add_subplot(gs[2, 2:])

style_ax(ax_t1, 'My vs absolute time (both fields)',
         'time (ns)', r'$M_y / M_s$')
style_ax(ax_t2, 'Mz vs absolute time (both fields)',
         'time (ns)', r'$M_z / M_s$')

# use common time window = 3 × T_slow (0.1 T field is slower)
T_slow = max(sol['T_prec'] for sol in results.values())
t_common = np.linspace(0, 3 * T_slow, 3000)

for label, sol in results.items():
    c  = COLORS[label]
    w  = sol['omega0']
    My_abs = (Ms / np.sqrt(2)) * np.cos(w * t_common)
    Mz_abs = -(Ms / np.sqrt(2)) * np.sin(w * t_common)
    t_ns   = t_common * 1e9
    ax_t1.plot(t_ns, My_abs, color=c['main'], lw=1.6,
               label=f"{label}  (ω₀={sol['omega0']/1e9:.2f} GHz)")
    ax_t2.plot(t_ns, Mz_abs, color=c['main'], lw=1.6,
               label=f"{label}  (T={sol['T_prec']*1e9:.3f} ns)")

ax_t1.legend(fontsize=8, facecolor='#1a1e28', edgecolor=spine_col, labelcolor='#c8d0e0')
ax_t2.legend(fontsize=8, facecolor='#1a1e28', edgecolor=spine_col, labelcolor='#c8d0e0')

plt.savefig('/home/claude/llg_two_fields_static.png', dpi=160,
            bbox_inches='tight', facecolor='#0d0f14')
print("Saved: llg_two_fields_static.png")

# ─────────────────────────────────────────────────────────────
# FIGURE 2 — side-by-side animation
# ─────────────────────────────────────────────────────────────
fig2 = plt.figure(figsize=(14, 6), facecolor='#0d0f14')
fig2.suptitle(
    r'LLG Animation — $\alpha=0$ — H = 0.1 T vs 0.5 T',
    color='#e8eaf0', fontsize=12
)
gs2 = gridspec.GridSpec(1, 3, figure=fig2, wspace=0.3,
                        left=0.04, right=0.98, top=0.88, bottom=0.10)

# common animation time = 2 × T_slow, N_anim frames
N_anim  = 300
T_anim  = 2 * T_slow
t_anim  = np.linspace(0, T_anim, N_anim)

ax3d_list = []
arrow_list = []   # one per field
trail_list = []

labels_list = list(results.keys())
for i, label in enumerate(labels_list):
    c   = COLORS[label]
    sol = results[label]
    ax  = fig2.add_subplot(gs2[0, i], projection='3d')
    ax.set_facecolor('#13161d')
    ax.set_title(label, color=c['main'], fontsize=10)

    for ph in np.linspace(0, 2*np.pi, 20, endpoint=False):
        ax.plot([0, Ms/np.sqrt(2)],
                [0, np.cos(ph)/np.sqrt(2)],
                [0, -np.sin(ph)/np.sqrt(2)],
                color=c['main'], alpha=0.07, linewidth=0.5)
    ph_c = np.linspace(0, 2*np.pi, 200)
    ax.plot((Ms/np.sqrt(2))*np.ones(200),
            np.cos(ph_c)/np.sqrt(2), -np.sin(ph_c)/np.sqrt(2),
            color=c['main'], alpha=0.25, lw=1, ls='--')
    for v, lbl, ac in [([1.2,0,0],'x','#5b8dee'),
                        ([0,1.2,0],'y','#e07c3a'),
                        ([0,0,1.2],'z','#3ab87a')]:
        ax.quiver(0,0,0,*v, color=ac, lw=0.9, alpha=0.5, arrow_length_ratio=0.15)
        ax.text(*[1.1*x for x in v], lbl, color=ac, fontsize=8)
    ax.set_xlim(-0.1, 1.1); ax.set_ylim(-1,1); ax.set_zlim(-1,1)
    ax.xaxis.pane.fill = False; ax.yaxis.pane.fill = False; ax.zaxis.pane.fill = False
    ax.xaxis.pane.set_edgecolor(spine_col)
    ax.yaxis.pane.set_edgecolor(spine_col)
    ax.zaxis.pane.set_edgecolor(spine_col)
    ax.tick_params(colors='#6b7280', labelsize=6)
    ax3d_list.append(ax)
    arrow_list.append([None])
    tr, = ax.plot([], [], [], color=c['main'], lw=1.4, alpha=0.65)
    trail_list.append(tr)

# combined time trace (3rd subplot)
ax_tc = fig2.add_subplot(gs2[0, 2])
style_ax(ax_tc, 'My vs time (both)', 'time (ns)', r'$M_y/M_s$')
tc_lines = {}
for label in labels_list:
    c = COLORS[label]
    ln, = ax_tc.plot([], [], color=c['main'], lw=1.8, label=label)
    tc_lines[label] = ln
ax_tc.set_xlim(0, T_anim * 1e9)
ax_tc.set_ylim(-1.1, 1.1)
ax_tc.legend(fontsize=8, facecolor='#1a1e28', edgecolor=spine_col, labelcolor='#c8d0e0')
ax_tc.grid(True, color='#1e2330', lw=0.6)
for sp in ax_tc.spines.values(): sp.set_color(spine_col)

TRAIL_LEN = 50

def init2():
    for tr in trail_list:
        tr.set_data([], []); tr.set_3d_properties([])
    for ln in tc_lines.values():
        ln.set_data([], [])
    return trail_list + list(tc_lines.values())

def animate2(frame):
    artists = []
    for i, label in enumerate(labels_list):
        sol = results[label]
        w   = sol['omega0']
        tt  = t_anim[frame]
        mx  = Ms / np.sqrt(2)
        my  = (Ms / np.sqrt(2)) * np.cos(w * tt)
        mz  = -(Ms / np.sqrt(2)) * np.sin(w * tt)

        if arrow_list[i][0] is not None:
            arrow_list[i][0].remove()
        arrow_list[i][0] = ax3d_list[i].quiver(
            0,0,0, mx,my,mz,
            color=COLORS[label]['main'], linewidth=2.2,
            arrow_length_ratio=0.15)

        # trail
        start = max(0, frame - TRAIL_LEN)
        ts    = t_anim[start:frame+1]
        mxs   = (Ms/np.sqrt(2)) * np.ones_like(ts)
        mys   = (Ms/np.sqrt(2)) * np.cos(w * ts)
        mzs   = -(Ms/np.sqrt(2)) * np.sin(w * ts)
        trail_list[i].set_data(mxs, mys)
        trail_list[i].set_3d_properties(mzs)

        # time trace
        ts_all = t_anim[:frame+1]
        my_all = (Ms/np.sqrt(2)) * np.cos(w * ts_all)
        tc_lines[label].set_data(ts_all * 1e9, my_all)

        artists.append(arrow_list[i][0])
    artists += trail_list + list(tc_lines.values())
    return artists

anim2 = FuncAnimation(fig2, animate2, init_func=init2,
                      frames=N_anim, interval=30, blit=False)
anim2.save('/home/claude/llg_two_fields_anim.gif', writer='pillow', fps=25,
           savefig_kwargs={'facecolor': '#0d0f14'})
print("Saved: llg_two_fields_anim.gif")

# ─────────────────────────────────────────────────────────────
# SUMMARY TABLE
# ─────────────────────────────────────────────────────────────
print("\n╔══════════════════════════════════════════════════════════╗")
print("║        LLG α=0 — Results for both field strengths        ║")
print("╠══════════════════════════════════════════╦═══════════════╣")
print("║  Quantity                                ║ 0.1 T | 0.5 T║")
print("╠══════════════════════════════════════════╬═══════════════╣")
for label, sol in results.items():
    H = sol['H_T']
    print(f"  H_ext                  = {H} T")
    print(f"  omega0 = gamma*mu0*H   = {sol['omega0']/1e9:.4f} GHz")
    print(f"  Precession period      = {sol['T_prec']*1e9:.4f} ns")
    print(f"  Mx (constant)          = {Ms/np.sqrt(2):.6f}")
    print(f"  My / Mz amplitude      = {Ms/np.sqrt(2):.6f}")
    Mmag2 = sol['Mx']**2 + sol['My']**2 + sol['Mz']**2
    print(f"  |M|^2 max error        = {np.max(np.abs(Mmag2 - 1)):.2e}")
    rk_err = np.max(np.abs(np.sum(sol['M_num']**2, axis=1) - 1))
    print(f"  RK4 |M|^2 max error    = {rk_err:.2e}")
    print()
print("  Note: omega0 scales linearly with H  →  5× stronger field")
print(f"        gives 5× higher frequency  ({results['H = 0.5 T']['omega0']/results['H = 0.1 T']['omega0']:.1f}×)")
print("══════════════════════════════════════════════════════════")
