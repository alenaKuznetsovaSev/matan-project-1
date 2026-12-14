import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

# ============================================================
# ГРАФИК 1. Комплексные амплитуды u1, u2 и их сумма
# ============================================================
fig1, ax1 = plt.subplots(figsize=(7, 7))

# Комплексные амплитуды
U1 = 3 + 0j          # u1(t) = 3 cos(ωt)
U2 = 0 - 4j          # u2(t) = 4 sin(ωt) = 4 cos(ωt - π/2)
U  = U1 + U2         # сумма = 3 - 4i

vectors = [U1, U2, U]
colors  = ['tab:blue', 'tab:orange', 'tab:red']
labels  = [r'$\dot{U}_1 = 3$',
           r'$\dot{U}_2 = -4i$',
           r'$\dot{U}_1+\dot{U}_2 = 3-4i$']

for v, c, lbl in zip(vectors, colors, labels):
    ax1.annotate('', xy=(v.real, v.imag), xytext=(0, 0),
                 arrowprops=dict(arrowstyle='->', color=c, lw=2.2))
    # подпись у конца вектора
    offset = 0.25
    ax1.text(v.real + offset, v.imag + offset, lbl,
             color=c, fontsize=12, fontweight='bold')

# пунктиром — проекции суммы на оси
ax1.plot([U.real, U.real], [0, U.imag], '--', color='gray', lw=1)
ax1.plot([0, U.real],    [U.imag, U.imag], '--', color='gray', lw=1)

# единичные засечки и сетка
ax1.set_xlim(-1, 5);  ax1.set_ylim(-5, 2)
ax1.set_xlabel('Re', fontsize=13)
ax1.set_ylabel('Im', fontsize=13)
ax1.set_title('Комплексные амплитуды сигналов', fontsize=14)
ax1.axhline(0, color='k', lw=0.7);  ax1.axvline(0, color='k', lw=0.7)
ax1.grid(True, linestyle='--', alpha=0.6)
ax1.set_aspect('equal')

# отметка модуля |U| = 5
ax1.add_patch(plt.Circle((0, 0), radius=5, fill=False,
                         linestyle=':', color='gray', lw=1))
ax1.text(3.6, 1.3, r'$|\dot{U}|=5$', color='gray', fontsize=11)

fig1.tight_layout()
fig1.savefig('1_complex_vectors.png', dpi=150)


# ============================================================
# ГРАФИК 2. Шум, антишум и их сумма при δ = 0°, 10°, 60°
# ============================================================
f   = 200.0                         # Гц
omega = 2*np.pi*f
T   = 1/f                           # период
t   = np.linspace(0, 2*T, 600)      # два периода

noise = np.sin(omega*t)             # шум единичной амплитуды

deltas_deg = [0, 10, 60]
fig2, axes2 = plt.subplots(len(deltas_deg), 1,
                           figsize=(9, 8), sharex=True)

for ax, d in zip(axes2, deltas_deg):
    delta = np.deg2rad(d)
    anti  = -np.sin(omega*t - delta)     # антишум с ошибкой фазы δ
    resid = noise + anti                 # остаток

    ax.plot(t*1e3, noise,  'tab:blue',  lw=1.6, label='шум')
    ax.plot(t*1e3, anti,   'tab:orange',lw=1.6, label='антишум')
    ax.plot(t*1e3, resid,  'tab:red',   lw=2.2, label='остаток')
    ax.axhline(0, color='k', lw=0.6)
    ax.set_ylabel('амплитуда')
    ax.set_title(rf'Ошибка фазы $\delta = {d}^\circ$', fontsize=13)
    ax.grid(True, linestyle='--', alpha=0.5)
    ax.legend(loc='upper right', fontsize=10)
    ax.set_ylim(-2.2, 2.2)

axes2[-1].set_xlabel('время, мс')
fig2.suptitle('Сложение шума и антишума при разных δ', fontsize=15, y=1.00)
fig2.tight_layout()
fig2.savefig('2_noise_anti_noise.png', dpi=150)


# ============================================================
# ГРАФИК 3. Громкость остатка (RMS) от задержки обработки Δt
# ============================================================
freqs = np.array([100, 200, 300])           # Гц
t_long = np.linspace(0, 0.05, 8000)         # 50 мс
dt_vals = np.linspace(0, 2e-3, 500)         # задержки 0…2 мс

def rms_residual(dt):
    noise = np.zeros_like(t_long)
    anti  = np.zeros_like(t_long)
    for f in freqs:
        w = 2*np.pi*f
        noise += np.sin(w*t_long)
        anti  -= np.sin(w*(t_long - dt))
    return np.sqrt(np.mean((noise + anti)**2))

rms = np.array([rms_residual(dt) for dt in dt_vals])

fig3, ax3 = plt.subplots(figsize=(9, 5))
ax3.plot(dt_vals*1e3, rms, color='crimson', lw=2.2,
         label='RMS остаточного шума')

# вертикальные отметки — допустимые задержки из задачи
dt_200  = 0.1/(2*np.pi*200)   # ~79.6 мкс
dt_2000 = 0.1/(2*np.pi*2000)  # ~7.96 мкс
ax3.axvline(dt_200*1e3,  color='tab:green',  ls='--', lw=1.3,
            label=rf'предел для 200 Гц ({dt_200*1e6:.1f} мкс)')
ax3.axvline(dt_2000*1e3, color='tab:purple', ls='--', lw=1.3,
            label=rf'предел для 2000 Гц ({dt_2000*1e6:.2f} мкс)')
ax3.axhline(0.1, color='gray', ls=':', lw=1)
ax3.text(1.6, 0.12, 'порог 10%', color='gray', fontsize=10)

ax3.set_xlabel('Задержка обработки Δt, мс', fontsize=12)
ax3.set_ylabel('RMS остатка (отн. ед.)', fontsize=12)
ax3.set_title('Как задержка антишума ухудшает шумоподавление',
              fontsize=14)
ax3.set_xlim(0, 2)
ax3.set_ylim(0, max(rms)*1.05)
ax3.grid(True, linestyle='--', alpha=0.5)
ax3.legend(loc='upper left', fontsize=10)

fig3.tight_layout()
fig3.savefig('3_rms_vs_delay.png', dpi=150)

plt.show()
