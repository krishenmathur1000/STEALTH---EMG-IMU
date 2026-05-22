"""
Real-Time EMG Plotter — Filtered (Bandpass + Envelope)
Built for Arduino Nano ESP32 + MyoWare 2.0

Arduino CSV format: EMG,AccelX,AccelY,AccelZ,GyroX,GyroY,GyroZ
EMG is 12-bit (0–4095)

Install deps:
    pip install pyserial matplotlib numpy scipy
"""

import serial
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from collections import deque
from scipy.signal import butter, sosfilt, sosfilt_zi
import time

# ─────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────
PORT    = 'COM8'
BAUD    = 115200
FS      = 1000       # ESP32 at 1ms interval = ~1000Hz
WINDOW  = 1000       # samples to show on screen

# ─────────────────────────────────────────
# REAL-TIME FILTER SETUP
# (using sosfilt for stable real-time filtering)
# ─────────────────────────────────────────

# Bandpass 20–450 Hz to isolate EMG signal
def make_bandpass(low=20, high=450, fs=FS, order=4):
    nyq = fs / 2
    return butter(order, [low / nyq, high / nyq], btype='band', output='sos')

# Low-pass for envelope (smooth rectified signal)
def make_lowpass(cutoff=10, fs=FS, order=4):
    nyq = fs / 2
    return butter(order, cutoff / nyq, btype='low', output='sos')

sos_bp  = make_bandpass()
sos_lp  = make_lowpass()

# Filter states (for real-time sample-by-sample filtering)
zi_bp = sosfilt_zi(sos_bp) * 0
zi_lp = sosfilt_zi(sos_lp) * 0

# ─────────────────────────────────────────
# BUFFERS
# ─────────────────────────────────────────
emg_filtered  = deque(maxlen=WINDOW)
emg_envelope  = deque(maxlen=WINDOW)

# ─────────────────────────────────────────
# SERIAL
# ─────────────────────────────────────────
print(f"[INFO] Connecting to {PORT} @ {BAUD} baud...")
try:
    ser = serial.Serial(PORT, BAUD, timeout=1)
    time.sleep(2)
    ser.reset_input_buffer()
    print("[INFO] Connected. Starting plot...")
except serial.SerialException as e:
    print(f"[ERROR] Could not open port: {e}")
    exit()

# ─────────────────────────────────────────
# PLOT SETUP
# ─────────────────────────────────────────
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 6))
fig.patch.set_facecolor('#0f0f0f')

for ax in (ax1, ax2):
    ax.set_facecolor('#1a1a1a')
    ax.tick_params(colors='#aaa')
    for spine in ax.spines.values():
        spine.set_edgecolor('#333')

# Top: bandpass filtered signal
line_filt, = ax1.plot([], [], color='#ff6b6b', lw=1, label='Bandpass Filtered')
ax1.set_title('EMG — Bandpass Filtered (20–450 Hz)', color='white', fontsize=11, pad=8)
ax1.set_ylim(-2100, 2100)   # centered around 0 after removing DC
ax1.set_xlim(0, WINDOW)
ax1.set_ylabel('Amplitude', color='#aaa')
ax1.legend(loc='upper right', fontsize=9, facecolor='#222', labelcolor='white')

# Bottom: envelope (muscle activation level)
line_env, = ax2.plot([], [], color='#00e5ff', lw=2, label='Envelope (Activation)')
ax2.set_title('EMG — Muscle Activation Envelope', color='white', fontsize=11, pad=8)
ax2.set_ylim(0, 2100)
ax2.set_xlim(0, WINDOW)
ax2.set_ylabel('Amplitude', color='#aaa')
ax2.set_xlabel('Samples', color='#aaa')
ax2.legend(loc='upper right', fontsize=9, facecolor='#222', labelcolor='white')

plt.tight_layout(pad=2)

# ─────────────────────────────────────────
# PARSE LINE
# ─────────────────────────────────────────
def parse_emg(raw_line):
    try:
        line = raw_line.decode('utf-8', errors='ignore').strip()
        if not line or 'EMG' in line:   # skip header
            return None
        vals = line.split(',')
        if len(vals) != 7:
            return None
        emg = float(vals[0]) - 2048    # center 12-bit signal (0-4095 → -2048 to 2047)
        return emg
    except:
        return None

# ─────────────────────────────────────────
# ANIMATION
# ─────────────────────────────────────────
def update(frame):
    global zi_bp, zi_lp

    while ser.in_waiting:
        raw = ser.readline()
        emg = parse_emg(raw)
        if emg is None:
            continue

        # Bandpass filter (real-time, sample by sample)
        filtered, zi_bp = sosfilt(sos_bp, [emg], zi=zi_bp)
        filtered = filtered[0]

        # Rectify then lowpass for envelope
        rectified = abs(filtered)
        envelope, zi_lp = sosfilt(sos_lp, [rectified], zi=zi_lp)
        envelope = envelope[0]

        emg_filtered.append(filtered)
        emg_envelope.append(envelope)

    n = len(emg_filtered)
    if n < 2:
        return line_filt, line_env

    x = np.arange(n)
    line_filt.set_data(x, list(emg_filtered))
    line_env.set_data(x, list(emg_envelope))

    ax1.set_xlim(0, max(n, WINDOW))
    ax2.set_xlim(0, max(n, WINDOW))

    return line_filt, line_env

ani = animation.FuncAnimation(fig, update, interval=25, blit=True, cache_frame_data=False)

try:
    plt.show()
finally:
    ser.close()
    print("[INFO] Serial closed.")
