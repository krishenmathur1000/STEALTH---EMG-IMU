"""
EMG-Controlled Dinosaur Game
Flex your muscle to make the dino jump!

Requirements:
    pip install pygame pyserial numpy scipy

Arduino CSV format: EMG,AccelX,AccelY,AccelZ,GyroX,GyroY,GyroZ
"""

import pygame
import serial
import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi
import threading
import time
import random

# ─────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────
PORT           = 'COM8'
BAUD           = 115200
FLEX_THRESHOLD = 3      # ← set low since envelope max is ~7
FS             = 1000

# ─────────────────────────────────────────
# FILTER SETUP
# ─────────────────────────────────────────
def make_bandpass(low=20, high=450, fs=FS, order=4):
    nyq = fs / 2
    return butter(order, [low / nyq, high / nyq], btype='band', output='sos')

def make_lowpass(cutoff=10, fs=FS, order=4):
    nyq = fs / 2
    return butter(order, cutoff / nyq, btype='low', output='sos')

sos_bp = make_bandpass()
sos_lp = make_lowpass()
zi_bp  = sosfilt_zi(sos_bp) * 0
zi_lp  = sosfilt_zi(sos_lp) * 0

# ─────────────────────────────────────────
# SHARED STATE
# ─────────────────────────────────────────
emg_envelope     = 0.0
flex_detected    = False
serial_connected = False
lock = threading.Lock()

# ─────────────────────────────────────────
# SERIAL THREAD
# ─────────────────────────────────────────
def serial_reader():
    global emg_envelope, flex_detected, serial_connected
    global zi_bp, zi_lp

    try:
        ser = serial.Serial(PORT, BAUD, timeout=1)
        time.sleep(2)
        ser.reset_input_buffer()
        serial_connected = True
        print(f"[EMG] Connected to {PORT}")
        was_above = False

        while True:
            try:
                raw  = ser.readline()
                line = raw.decode('utf-8', errors='ignore').strip()
                if not line or 'EMG' in line:
                    continue
                vals = line.split(',')
                if len(vals) != 7:
                    continue

                emg = float(vals[0]) - 2048

                filtered, zi_bp = sosfilt(sos_bp, [emg], zi=zi_bp)
                filtered = filtered[0]
                rectified = abs(filtered)
                envelope, zi_lp = sosfilt(sos_lp, [rectified], zi=zi_lp)
                envelope = envelope[0]

                with lock:
                    emg_envelope = envelope
                    is_above = envelope > FLEX_THRESHOLD
                    if is_above and not was_above:
                        flex_detected = True
                    was_above = is_above

            except Exception:
                continue

    except serial.SerialException as e:
        print(f"[EMG] Could not connect: {e}")
        serial_connected = False

t = threading.Thread(target=serial_reader, daemon=True)
t.start()

# ─────────────────────────────────────────
# GAME CONSTANTS
# ─────────────────────────────────────────
W, H         = 900, 400
FPS          = 60
GROUND_Y     = 300
GRAVITY      = 0.8
JUMP_VEL     = -16
DINO_X       = 80

# Colors (greyscale like Chrome dino)
BG           = (247, 247, 247)
DARK         = (83, 83, 83)
MED          = (140, 140, 140)
LIGHT        = (200, 200, 200)
BLACK        = (30, 30, 30)
WHITE        = (255, 255, 255)
RED          = (210, 60, 60)
ACCENT       = (70, 160, 70)

pygame.init()
screen = pygame.display.set_mode((W, H))
pygame.display.set_caption("EMG Dino Game 💪")
clock  = pygame.time.Clock()

font_big   = pygame.font.SysFont('Courier', 42, bold=True)
font_med   = pygame.font.SysFont('Courier', 26, bold=True)
font_small = pygame.font.SysFont('Courier', 17)

# ─────────────────────────────────────────
# DRAW HELPERS
# ─────────────────────────────────────────
def draw_dino(surface, x, y, dead=False, frame=0):
    # Body
    pygame.draw.rect(surface, DARK, (x, y, 44, 48))
    # Head
    pygame.draw.rect(surface, DARK, (x + 14, y - 22, 30, 24))
    # Eye
    eye_color = RED if dead else WHITE
    pygame.draw.rect(surface, eye_color, (x + 34, y - 18, 7, 7))
    # Mouth
    pygame.draw.rect(surface, BG, (x + 14, y - 4, 8, 4))
    # Neck cutout
    pygame.draw.rect(surface, BG, (x, y - 22, 14, 10))
    # Tail
    pygame.draw.rect(surface, DARK, (x - 14, y + 20, 16, 10))
    pygame.draw.rect(surface, DARK, (x - 8, y + 30, 10, 10))
    # Arms
    pygame.draw.rect(surface, DARK, (x + 20, y + 10, 10, 8))
    # Legs (animated while running)
    if not dead:
        if (frame // 6) % 2 == 0:
            pygame.draw.rect(surface, DARK, (x + 6,  y + 46, 10, 20))
            pygame.draw.rect(surface, DARK, (x + 22, y + 46, 10, 12))
        else:
            pygame.draw.rect(surface, DARK, (x + 6,  y + 46, 10, 12))
            pygame.draw.rect(surface, DARK, (x + 22, y + 46, 10, 20))
    else:
        pygame.draw.rect(surface, DARK, (x + 6,  y + 46, 10, 16))
        pygame.draw.rect(surface, DARK, (x + 22, y + 46, 10, 16))

FLOOR = GROUND_Y + 68   # actual ground line Y

def draw_cactus(surface, x, ctype):
    if ctype == 0:  # single tall
        pygame.draw.rect(surface, DARK, (x + 8,  FLOOR - 60, 16, 60))
        pygame.draw.rect(surface, DARK, (x,      FLOOR - 40, 32, 12))
        pygame.draw.rect(surface, DARK, (x,      FLOOR - 52, 10, 24))
        pygame.draw.rect(surface, DARK, (x + 22, FLOOR - 48, 10, 20))
    elif ctype == 1:  # double
        for ox in [0, 28]:
            pygame.draw.rect(surface, DARK, (x + ox + 6,  FLOOR - 50, 14, 50))
            pygame.draw.rect(surface, DARK, (x + ox,      FLOOR - 34, 26, 10))
            pygame.draw.rect(surface, DARK, (x + ox,      FLOOR - 44, 8,  20))
            pygame.draw.rect(surface, DARK, (x + ox + 18, FLOOR - 40, 8,  16))
    elif ctype == 2:  # triple
        for ox in [0, 22, 44]:
            pygame.draw.rect(surface, DARK, (x + ox + 4, FLOOR - 44, 12, 44))
            pygame.draw.rect(surface, DARK, (x + ox,     FLOOR - 30, 20,  8))
            pygame.draw.rect(surface, DARK, (x + ox,     FLOOR - 38,  6, 16))
            pygame.draw.rect(surface, DARK, (x + ox + 14,FLOOR - 36,  6, 14))

def cactus_width(ctype):
    return [32, 60, 80][ctype]

def draw_cloud(surface, x, y):
    pygame.draw.rect(surface, LIGHT, (x,      y + 10, 60, 12))
    pygame.draw.rect(surface, LIGHT, (x + 10, y,      40, 22))
    pygame.draw.rect(surface, LIGHT, (x + 20, y - 8,  20, 20))

def draw_ground(surface, offset):
    pygame.draw.rect(surface, DARK, (0, FLOOR, W, 3))
    for i in range(20):
        gx = (i * 60 - offset % 60)
        pygame.draw.rect(surface, MED, (gx, FLOOR + 3, 30, 3))
        pygame.draw.rect(surface, MED, (gx + 10, FLOOR + 8, 15, 2))

def draw_emg_bar(surface, envelope):
    bx, by, bw, bh = W - 40, 20, 18, 100
    pygame.draw.rect(surface, LIGHT, (bx, by, bw, bh))
    fill = min(int((envelope / 10) * bh), bh)
    color = RED if envelope > FLEX_THRESHOLD else ACCENT
    pygame.draw.rect(surface, color, (bx, by + bh - fill, bw, fill))
    pygame.draw.rect(surface, DARK, (bx, by, bw, bh), 2)
    # Threshold line
    ty = by + bh - int((FLEX_THRESHOLD / 10) * bh)
    pygame.draw.line(surface, RED, (bx - 4, ty), (bx + bw + 4, ty), 2)
    label = font_small.render('EMG', True, DARK)
    surface.blit(label, (bx - 4, by + bh + 6))

# ─────────────────────────────────────────
# GAME
# ─────────────────────────────────────────
STATE_WAIT = 'wait'
STATE_PLAY = 'play'
STATE_DEAD = 'dead'

def run_game():
    global flex_detected

    state      = STATE_WAIT
    dino_y     = FLOOR - 68
    dino_vel   = 0
    jumping    = False
    frame      = 0
    score      = 0
    best       = 0
    speed      = 5.0
    ground_off = 0

    # Obstacles: [x, ctype]
    obstacles  = []
    obs_timer  = 80

    # Clouds: [x, y]
    clouds = [[W + random.randint(0, 300), random.randint(40, 120)] for _ in range(4)]

    while True:
        clock.tick(FPS)

        # ── Events ──
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                return
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_SPACE or event.key == pygame.K_UP:
                    with lock:
                        flex_detected = True

        # ── EMG ──
        with lock:
            envelope = emg_envelope
            jumped   = flex_detected
            if flex_detected:
                flex_detected = False

        # ── State Machine ──
        if state == STATE_WAIT:
            if jumped:
                state    = STATE_PLAY
                dino_vel = JUMP_VEL
                jumping  = True

        elif state == STATE_PLAY:
            frame += 1
            score += 1
            speed  = 5.0 + score / 500  # gradually speed up

            # Jump
            if jumped and not jumping:
                dino_vel = JUMP_VEL
                jumping  = True

            # Physics
            dino_vel += GRAVITY
            dino_y   += dino_vel
            if dino_y >= FLOOR - 68:
                dino_y  = FLOOR - 68
                dino_vel = 0
                jumping  = False

            # Ground scroll
            ground_off += speed

            # Clouds
            for c in clouds:
                c[0] -= 1.5
            clouds = [c for c in clouds if c[0] > -100]
            if len(clouds) < 4:
                clouds.append([W + random.randint(0, 200), random.randint(40, 120)])

            # Obstacles
            obs_timer -= 1
            if obs_timer <= 0:
                ctype = random.randint(0, 2)
                obstacles.append([W, ctype])
                obs_timer = random.randint(60, 130)

            for obs in obstacles:
                obs[0] -= speed
            obstacles = [o for o in obstacles if o[0] > -100]

            # Collision
            dino_rect = pygame.Rect(DINO_X + 6, dino_y - 2, 36, 48)
            for ox, ctype in obstacles:
                ow = cactus_width(ctype)
                obs_rect = pygame.Rect(ox + 4, FLOOR - [60, 50, 44][ctype], ow - 8, [60, 50, 44][ctype])
                if dino_rect.colliderect(obs_rect):
                    state = STATE_DEAD
                    best  = max(best, score // 10)

        elif state == STATE_DEAD:
            if jumped:
                state      = STATE_WAIT
                dino_y     = FLOOR - 68
                dino_vel   = 0
                jumping    = False
                frame      = 0
                score      = 0
                speed      = 5.0
                obstacles  = []
                obs_timer  = 80
                ground_off = 0

        # ── Draw ──
        screen.fill(BG)

        # Clouds
        for cx, cy in clouds:
            draw_cloud(screen, cx, cy)

        # Ground
        draw_ground(screen, ground_off)

        # Obstacles
        for ox, ctype in obstacles:
            draw_cactus(screen, ox, ctype)

        # Dino
        dead = state == STATE_DEAD
        draw_dino(screen, DINO_X, dino_y, dead=dead, frame=frame)

        # EMG bar
        draw_emg_bar(screen, envelope)

        # Score
        score_txt = font_small.render(f'HI {best:05d}  {score//10:05d}', True, MED)
        screen.blit(score_txt, (W - 220, 20))

        # Connection status
        conn_color = ACCENT if serial_connected else RED
        conn_txt   = font_small.render(
            '● EMG ON' if serial_connected else '● EMG OFF (SPACE works)',
            True, conn_color)
        screen.blit(conn_txt, (20, 20))

        # Overlays
        if state == STATE_WAIT:
            msg = font_med.render('FLEX TO START', True, DARK)
            sub = font_small.render('or press SPACE / UP arrow', True, MED)
            screen.blit(msg, (W//2 - msg.get_width()//2, H//2 - 40))
            screen.blit(sub, (W//2 - sub.get_width()//2, H//2))

        elif state == STATE_DEAD:
            msg = font_med.render('GAME OVER', True, DARK)
            sub = font_small.render('flex to restart', True, MED)
            screen.blit(msg, (W//2 - msg.get_width()//2, H//2 - 40))
            screen.blit(sub, (W//2 - sub.get_width()//2, H//2))

        pygame.display.flip()

# ─────────────────────────────────────────
# LAUNCH
# ─────────────────────────────────────────
print("[INFO] Starting EMG Dino Game...")
time.sleep(2)
run_game()