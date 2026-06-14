import pygame
import sys
import math
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
from collections import deque
import os

# ---------------------- Цветной консольный вывод ----------------------
if sys.platform == "win32":
    try:
        import colorama
        colorama.init()
    except ImportError:
        pass

class Console:
    RESET = "\033[0m"
    BOLD = "\033[1m"
    RED = "\033[91m"
    GREEN = "\033[92m"
    YELLOW = "\033[93m"
    BLUE = "\033[94m"
    MAGENTA = "\033[95m"
    CYAN = "\033[96m"
    WHITE = "\033[97m"

    @staticmethod
    def clear():
        os.system('cls' if os.name == 'nt' else 'clear')

    @staticmethod
    def _format(level, color, symbol, msg):
        return f"{color}{symbol} [{level}] {msg}{Console.RESET}"

    @classmethod
    def info(cls, msg):
        print(cls._format("INFO", cls.CYAN, "ℹ️", msg))

    @classmethod
    def ok(cls, msg):
        print(cls._format("OK", cls.GREEN, "✅", msg))

    @classmethod
    def warn(cls, msg):
        print(cls._format("WARN", cls.YELLOW, "⚠️", msg))

    @classmethod
    def error(cls, msg):
        print(cls._format("ERROR", cls.RED, "❌", msg))
# ---------------------------------------------------------------------

# Импорт классов нейросетей из отдельного файла
import ai

Console.clear()
Console.info("Загрузка библиотек...")

# ===================== НАСТРОЙКИ АРХИТЕКТУР =====================
BALL_CNN_FC_LAYERS = [256, 256]
CONTROLLER_FC_LAYERS = [64, 64]
# =================================================================

TUPLE_SCALE = 0.1
TUPLE_WIDTH  = int(800 * TUPLE_SCALE)
TUPLE_HEIGHT = int(600 * TUPLE_SCALE)

LOAD_MODEL = True
MODEL_PATH = "wiew_ai.pth"
LOAD_CONTROLLER_MODEL = True
CONTROLLER_MODEL_PATH = "controller_ai.pth"

FIXED_DT = 1.0 / 60.0
DECISION_EVERY = 4
STACK_SIZE = 4
STATE_DIM = 10

# ---------- инициализация нейросетей ----------
Console.info("Создание нейросетей...")

# Модель зрения
ai_model = ai.BallCNN(BALL_CNN_FC_LAYERS, TUPLE_HEIGHT, TUPLE_WIDTH)
if LOAD_MODEL:
    try:
        ai_model.load_state_dict(torch.load(MODEL_PATH))
        Console.ok(f"Модель зрения загружена: {MODEL_PATH}")
    except Exception as e:
        Console.error(f"Ошибка загрузки зрения: {e}")

# Модель контроллера и агент DQN
controller_net = ai.ControllerNet(CONTROLLER_FC_LAYERS, input_dim=STACK_SIZE * STATE_DIM)
controller_agent = ai.DQNAgent(controller_net,
                               CONTROLLER_FC_LAYERS,
                               STACK_SIZE * STATE_DIM,
                               eps_decay=0.9995)
if LOAD_CONTROLLER_MODEL:
    try:
        controller_agent.model.load_state_dict(torch.load(CONTROLLER_MODEL_PATH))
        controller_agent.target_model.load_state_dict(controller_agent.model.state_dict())
        Console.ok(f"Модель контроллера загружена: {CONTROLLER_MODEL_PATH}")
    except Exception as e:
        Console.error(f"Ошибка загрузки контроллера: {e} (обучение с нуля)")

optimizer = optim.Adam(ai_model.parameters(), lr=0.001)
loss_fn = nn.MSELoss()

replay_buffer = deque(maxlen=2000)
BATCH_SIZE = 32
TRAIN_EVERY = 8
CONTROLLER_REPLAY_EVERY = 1

train_vision_enabled = False
train_controller_enabled = False
ai_prediction_on = True
controller_enabled = True

pygame.init()
screen = pygame.display.set_mode((800, 600))
pygame.display.set_caption("Dual AI – motors [-5,5], normalized state, free control")
clock = pygame.time.Clock()

try:
    font = pygame.font.SysFont("Comic Sans MS", 16)
except:
    font = pygame.font.SysFont("Arial", 16)

save_msg = ""
save_timer = 0

DISK_CENTER = (400, 300)
DISK_RADIUS = 200
BALL_RADIUS = 20
MAX_DIST = DISK_RADIUS - BALL_RADIUS

MOTOR_ANGLES = [math.radians(a) for a in (90, 210, 330)]
motor_positions = [(DISK_CENTER[0] + DISK_RADIUS*math.cos(ang),
                    DISK_CENTER[1] + DISK_RADIUS*math.sin(ang)) for ang in MOTOR_ANGLES]

MIN_HEIGHT, MAX_HEIGHT = -5.0, 5.0
STEP = 0.5
MOTOR_ACTIONS = [(dm0, dm1, dm2) for dm0 in (-STEP, 0, STEP)
                               for dm1 in (-STEP, 0, STEP)
                               for dm2 in (-STEP, 0, STEP)]

def apply_action(h, a):
    dm = MOTOR_ACTIONS[a]
    for i in range(3):
        h[i] = max(MIN_HEIGHT, min(MAX_HEIGHT, h[i] + dm[i]))

motor_heights = [random.uniform(-5, 5) for _ in range(3)]
motor_heights = [max(MIN_HEIGHT, min(MAX_HEIGHT, h)) for h in motor_heights]

def rand_ball():
    ang = random.uniform(0, 2*math.pi)
    r = random.uniform(0, MAX_DIST - BALL_RADIUS)
    return (DISK_CENTER[0] + r*math.cos(ang),
            DISK_CENTER[1] + r*math.sin(ang), 0.0, 0.0)

ball_x, ball_y, ball_vx, ball_vy = rand_ball()
GRAVITY = 400.0
FRICTION = 0.1
MAX_SPEED = 500.0

tuple_view_mode = False
frame_count = 0
good_frames = 0
EARTHQUAKE = 1200
last_rew = 0.0

dx_init = ball_x - DISK_CENTER[0]
dy_init = ball_y - DISK_CENTER[1]
dist = math.hypot(dx_init, dy_init)
prev_dist = dist

state_buffer = deque(maxlen=STACK_SIZE)
prev_action = 0

def get_single_state(bx, by, bvx, bvy, m_h, last_act):
    norm_x = bx / 800.0
    norm_y = by / 600.0
    norm_vx = (bvx / MAX_SPEED + 1.0) / 2.0
    norm_vy = (bvy / MAX_SPEED + 1.0) / 2.0
    disk_x = DISK_CENTER[0] / 800.0
    disk_y = DISK_CENTER[1] / 600.0
    ms = [(h - MIN_HEIGHT) / (MAX_HEIGHT - MIN_HEIGHT) for h in m_h]
    norm_act = last_act / 26.0
    return [norm_x, norm_y, norm_vx, norm_vy, disk_x, disk_y] + ms + [norm_act]

init_state = get_single_state(ball_x, ball_y, ball_vx, ball_vy, motor_heights, prev_action)
for _ in range(STACK_SIZE):
    state_buffer.append(init_state.copy())

def get_stacked_state():
    return np.concatenate(list(state_buffer))

def plane_coeffs(pts):
    (x0,y0,z0),(x1,y1,z1),(x2,y2,z2) = pts
    det = x0*(y1-y2) + x1*(y2-y0) + x2*(y0-y1)
    if abs(det) < 1e-9: return 0,0,z0
    A = (z0*(y1-y2) + z1*(y2-y0) + z2*(y0-y1)) / det
    B = (z0*(x2-x1) + z1*(x0-x2) + z2*(x1-x0)) / det
    C = (z0*(x1*y2 - x2*y1) + z1*(x2*y0 - x0*y2) + z2*(x0*y1 - x1*y0)) / det
    return A,B,C

def draw_ball(s, c):
    x,y=c
    pygame.draw.circle(s,(255,140,0),(x,y),BALL_RADIUS)
    pygame.draw.circle(s,(0,0,0),(x+4,y+6),BALL_RADIUS-2)
    pygame.draw.circle(s,(255,140,0),(x,y),BALL_RADIUS-2)
    pygame.draw.circle(s,(255,255,255),(x-5,y-5),BALL_RADIUS//3)

def draw_motors(s, h):
    for i,(pos,hv) in enumerate(zip(motor_positions, h)):
        t = max(0, min(1, (hv - MIN_HEIGHT) / (MAX_HEIGHT - MIN_HEIGHT)))
        color = (int(255*t), 0, int(255*(1-t)))
        pygame.draw.circle(s, color, (int(pos[0]), int(pos[1])), 15)
        lab = font.render(f"M{i+1}:{hv:.1f}", True, (255,255,255))
        s.blit(lab, (int(pos[0])-lab.get_width()//2, int(pos[1])-30))

def draw_debug_overlay(s, fps, loss1, loss2, eps, memory_size, dist, reward, vision_on, ctrl_on, save_msg):
    y_offset = 10
    lines = [
        f"FPS: {int(fps)}",
        f"Loss V: {loss1:.4f}  C: {loss2:.4f}",
        f"Epsilon: {eps:.3f}  Memory: {memory_size}",
        f"Dist: {dist:.1f}  Reward: {reward:.2f}",
        f"Vision: {'ON' if vision_on else 'OFF'}  Ctrl: {'ON' if ctrl_on else 'OFF'}"
    ]
    if save_msg:
        lines.append(save_msg)

    for line in lines:
        surf = font.render(line, True, (255, 255, 0))
        s.blit(surf, (10, y_offset))
        y_offset += 20

def get_screen_tensor(surface):
    small = pygame.transform.scale(surface, (TUPLE_WIDTH, TUPLE_HEIGHT))
    arr = pygame.surfarray.pixels3d(small)
    arr = np.array(arr, copy=True)
    arr = arr.transpose(1, 0, 2)
    img_tensor = torch.from_numpy(arr).float().div_(255.0)
    img_tensor = img_tensor.permute(2, 0, 1).unsqueeze(0)
    return img_tensor, arr

def predict_positions(img_tensor):
    with torch.no_grad():
        pred = ai_model(img_tensor).squeeze().numpy()
        return (pred[0]*800, pred[1]*600, pred[2]*800, pred[3]*600)

# ----------------------------------------------------
Console.info("Управление (клавиши):")
Console.info("  1 / 2  — сохранить модель зрения / контроллера")
Console.info("  V / B  — вкл./выкл. обучение зрения / контроллера")
Console.info("  C      — вкл./выкл. автопилот (ручное управление)")
Console.info("  M      — показать вход нейросети")
Console.info("  T      — показать предсказание позиций")
Console.info("Ручное управление (когда автопилот выкл): Q/A, W/S, E/D")

running = True
loss_value = 0.0
controller_loss = 0.0
physics_step_counter = 0

last_stacked_state = None
last_action = None
last_dist_before_action = None
decision_made = False

while running:
    clock.tick(0)
    fps = clock.get_fps()
    frame_count += 1

    if save_timer > 0:
        save_timer -= 1
        if save_timer == 0: save_msg = ""

    for ev in pygame.event.get():
        if ev.type == pygame.QUIT:
            running = False
        if ev.type == pygame.KEYDOWN:
            if ev.key == pygame.K_p:
                _, arr = get_screen_tensor(screen)
                Console.info(f"Форма тензора экрана: {arr.shape}, пикселей: {arr.size}")
            elif ev.key == pygame.K_m:
                tuple_view_mode = not tuple_view_mode
            elif ev.key == pygame.K_t:
                ai_prediction_on = not ai_prediction_on
            elif ev.key == pygame.K_c:
                controller_enabled = not controller_enabled
            elif ev.key == pygame.K_v:
                train_vision_enabled = not train_vision_enabled
            elif ev.key == pygame.K_b:
                train_controller_enabled = not train_controller_enabled
            elif ev.key == pygame.K_1:
                torch.save(ai_model.state_dict(), MODEL_PATH)
                Console.ok("Модель зрения сохранена.")
                save_msg = "Vision saved"; save_timer = 120
            elif ev.key == pygame.K_2:
                torch.save(controller_agent.model.state_dict(), CONTROLLER_MODEL_PATH)
                Console.ok("Модель контроллера сохранена.")
                save_msg = "Controller saved"; save_timer = 120

    keys = pygame.key.get_pressed()
    if not controller_enabled:
        if keys[pygame.K_q]: motor_heights[0] = min(MAX_HEIGHT, motor_heights[0] + STEP)
        if keys[pygame.K_a]: motor_heights[0] = max(MIN_HEIGHT, motor_heights[0] - STEP)
        if keys[pygame.K_w]: motor_heights[1] = min(MAX_HEIGHT, motor_heights[1] + STEP)
        if keys[pygame.K_s]: motor_heights[1] = max(MIN_HEIGHT, motor_heights[1] - STEP)
        if keys[pygame.K_e]: motor_heights[2] = min(MAX_HEIGHT, motor_heights[2] + STEP)
        if keys[pygame.K_d]: motor_heights[2] = max(MIN_HEIGHT, motor_heights[2] - STEP)

    # Физика
    pts = [(p[0],p[1],h) for p,h in zip(motor_positions, motor_heights)]
    A,B,C = plane_coeffs(pts)
    grad = math.hypot(A,B)
    if grad > 1e-6:
        factor = GRAVITY / math.sqrt(A*A + B*B + 1)
        ax, ay = -A*factor, -B*factor
    else:
        ax = ay = 0.0

    ball_vx += ax * FIXED_DT
    ball_vy += ay * FIXED_DT
    ball_vx *= (1.0 - min(FRICTION * FIXED_DT, 1.0))
    ball_vy *= (1.0 - min(FRICTION * FIXED_DT, 1.0))
    sp = math.hypot(ball_vx, ball_vy)
    if sp > MAX_SPEED:
        ball_vx = ball_vx / sp * MAX_SPEED
        ball_vy = ball_vy / sp * MAX_SPEED
    ball_x += ball_vx * FIXED_DT
    ball_y += ball_vy * FIXED_DT

    dx = ball_x - DISK_CENTER[0]; dy = ball_y - DISK_CENTER[1]
    dist = math.hypot(dx, dy)
    if dist > MAX_DIST:
        ang = math.atan2(dy, dx)
        ball_x = DISK_CENTER[0] + MAX_DIST*math.cos(ang)
        ball_y = DISK_CENTER[1] + MAX_DIST*math.sin(ang)
        rdx, rdy = dx/dist, dy/dist
        rsp = ball_vx*rdx + ball_vy*rdy
        if rsp > 0:
            ball_vx -= rsp*rdx*0.8
            ball_vy -= rsp*rdy*0.8
        dist = MAX_DIST

    # Контроллер
    decision_made = False
    if controller_enabled and (physics_step_counter % DECISION_EVERY == 0):
        current_single = get_single_state(ball_x, ball_y, ball_vx, ball_vy, motor_heights, prev_action)
        state_buffer.append(current_single)
        stacked_state = get_stacked_state()

        if last_stacked_state is not None and train_controller_enabled:
            reward = 0.5 - dist / MAX_DIST
            if dist < 20:
                reward = min(1.0, reward + 0.2)
            last_rew = reward
            controller_agent.remember(last_stacked_state, last_action, reward, stacked_state, False)

        action = controller_agent.act(stacked_state)
        apply_action(motor_heights, action)
        last_stacked_state = stacked_state
        last_action = action
        last_dist_before_action = dist
        prev_action = action
        decision_made = True

        if controller_agent.epsilon > controller_agent.eps_min:
            controller_agent.epsilon *= controller_agent.eps_decay
    else:
        current_single = get_single_state(ball_x, ball_y, ball_vx, ball_vy, motor_heights, prev_action)
        state_buffer.append(current_single)

    if train_controller_enabled and physics_step_counter % CONTROLLER_REPLAY_EVERY == 0:
        controller_agent.replay(64)
        controller_loss = controller_agent.latest_loss

    physics_step_counter += 1

    # Землетрясение
    if dist <= 40:
        good_frames += 1
    else:
        good_frames = 0
    if good_frames >= EARTHQUAKE:
        angle = random.uniform(0, 2*math.pi)
        offset = random.uniform(0, 50)
        new_ball_x = ball_x + offset*math.cos(angle)
        new_ball_y = ball_y + offset*math.sin(angle)
        dx = new_ball_x - DISK_CENTER[0]
        dy = new_ball_y - DISK_CENTER[1]
        if math.hypot(dx, dy) > MAX_DIST:
            ang = math.atan2(dy, dx)
            new_ball_x = DISK_CENTER[0] + MAX_DIST*math.cos(ang)
            new_ball_y = DISK_CENTER[1] + MAX_DIST*math.sin(ang)
        ball_x, ball_y = new_ball_x, new_ball_y
        ball_vx, ball_vy = 0.0, 0.0
        prev_dist = math.hypot(ball_x-DISK_CENTER[0], ball_y-DISK_CENTER[1])
        good_frames = 0
        Console.warn("Землетрясение! Шар сброшен.")
        save_msg = "EARTHQUAKE!"
        save_timer = 120
        reset_state = get_single_state(ball_x, ball_y, ball_vx, ball_vy, motor_heights, prev_action)
        state_buffer.clear()
        for _ in range(STACK_SIZE):
            state_buffer.append(reset_state.copy())
        last_stacked_state = None

    # Рендер
    screen.fill((30,30,30))
    pygame.draw.circle(screen, (150,150,150), DISK_CENTER, DISK_RADIUS)
    pygame.draw.circle(screen, (0,255,0), DISK_CENTER, 10)
    draw_motors(screen, motor_heights)
    draw_ball(screen, (int(ball_x), int(ball_y)))

    img_tensor, img_arr = get_screen_tensor(screen)

    if ai_prediction_on:
        pbx, pby, pdx, pdy = predict_positions(img_tensor)
        sq = BALL_RADIUS*2+10
        r1 = pygame.Rect(0,0,sq,sq); r1.center = (int(pbx), int(pby))
        pygame.draw.rect(screen, (255,0,0), r1, 3)
        r2 = pygame.Rect(0,0,20,20); r2.center = (int(pdx), int(pdy))
        pygame.draw.rect(screen, (0,255,0), r2, 3)

    draw_debug_overlay(screen, fps, loss_value, controller_loss,
                       controller_agent.epsilon, len(controller_agent.memory),
                       dist, last_rew,
                       train_vision_enabled, train_controller_enabled,
                       save_msg)

    if tuple_view_mode:
        small_surf = pygame.Surface((TUPLE_WIDTH, TUPLE_HEIGHT))
        pygame.surfarray.blit_array(small_surf, img_arr.transpose(1,0,2))
        scaled = pygame.transform.scale(small_surf, (800,600))
        screen.blit(scaled, (0,0))

    pygame.display.flip()

    # Обучение зрения
    if train_vision_enabled:
        target = [ball_x/800, ball_y/600, DISK_CENTER[0]/800, DISK_CENTER[1]/600]
        replay_buffer.append((img_tensor.squeeze(0).clone(), torch.FloatTensor(target)))
        if frame_count % TRAIN_EVERY == 0 and len(replay_buffer) >= BATCH_SIZE:
            batch = random.sample(replay_buffer, BATCH_SIZE)
            imgs = torch.stack([x[0] for x in batch])
            tgts = torch.stack([x[1] for x in batch])
            ai_model.train()
            loss = loss_fn(ai_model(imgs), tgts)
            optimizer.zero_grad(); loss.backward(); optimizer.step()
            loss_value = loss.item()
            ai_model.eval()

pygame.quit()
sys.exit()