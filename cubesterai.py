import pygame
import sys
import math
import random
import time
import re
import threading
import queue
from collections import deque

try:
    import requests
except Exception:
    requests = None


MOVES = ["U", "D", "L", "R", "F", "B"]
MOVE_TOKENS = ["U", "U'", "U2", "D", "D'", "D2", "L", "L'", "L2", "R", "R'", "R2", "F", "F'", "F2", "B", "B'", "B2"]

COLOR_MAP = {
    "W": (245, 245, 245),
    "Y": (245, 220, 60),
    "R": (220, 60, 60),
    "O": (255, 140, 40),
    "G": (60, 180, 90),
    "B": (70, 120, 240),
}

EDGE_COLOR = (15, 15, 18)
BG = (18, 18, 22)

MOVE_RE_STRICT = re.compile(r"^\s*([UDFBLR])([']|2)?\s*$")
IDX_RE = re.compile(r"^\s*([1-9]|1[0-2])\s*$")


def clamp(v, lo, hi):
    return lo if v < lo else hi if v > hi else v


def rot_x(p, a):
    x, y, z = p
    ca, sa = math.cos(a), math.sin(a)
    return (x, y * ca - z * sa, y * sa + z * ca)


def rot_y(p, a):
    x, y, z = p
    ca, sa = math.cos(a), math.sin(a)
    return (x * ca + z * sa, y, -x * sa + z * ca)


def rot_z(p, a):
    x, y, z = p
    ca, sa = math.cos(a), math.sin(a)
    return (x * ca - y * sa, x * sa + y * ca, z)


def rot_axis(p, axis, a):
    ax, ay, az = axis
    if ax == 1:
        return rot_x(p, a)
    if ay == 1:
        return rot_y(p, a)
    return rot_z(p, a)


def project(p, w, h, fov, dist):
    x, y, z = p
    z = z + dist
    if z <= 0.01:
        z = 0.01
    s = fov / z
    return (int(w / 2 + x * s), int(h / 2 - y * s), z)


def parse_move_strict(text):
    if not text:
        return None
    t = text.strip().upper().replace("’", "'")
    m = MOVE_RE_STRICT.match(t)
    if not m:
        return None
    return m.group(1) + (m.group(2) or "")


def invert_move(mv):
    mv = mv.strip()
    if mv.endswith("2"):
        return mv
    if mv.endswith("'"):
        return mv[:-1]
    return mv + "'"


def parse_index(text):
    if not text:
        return None
    t = text.strip()
    m = IDX_RE.match(t)
    if not m:
        return None
    return int(m.group(1))


def build_choice_prompt(facelets_urfdlb, recent_moves, candidates, turn_idx, attempt_idx, last_bad_choice):
    recent = " ".join(recent_moves[-12:]) if recent_moves else ""
    lines = []
    lines.append("You must choose a plan by OUTPUTTING ONLY A NUMBER.")
    lines.append("Output exactly one integer corresponding to a candidate plan. No other text.")
    lines.append("Example output: 1")
    if last_bad_choice is not None:
        lines.append(f"IMPORTANT: Do NOT output {last_bad_choice} again. Pick a different number.")
    lines.append("")
    lines.append(f"Planning turn: {turn_idx}")
    lines.append(f"Attempt: {attempt_idx}/4")
    lines.append(f"Facelets (URFDLB, 54 chars): {facelets_urfdlb}")
    lines.append(f"Recent moves: {recent}")
    lines.append("")
    lines.append("Candidates:")
    for i, c in enumerate(candidates, 1):
        lines.append(f"{i}) {c['plan']}")
    lines.append("")
    lines.append("Output (number only):")
    return "\n".join(lines)


class OllamaChoiceAgent:
    def __init__(self, model, host="http://localhost:11434", temperature=0.1, timeout_s=90.0, retries=0):
        self.model = model
        self.host = host.rstrip("/")
        self.temperature = float(temperature)
        self.timeout_s = float(timeout_s)
        self.retries = int(retries)

    def pick_index(self, prompt):
        if requests is None:
            return None, {"error": "requests not installed. Run: pip install requests"}
        url = f"{self.host}/api/generate"
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": self.temperature,
                "top_p": 1.0,
                "num_predict": 8,
                "repeat_penalty": 1.05,
                "stop": ["\n"],
            },
        }

        last_err = None
        for _ in range(self.retries + 1):
            try:
                r = requests.post(url, json=payload, timeout=self.timeout_s)
                r.raise_for_status()
                data = r.json()
                raw = (data.get("response", "") or "").strip()
                idx = parse_index(raw)
                if idx is not None:
                    return idx, {"raw": raw}
                last_err = f"Unparseable output: {raw!r}"
            except Exception as e:
                last_err = str(e)
            time.sleep(0.1)

        return None, {"error": last_err}


class AiWorker:
    def __init__(self, agent):
        self.agent = agent
        self.q_in = queue.Queue()
        self.q_out = queue.Queue()
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()

    def request_choice(self, prompt, max_n):
        self.q_in.put((prompt, max_n))

    def poll(self):
        try:
            return self.q_out.get_nowait()
        except queue.Empty:
            return None

    def _run(self):
        while True:
            prompt, max_n = self.q_in.get()
            idx, meta = self.agent.pick_index(prompt)
            ok = (idx is not None) and (1 <= idx <= max_n)
            self.q_out.put((idx, meta, ok))


class Cube:
    def __init__(self):
        self.reset()

    def copy(self):
        c = Cube()
        c.state = {k: v[:] for k, v in self.state.items()}
        return c

    def reset(self):
        self.state = {
            "U": ["W"] * 9,
            "R": ["R"] * 9,
            "F": ["G"] * 9,
            "D": ["Y"] * 9,
            "L": ["O"] * 9,
            "B": ["B"] * 9,
        }

    def is_solved(self):
        return all(len(set(face)) == 1 for face in self.state.values())

    def _rot_face_cw(self, f):
        s = self.state[f]
        self.state[f] = [s[6], s[3], s[0], s[7], s[4], s[1], s[8], s[5], s[2]]

    def _quarter_turn(self, base):
        s = self.state

        if base == "U":
            self._rot_face_cw("U")
            F = s["F"][:]; R = s["R"][:]; B = s["B"][:]; L = s["L"][:]
            s["R"][0:3] = F[0:3]
            s["B"][0:3] = R[0:3]
            s["L"][0:3] = B[0:3]
            s["F"][0:3] = L[0:3]

        elif base == "D":
            self._rot_face_cw("D")
            F = s["F"][:]; R = s["R"][:]; B = s["B"][:]; L = s["L"][:]
            s["L"][6:9] = F[6:9]
            s["B"][6:9] = L[6:9]
            s["R"][6:9] = B[6:9]
            s["F"][6:9] = R[6:9]

        elif base == "F":
            self._rot_face_cw("F")
            U = s["U"][:]; R = s["R"][:]; D = s["D"][:]; L = s["L"][:]
            s["R"][0], s["R"][3], s["R"][6] = U[6], U[7], U[8]
            s["D"][0:3] = [L[8], L[5], L[2]]
            s["L"][2], s["L"][5], s["L"][8] = D[2], D[1], D[0]
            s["U"][6:9] = [R[6], R[3], R[0]]

        elif base == "B":
            self._rot_face_cw("B")
            U = s["U"][:]; R = s["R"][:]; D = s["D"][:]; L = s["L"][:]
            s["L"][0], s["L"][3], s["L"][6] = U[2], U[1], U[0]
            s["D"][6:9] = [L[6], L[3], L[0]]
            s["R"][2], s["R"][5], s["R"][8] = D[8], D[7], D[6]
            s["U"][0:3] = [R[2], R[5], R[8]]

        elif base == "L":
            self._rot_face_cw("L")
            U = s["U"][:]; F = s["F"][:]; D = s["D"][:]; B = s["B"][:]
            s["F"][0], s["F"][3], s["F"][6] = U[0], U[3], U[6]
            s["D"][0], s["D"][3], s["D"][6] = F[0], F[3], F[6]
            s["B"][8], s["B"][5], s["B"][2] = D[0], D[3], D[6]
            s["U"][0], s["U"][3], s["U"][6] = B[8], B[5], B[2]

        elif base == "R":
            self._rot_face_cw("R")
            U = s["U"][:]; F = s["F"][:]; D = s["D"][:]; B = s["B"][:]
            s["B"][6], s["B"][3], s["B"][0] = U[2], U[5], U[8]
            s["D"][2], s["D"][5], s["D"][8] = B[6], B[3], B[0]
            s["F"][2], s["F"][5], s["F"][8] = D[2], D[5], D[8]
            s["U"][2], s["U"][5], s["U"][8] = F[2], F[5], F[8]

    def apply_quarter(self, base, clockwise=True):
        if clockwise:
            self._quarter_turn(base)
        else:
            self._quarter_turn(base)
            self._quarter_turn(base)
            self._quarter_turn(base)


def sticker_index(face, x, y, z):
    if face == "U":
        row = z + 1
        col = x + 1
        return row * 3 + col
    if face == "D":
        row = 1 - z
        col = x + 1
        return row * 3 + col
    if face == "F":
        row = 1 - y
        col = x + 1
        return row * 3 + col
    if face == "B":
        row = 1 - y
        col = 1 - x
        return row * 3 + col
    if face == "R":
        row = 1 - y
        col = 1 - z
        return row * 3 + col
    if face == "L":
        row = 1 - y
        col = z + 1
        return row * 3 + col
    return 0


def quad_from_face(x, y, z, face, size, gap):
    s = size / 2
    gx = x * (size + gap)
    gy = y * (size + gap)
    gz = z * (size + gap)

    if face == "U":
        return [(gx - s, gy + s, gz - s), (gx + s, gy + s, gz - s), (gx + s, gy + s, gz + s), (gx - s, gy + s, gz + s)]
    if face == "D":
        return [(gx - s, gy - s, gz + s), (gx + s, gy - s, gz + s), (gx + s, gy - s, gz - s), (gx - s, gy - s, gz - s)]
    if face == "F":
        return [(gx - s, gy + s, gz + s), (gx + s, gy + s, gz + s), (gx + s, gy - s, gz + s), (gx - s, gy - s, gz + s)]
    if face == "B":
        return [(gx + s, gy + s, gz - s), (gx - s, gy + s, gz - s), (gx - s, gy - s, gz - s), (gx + s, gy - s, gz - s)]
    if face == "R":
        return [(gx + s, gy + s, gz + s), (gx + s, gy + s, gz - s), (gx + s, gy - s, gz - s), (gx + s, gy - s, gz + s)]
    if face == "L":
        return [(gx - s, gy + s, gz - s), (gx - s, gy + s, gz + s), (gx - s, gy - s, gz + s), (gx - s, gy - s, gz - s)]
    return []


def draw_button(screen, rect, text, font, hover):
    bg = (35, 35, 40) if not hover else (55, 55, 65)
    pygame.draw.rect(screen, bg, rect, border_radius=10)
    pygame.draw.rect(screen, (90, 90, 100), rect, 2, border_radius=10)
    label = font.render(text, True, (240, 240, 240))
    screen.blit(label, label.get_rect(center=rect.center))


FACE_ORDER = ["U", "R", "F", "D", "L", "B"]


def facelets_URFDLB(cube):
    return "".join("".join(cube.state[f]) for f in FACE_ORDER)


def mismatch_score(cube):
    s = 0
    for f in FACE_ORDER:
        center = cube.state[f][4]
        s += sum(1 for c in cube.state[f] if c != center)
    return s


def violates_repeat_rules(recent_moves, mv):
    mv = parse_move_strict(mv)
    if mv is None:
        return True
    r = recent_moves
    if r:
        if invert_move(r[-1]) == mv:
            return True
    if len(r) >= 2:
        if r[-1][0] == mv[0] and r[-2][0] == mv[0]:
            return True
    if len(r) >= 4:
        if r[-4:] == [mv, invert_move(mv), mv, invert_move(mv)]:
            return True
    return False


def first_face(plan):
    p = plan.strip().split(" ")
    return p[0][0] if p and p[0] else None


def apply_move_to_state(st, mv):
    base = mv[0]
    if mv.endswith("2"):
        st.apply_quarter(base, clockwise=True)
        st.apply_quarter(base, clockwise=True)
    elif mv.endswith("'"):
        st.apply_quarter(base, clockwise=False)
    else:
        st.apply_quarter(base, clockwise=True)


def candidate_plans(cube, recent_moves, forbidden_first_faces, plan_len=7, beam=48, topk=10, diversify=0):
    base = mismatch_score(cube)
    beam_items = [("", cube, base, recent_moves[-8:] if recent_moves else [])]

    for _ in range(plan_len):
        next_items = []
        for plan, st, _, r in beam_items:
            for mv in MOVE_TOKENS:
                if violates_repeat_rules(r, mv):
                    continue
                st2 = st.copy()
                apply_move_to_state(st2, mv)
                sc2 = mismatch_score(st2)
                r2 = (r + [mv])[-8:]
                p2 = (plan + " " + mv).strip()
                # small randomness for diversification when requested
                jitter = 0.0
                if diversify > 0:
                    jitter = random.random() * (0.18 * diversify)
                next_items.append((p2, st2, sc2 + jitter, r2))
        next_items.sort(key=lambda t: t[2])
        beam_items = next_items[:beam] if next_items else []
        if not beam_items:
            break

    plans = []
    for p, _, sc, _ in beam_items[: max(36, topk * 4)]:
        ff = first_face(p)
        if ff is not None and ff in forbidden_first_faces:
            continue
        plans.append({"plan": p, "score": sc})
        if len(plans) >= topk:
            break

    if not plans:
        for p, _, sc, _ in beam_items[:topk]:
            plans.append({"plan": p, "score": sc})

    if not plans:
        plans = [{"plan": "R", "score": base}]

    plans.sort(key=lambda d: d["score"])
    return plans


def draw_2d_net(screen, cube, x0, y0, sticker=18, gap=2, highlight_face=None):
    layout = [("U", 1, 0), ("L", 0, 1), ("F", 1, 1), ("R", 2, 1), ("B", 3, 1), ("D", 1, 2)]
    face_px = 3 * sticker + 2 * gap
    pad = 10
    for face, cx, cy in layout:
        x = x0 + cx * (face_px + pad)
        y = y0 + cy * (face_px + pad)
        s = cube.state[face]
        for i in range(9):
            r = i // 3
            c = i % 3
            px = x + c * (sticker + gap)
            py = y + r * (sticker + gap)
            rect = pygame.Rect(px, py, sticker, sticker)
            pygame.draw.rect(screen, COLOR_MAP[s[i]], rect)
            bw = 3 if (highlight_face == face) else 1
            bc = (255, 255, 255) if (highlight_face == face) else (20, 20, 20)
            pygame.draw.rect(screen, bc, rect, bw)


def main():
    pygame.init()
    W, H = 1200, 760
    screen = pygame.display.set_mode((W, H))
    pygame.display.set_caption("CubesterAI — Plan + Execute (Spin-Down/Up)")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("consolas", 16)
    big = pygame.font.SysFont("consolas", 22, bold=True)

    cube = Cube()

    agent_name = "Ollama: dolphin-mistral:latest"
    agent = OllamaChoiceAgent("dolphin-mistral:latest")
    worker = AiWorker(agent)

    solving = False
    max_ai_moves = 400

    yaw = 0.75
    pitch = -0.55
    zoom_dist = 9.0
    fov = 700.0

    dragging = False
    last_mouse = (0, 0)

    btn_scramble = pygame.Rect(930, 70, 240, 50)
    btn_reset = pygame.Rect(930, 130, 240, 50)
    btn_solve = pygame.Rect(930, 190, 240, 50)
    btn_stop = pygame.Rect(930, 250, 240, 50)

    cubie_size = 1.02
    gap = 0.02

    move_queue = []
    anim_active = False
    anim_base = None
    anim_axis = (0, 1, 0)
    anim_layer = ("y", 1)
    anim_dir = 1
    anim_angle = 0.0
    anim_target = 0.0
    anim_speed = math.pi * 5.2

    sign = {"U": -1, "D": +1, "R": -1, "L": +1, "F": -1, "B": +1}
    axis_layer = {
        "U": ((0, 1, 0), ("y", 1)),
        "D": ((0, 1, 0), ("y", -1)),
        "R": ((1, 0, 0), ("x", 1)),
        "L": ((1, 0, 0), ("x", -1)),
        "F": ((0, 0, 1), ("z", 1)),
        "B": ((0, 0, 1), ("z", -1)),
    }

    ai_moves = []
    last_text = "Scramble, then Solve. If AI stalls/loops, it spins down & replans, then continues."
    run_start = None
    run_end = None

    plan_pending = False
    plan_turn = 0
    plan_attempt = 0
    current_candidates = []
    max_candidate_n = 0
    last_bad_choice = None

    state_window = deque(maxlen=18)
    last_progress_at = 0
    best_seen_score = None

    forbidden_first_faces = deque(maxlen=5)
    diversify_level = 0

    # Spin-down/up state machine (camera spin, not cube face turns)
    mode = "NORMAL"  # NORMAL, SPINDOWN, SPINUP
    mode_t = 0.0
    SPIN_DOWN_S = 0.35
    SPIN_UP_S = 0.35
    SPIN_RATE = 7.5  # radians/sec
    pending_replan = False

    def elapsed_s():
        if run_start is None:
            return 0.0
        end = run_end if run_end is not None else time.time()
        return max(0.0, end - run_start)

    def hard_stop(msg):
        nonlocal solving, plan_pending, run_end, last_text, mode, pending_replan
        solving = False
        plan_pending = False
        pending_replan = False
        mode = "NORMAL"
        if run_start is not None and run_end is None:
            run_end = time.time()
        last_text = msg

    def start_spin_replan(reason, avoid_face=None, avoid_choice=None):
        nonlocal mode, mode_t, pending_replan, last_bad_choice, last_text, diversify_level
        if not solving:
            return
        move_queue.clear()
        # steer away from the face that caused trouble
        if avoid_face:
            forbidden_first_faces.append(avoid_face)
        last_bad_choice = avoid_choice
        diversify_level = min(6, diversify_level + 1)
        pending_replan = True
        mode = "SPINDOWN"
        mode_t = 0.0
        last_text = f"Spin-down: {reason} → replanning"

    def cubie_in_layer(x, y, z, layer):
        axis, val = layer
        if axis == "x":
            return x == val
        if axis == "y":
            return y == val
        return z == val

    def enqueue_anim_from_move(mv_text):
        mv = parse_move_strict(mv_text)
        if not mv:
            return False
        base = mv[0]
        suf = mv[1:] if len(mv) > 1 else ""
        if suf == "2":
            move_queue.append((base, True))
            move_queue.append((base, True))
        elif suf == "'":
            move_queue.append((base, False))
        else:
            move_queue.append((base, True))
        return True

    def scramble(n=25):
        alg = [random.choice(MOVES) + random.choice(["", "'", "2"]) for _ in range(n)]
        for mv in alg:
            enqueue_anim_from_move(mv)
        return alg

    def start_next_animation():
        nonlocal anim_active, anim_base, anim_axis, anim_layer, anim_dir, anim_angle, anim_target
        if anim_active or not move_queue:
            return
        base, clockwise = move_queue.pop(0)
        anim_base = base
        anim_axis, anim_layer = axis_layer[base]
        anim_dir = sign[base] * (1 if clockwise else -1)
        anim_angle = 0.0
        anim_target = anim_dir * (math.pi / 2)
        anim_active = True

    def commit_animation():
        nonlocal anim_active, anim_angle, best_seen_score, last_progress_at, diversify_level
        clockwise = (anim_dir == sign[anim_base])
        cube.apply_quarter(anim_base, clockwise=clockwise)
        mv_txt = anim_base + ("" if clockwise else "'")

        if run_start is not None:
            if violates_repeat_rules(ai_moves, mv_txt):
                start_spin_replan("repeat/backtrack blocked", avoid_face=mv_txt[0], avoid_choice=last_bad_choice)
                anim_active = False
                anim_angle = 0.0
                return

            ai_moves.append(mv_txt)

            sig = facelets_URFDLB(cube)
            if sig in state_window:
                start_spin_replan("loop detected", avoid_face=mv_txt[0], avoid_choice=last_bad_choice)
                anim_active = False
                anim_angle = 0.0
                return
            state_window.append(sig)

            sc = mismatch_score(cube)
            if best_seen_score is None or sc < best_seen_score:
                best_seen_score = sc
                last_progress_at = len(ai_moves)
                diversify_level = max(0, diversify_level - 1)

            if len(ai_moves) - last_progress_at >= 180:
                start_spin_replan("no progress", avoid_face=mv_txt[0], avoid_choice=last_bad_choice)
                anim_active = False
                anim_angle = 0.0
                return

            if len(ai_moves) >= max_ai_moves:
                hard_stop(f"Failed: hit {max_ai_moves} moves")
                anim_active = False
                anim_angle = 0.0
                move_queue.clear()
                return

        anim_angle = 0.0
        anim_active = False

    def request_planning_attempt():
        nonlocal plan_pending, plan_attempt, last_text
        plan_attempt += 1
        facelets = facelets_URFDLB(cube)
        prompt = build_choice_prompt(facelets, ai_moves, current_candidates, plan_turn, plan_attempt, last_bad_choice)
        plan_pending = True
        worker.request_choice(prompt, max_candidate_n)
        last_text = f"Thinking... (plan {plan_turn}, attempt {plan_attempt})"

    def begin_planning():
        nonlocal plan_turn, plan_attempt, current_candidates, max_candidate_n
        plan_turn += 1
        plan_attempt = 0
        current_candidates = candidate_plans(
            cube,
            ai_moves,
            set(forbidden_first_faces),
            plan_len=7 + min(3, diversify_level // 2),
            beam=48 + diversify_level * 6,
            topk=10,
            diversify=diversify_level,
        )
        max_candidate_n = len(current_candidates)
        request_planning_attempt()

    running = True
    while running:
        dt = clock.tick(60) / 1000.0
        mx, my = pygame.mouse.get_pos()

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            if event.type == pygame.MOUSEWHEEL:
                zoom_dist = clamp(zoom_dist - event.y * 0.6, 6.0, 14.0)

            if event.type == pygame.MOUSEBUTTONDOWN:
                if event.button == 1:
                    if btn_scramble.collidepoint((mx, my)):
                        alg = scramble(25)
                        solving = False
                        plan_pending = False
                        run_start = None
                        run_end = None
                        ai_moves.clear()
                        state_window.clear()
                        forbidden_first_faces.clear()
                        diversify_level = 0
                        best_seen_score = None
                        last_progress_at = 0
                        last_bad_choice = None
                        mode = "NORMAL"
                        pending_replan = False
                        last_text = "Scramble queued: " + " ".join(alg)
                    elif btn_reset.collidepoint((mx, my)):
                        cube.reset()
                        move_queue.clear()
                        anim_active = False
                        solving = False
                        plan_pending = False
                        plan_turn = 0
                        plan_attempt = 0
                        run_start = None
                        run_end = None
                        ai_moves.clear()
                        state_window.clear()
                        forbidden_first_faces.clear()
                        diversify_level = 0
                        best_seen_score = None
                        last_progress_at = 0
                        last_bad_choice = None
                        mode = "NORMAL"
                        pending_replan = False
                        last_text = "Reset."
                    elif btn_solve.collidepoint((mx, my)):
                        if cube.is_solved():
                            last_text = "Already solved."
                        else:
                            solving = True
                            plan_pending = False
                            plan_turn = 0
                            plan_attempt = 0
                            move_queue.clear()
                            ai_moves.clear()
                            state_window.clear()
                            state_window.append(facelets_URFDLB(cube))
                            forbidden_first_faces.clear()
                            diversify_level = 0
                            best_seen_score = mismatch_score(cube)
                            last_progress_at = 0
                            last_bad_choice = None
                            mode = "NORMAL"
                            pending_replan = False
                            run_start = time.time()
                            run_end = None
                            last_text = "Solving started."
                    elif btn_stop.collidepoint((mx, my)):
                        hard_stop("Stopped.")
                if event.button == 3:
                    dragging = True
                    last_mouse = (mx, my)

            if event.type == pygame.MOUSEBUTTONUP:
                if event.button == 3:
                    dragging = False

            if event.type == pygame.MOUSEMOTION and dragging:
                dx = mx - last_mouse[0]
                dy = my - last_mouse[1]
                yaw += dx * 0.008
                pitch += dy * 0.008
                pitch = clamp(pitch, -1.35, 1.35)
                last_mouse = (mx, my)

            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                if event.key == pygame.K_SPACE:
                    alg = scramble(25)
                    solving = False
                    plan_pending = False
                    run_start = None
                    run_end = None
                    ai_moves.clear()
                    state_window.clear()
                    forbidden_first_faces.clear()
                    diversify_level = 0
                    best_seen_score = None
                    last_progress_at = 0
                    last_bad_choice = None
                    mode = "NORMAL"
                    pending_replan = False
                    last_text = "Scramble queued: " + " ".join(alg)
                if event.key == pygame.K_BACKSPACE:
                    cube.reset()
                    move_queue.clear()
                    anim_active = False
                    solving = False
                    plan_pending = False
                    plan_turn = 0
                    plan_attempt = 0
                    run_start = None
                    run_end = None
                    ai_moves.clear()
                    state_window.clear()
                    forbidden_first_faces.clear()
                    diversify_level = 0
                    best_seen_score = None
                    last_progress_at = 0
                    last_bad_choice = None
                    mode = "NORMAL"
                    pending_replan = False
                    last_text = "Reset."
                if event.key == pygame.K_s:
                    if not cube.is_solved():
                        solving = True
                        plan_pending = False
                        plan_turn = 0
                        plan_attempt = 0
                        move_queue.clear()
                        ai_moves.clear()
                        state_window.clear()
                        state_window.append(facelets_URFDLB(cube))
                        forbidden_first_faces.clear()
                        diversify_level = 0
                        best_seen_score = mismatch_score(cube)
                        last_progress_at = 0
                        last_bad_choice = None
                        mode = "NORMAL"
                        pending_replan = False
                        run_start = time.time()
                        run_end = None
                        last_text = "Solving started."
                if event.key == pygame.K_x:
                    hard_stop("Stopped.")

        # Spin-down/up camera motion
        if mode == "SPINDOWN":
            mode_t += dt
            yaw += SPIN_RATE * dt
            if mode_t >= SPIN_DOWN_S:
                mode = "SPINUP"
                mode_t = 0.0
                last_text = "Spin-up: replanning"
        elif mode == "SPINUP":
            mode_t += dt
            yaw -= SPIN_RATE * dt * 0.6
            if mode_t >= SPIN_UP_S:
                mode = "NORMAL"
                mode_t = 0.0

        # Face-turn animation only in NORMAL mode
        if mode == "NORMAL":
            if not anim_active:
                start_next_animation()
            else:
                step = anim_speed * dt
                remaining = anim_target - anim_angle
                if abs(remaining) <= step:
                    anim_angle = anim_target
                    commit_animation()
                else:
                    anim_angle += step * (1 if remaining > 0 else -1)

        # Trigger replan after spin cycle ends
        if pending_replan and mode == "NORMAL" and (not anim_active) and (not plan_pending) and (not move_queue):
            pending_replan = False
            begin_planning()

        if solving:
            if cube.is_solved() and (not anim_active) and (not move_queue) and (mode == "NORMAL"):
                hard_stop(f"AI wins: solved in {len(ai_moves)} moves, {elapsed_s():.2f}s")
            elif (mode == "NORMAL") and (not anim_active) and (not move_queue) and (not plan_pending) and (not pending_replan):
                begin_planning()

        res = worker.poll()
        if res is not None:
            idx, meta, ok = res
            plan_pending = False
            if solving and (not cube.is_solved()):
                if not ok or (last_bad_choice is not None and idx == last_bad_choice):
                    if plan_attempt < 4:
                        request_planning_attempt()
                    else:
                        pick = 1
                        if last_bad_choice is not None and max_candidate_n >= 2:
                            pick = 2 if last_bad_choice == 1 else 1
                        idx = pick
                        ok = True
                        last_text = f"Auto-picked #{idx} after invalid outputs"
                if ok:
                    chosen = current_candidates[idx - 1]["plan"]
                    good_moves = []
                    for mv in chosen.split(" "):
                        if violates_repeat_rules(ai_moves + good_moves, mv):
                            break
                        good_moves.append(mv)

                    if not good_moves:
                        start_spin_replan("chosen plan violates repeat rules", avoid_face=first_face(chosen), avoid_choice=idx)
                    else:
                        for mv in good_moves:
                            enqueue_anim_from_move(mv)
                        last_text = f"Plan #{idx}: " + " ".join(good_moves)
                        last_bad_choice = None

        screen.fill(BG)
        header = big.render("CubesterAI — Right-drag camera | Scroll zoom | Space scramble | S solve | X stop", True, (235, 235, 235))
        screen.blit(header, (20, 16))

        highlight_face = anim_base if anim_active else None

        draw_faces = []
        for x in (-1, 0, 1):
            for y in (-1, 0, 1):
                for z in (-1, 0, 1):
                    if x == 0 and y == 0 and z == 0:
                        continue

                    faces = []
                    if y == 1: faces.append("U")
                    if y == -1: faces.append("D")
                    if x == 1: faces.append("R")
                    if x == -1: faces.append("L")
                    if z == 1: faces.append("F")
                    if z == -1: faces.append("B")

                    rotating = anim_active and cubie_in_layer(x, y, z, anim_layer)

                    for f in faces:
                        idx2 = sticker_index(f, x, y, z)
                        col_key = cube.state[f][idx2]
                        quad = quad_from_face(x, y, z, f, cubie_size, gap)

                        pts2 = []
                        zsum = 0.0
                        for p in quad:
                            pw = rot_axis(p, anim_axis, anim_angle) if rotating else p
                            pv = rot_x(rot_y(pw, yaw), pitch)
                            sx, sy, zz = project(pv, W, H, fov, zoom_dist)
                            pts2.append((sx, sy))
                            zsum += zz

                        depth = zsum / 4.0
                        col = COLOR_MAP[col_key]
                        if highlight_face == f:
                            col = (min(255, col[0] + 25), min(255, col[1] + 25), min(255, col[2] + 25))
                        draw_faces.append((depth, pts2, col))

        draw_faces.sort(key=lambda t: t[0], reverse=True)
        for _, pts2, col in draw_faces:
            pygame.draw.polygon(screen, col, pts2)
            pygame.draw.polygon(screen, EDGE_COLOR, pts2, 2)

        draw_button(screen, btn_scramble, "Scramble", big, btn_scramble.collidepoint((mx, my)))
        draw_button(screen, btn_reset, "Reset", big, btn_reset.collidepoint((mx, my)))
        draw_button(screen, btn_solve, "Solve (S)", big, btn_solve.collidepoint((mx, my)))
        draw_button(screen, btn_stop, "Stop (X)", big, btn_stop.collidepoint((mx, my)))

        solved = cube.is_solved() and (not anim_active) and (not move_queue)
        if solved:
            status_text = "SOLVED ✅"
            status_color = (120, 255, 140)
        else:
            status_text = "Solving..." if solving else ("Thinking..." if plan_pending else "Idle")
            if mode != "NORMAL":
                status_text = "Spinning..."
            status_color = (255, 200, 120)

        screen.blit(big.render(status_text, True, status_color), (930, 312))
        screen.blit(font.render(f"Agent: {agent_name}", True, (220, 220, 220)), (930, 345))
        screen.blit(font.render(f"Moves: {len(ai_moves)} / {max_ai_moves}", True, (220, 220, 220)), (930, 365))
        screen.blit(font.render(f"Time: {elapsed_s():.2f}s", True, (220, 220, 220)), (930, 385))
        screen.blit(font.render(f"Queue: {len(move_queue)}", True, (220, 220, 220)), (930, 405))

        draw_2d_net(screen, cube, 930, 435, sticker=18, gap=2, highlight_face=highlight_face)

        facelets = facelets_URFDLB(cube)
        screen.blit(font.render("Facelets (URFDLB):", True, (210, 210, 210)), (20, 668))
        screen.blit(font.render(facelets, True, (200, 200, 200)), (20, 690))
        last_moves_line = " ".join(ai_moves[-20:])
        screen.blit(font.render(("AI Moves: " + last_moves_line)[:140], True, (205, 205, 205)), (20, 714))
        if last_text:
            screen.blit(font.render(last_text[:140], True, (210, 210, 210)), (20, 736))

        pygame.display.flip()

    pygame.quit()
    sys.exit()


if __name__ == "__main__":
    main()

