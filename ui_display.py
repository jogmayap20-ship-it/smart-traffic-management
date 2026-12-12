# ui_display.py
import math
import random
import pygame

# --- Configurable Window & Layout Constants (Change anytime) ---
# Sized so the Windows title bar (minimize / maximize / close) stays clearly visible
WIDTH = 1120
HEIGHT = 660
FPS = 60

HEADER_HEIGHT = 40
PANEL_WIDTH = int(WIDTH * 0.32)
CANVAS_WIDTH = WIDTH - PANEL_WIDTH
CANVAS_HEIGHT = HEIGHT - HEADER_HEIGHT

CENTER_X = CANVAS_WIDTH // 2
CENTER_Y = HEADER_HEIGHT + (CANVAS_HEIGHT // 2)

LANES_PER_DIRECTION = 2
LANE_WIDTH = 32
ROAD_HALF_WIDTH = LANES_PER_DIRECTION * LANE_WIDTH  # 64 px per side -> 128 px total road width

# Benchmark constants from your Q-learning evaluation
BASELINE_WAIT_BENCHMARK = 485
AI_TRAINED_BENCHMARK = 99

# --- ITS Control Room Color Palette ---
BG_GROUND = (24, 28, 34)
CORNER_PLOT = (31, 39, 36)
CORNER_BORDER = (46, 58, 52)
TREE_CANOPY = (46, 112, 74)
TREE_HIGHLIGHT = (68, 142, 96)
CURB_COLOR = (82, 89, 100)
ROAD_ASPHALT = (44, 48, 56)
INTERSECTION_BOX = (55, 60, 70)
CROSSWALK_COLOR = (218, 222, 228)

HEADER_BG = (20, 23, 28)
PANEL_BG = (33, 37, 45)
CARD_BG = (42, 47, 57)
CARD_BORDER = (68, 75, 88)

LANE_DIVIDER = (205, 212, 222)
CENTER_LINE = (235, 192, 62)
STOP_LINE = (245, 248, 252)

LIGHT_HOUSING = (16, 18, 22)
LIGHT_RED = (225, 58, 58)
LIGHT_YELLOW = (240, 195, 45)
LIGHT_GREEN = (46, 204, 102)
LIGHT_OFF = (54, 59, 67)

CAM_BODY = (225, 230, 238)
CAM_LENS = (65, 185, 245)
CAM_CONE = (72, 165, 235)

TEXT_PRIMARY = (242, 245, 249)
TEXT_MUTED = (158, 168, 182)
ACCENT_BLUE = (72, 152, 235)
ACCENT_GREEN = (52, 195, 110)
ACCENT_AMBER = (235, 175, 52)

VEHICLE_COLORS = [
    (84, 172, 248),
    (245, 146, 66),
    (132, 216, 150),
    (218, 120, 226),
    (246, 210, 84),
    (238, 96, 112),
]


class Vehicle:
    """Represents a single vehicle moving along a lane toward and through the intersection."""

    def __init__(self, approach, lane_idx, speed=2.4):
        self.approach = approach  # 'N', 'S', 'E', 'W'
        self.lane_idx = lane_idx  # 0 .. LANES_PER_DIRECTION - 1
        self.base_speed = speed
        self.speed = speed
        self.waiting = False
        self.color = random.choice(VEHICLE_COLORS)

        left_edge = CENTER_X - ROAD_HALF_WIDTH
        right_edge = CENTER_X + ROAD_HALF_WIDTH
        top_edge = CENTER_Y - ROAD_HALF_WIDTH
        bottom_edge = CENTER_Y + ROAD_HALF_WIDTH

        lane_center_offset = (lane_idx + 0.5) * LANE_WIDTH

        self.length = 20
        self.width = 13

        if approach == "S":  # Spawns at top, travels South (downward)
            self.x = CENTER_X - lane_center_offset
            self.y = HEADER_HEIGHT - self.length / 2
            self.vx, self.vy = 0.0, 1.0
            self.stop_coord = top_edge - 8
        elif approach == "N":  # Spawns at bottom, travels North (upward)
            self.x = CENTER_X + lane_center_offset
            self.y = HEIGHT + self.length / 2
            self.vx, self.vy = 0.0, -1.0
            self.stop_coord = bottom_edge + 8
        elif approach == "E":  # Spawns at left, travels East (rightward)
            self.x = -self.length / 2
            self.y = CENTER_Y + lane_center_offset
            self.vx, self.vy = 1.0, 0.0
            self.stop_coord = left_edge - 8
        elif approach == "W":  # Spawns at right, travels West (leftward)
            self.x = CANVAS_WIDTH + self.length / 2
            self.y = CENTER_Y - lane_center_offset
            self.vx, self.vy = -1.0, 0.0
            self.stop_coord = right_edge + 8
        else:
            raise ValueError(f"Invalid approach: {approach}")

    def _front_pos(self):
        if self.approach == "S":
            return self.y + self.length / 2
        if self.approach == "N":
            return self.y - self.length / 2
        if self.approach == "E":
            return self.x + self.length / 2
        return self.x - self.length / 2

    def _distance_to_stop_line(self):
        front = self._front_pos()
        if self.approach == "S":
            return self.stop_coord - front
        if self.approach == "N":
            return front - self.stop_coord
        if self.approach == "E":
            return self.stop_coord - front
        return front - self.stop_coord

    def _gap_to_ahead(self, ahead_vehicle):
        if self.approach == "S":
            ahead_rear = ahead_vehicle.y - ahead_vehicle.length / 2
            return ahead_rear - self._front_pos()
        if self.approach == "N":
            ahead_rear = ahead_vehicle.y + ahead_vehicle.length / 2
            return self._front_pos() - ahead_rear
        if self.approach == "E":
            ahead_rear = ahead_vehicle.x - ahead_vehicle.length / 2
            return ahead_rear - self._front_pos()
        ahead_rear = ahead_vehicle.x + ahead_vehicle.length / 2
        return self._front_pos() - ahead_rear

    def update(self, signal_state, ahead_vehicle=None):
        """Advances or stops the vehicle based on signal state and spacing to lead vehicle."""
        min_gap = 7  # Tighter spacing so queues look naturally crowded
        dist_stop = self._distance_to_stop_line()

        must_stop_for_signal = False
        if dist_stop >= 0:
            if signal_state == "RED":
                must_stop_for_signal = True
            elif signal_state == "YELLOW" and dist_stop > 14:
                must_stop_for_signal = True

        blocked_by_ahead = False
        if ahead_vehicle is not None:
            gap = self._gap_to_ahead(ahead_vehicle)
            if gap <= min_gap:
                blocked_by_ahead = True

        if must_stop_for_signal or blocked_by_ahead:
            self.speed = 0.0
            self.waiting = dist_stop >= -4
        else:
            self.speed = self.base_speed
            self.waiting = False
            self.x += self.vx * self.speed
            self.y += self.vy * self.speed

    def is_offscreen(self):
        margin = 30
        return (
            self.x < -margin
            or self.x > CANVAS_WIDTH + margin
            or self.y < HEADER_HEIGHT - margin
            or self.y > HEIGHT + margin
        )

    def draw(self, surface):
        if self.approach in ("N", "S"):
            rect = pygame.Rect(
                int(self.x - self.width / 2),
                int(self.y - self.length / 2),
                self.width,
                self.length,
            )
        else:
            rect = pygame.Rect(
                int(self.x - self.length / 2),
                int(self.y - self.width / 2),
                self.length,
                self.width,
            )
        pygame.draw.rect(surface, self.color, rect, border_radius=3)
        pygame.draw.rect(surface, (18, 20, 24), rect, width=1, border_radius=3)


def draw_dashed_line(surface, color, start_pos, end_pos, width=2, dash_len=9, gap_len=7):
    x1, y1 = start_pos
    x2, y2 = end_pos
    dx, dy = x2 - x1, y2 - y1
    length = math.hypot(dx, dy)
    if length == 0:
        return
    ux, uy = dx / length, dy / length
    traveled = 0.0
    while traveled < length:
        seg_end = min(traveled + dash_len, length)
        p1 = (x1 + ux * traveled, y1 + uy * traveled)
        p2 = (x1 + ux * seg_end, y1 + uy * seg_end)
        pygame.draw.line(surface, color, p1, p2, width)
        traveled += dash_len + gap_len
def draw_corner_surroundings(surface, font, left_edge, right_edge, top_edge, bottom_edge):
    """Populates the 4 corner areas around the intersection with clean urban blocks & trees."""
    pad = 10
    corners = [
        ("NW", pygame.Rect(pad, HEADER_HEIGHT + pad, left_edge - pad * 2, top_edge - (HEADER_HEIGHT + pad * 2))),
        ("NE", pygame.Rect(right_edge + pad, HEADER_HEIGHT + pad, CANVAS_WIDTH - right_edge - pad * 2, top_edge - (HEADER_HEIGHT + pad * 2))),
        ("SW", pygame.Rect(pad, bottom_edge + pad, left_edge - pad * 2, HEIGHT - bottom_edge - pad * 2)),
        ("SE", pygame.Rect(right_edge + pad, bottom_edge + pad, CANVAS_WIDTH - right_edge - pad * 2, HEIGHT - bottom_edge - pad * 2)),
    ]

    for label, rect in corners:
        if rect.width < 50 or rect.height < 50:
            continue
        pygame.draw.rect(surface, CORNER_PLOT, rect, border_radius=8)
        pygame.draw.rect(surface, CORNER_BORDER, rect, width=1, border_radius=8)
        surface.blit(font.render(f"ZONE-{label}", True, TEXT_MUTED), (rect.x + 10, rect.y + 8))

        # Subtle landscaped trees with soft shadow & highlight
        spots = [
            (rect.x + int(rect.width * 0.35), rect.y + int(rect.height * 0.58), 11),
            (rect.x + int(rect.width * 0.68), rect.y + int(rect.height * 0.64), 9),
        ]
        for tx, ty, r in spots:
            if rect.inflate(-16, -16).collidepoint(tx, ty):
                pygame.draw.circle(surface, (16, 20, 24), (tx + 2, ty + 3), r)
                pygame.draw.circle(surface, TREE_CANOPY, (tx, ty), r)
                pygame.draw.circle(surface, TREE_HIGHLIGHT, (tx - 2, ty - 2), max(3, r // 2))
                pygame.draw.circle(surface, (24, 58, 38), (tx, ty), r, width=1)

def draw_cameras(surface, font, show_cones, left_edge, right_edge, top_edge, bottom_edge):
    """Draws 4 intersection traffic cameras with clear spacing and optional FOV cones."""
    cam_specs = [
        ("CAM-N", (left_edge - 18, top_edge - 18), (CENTER_X, CENTER_Y - 12), (-36, -18)),
        ("CAM-S", (right_edge + 18, bottom_edge + 18), (CENTER_X, CENTER_Y + 12), (-36, 10)),
        ("CAM-E", (left_edge - 18, bottom_edge + 18), (CENTER_X - 12, CENTER_Y), (-36, 10)),
        ("CAM-W", (right_edge + 18, top_edge - 18), (CENTER_X + 12, CENTER_Y), (-36, -18)),
    ]

    if show_cones:
        cone_surf = pygame.Surface((CANVAS_WIDTH, CANVAS_HEIGHT), pygame.SRCALPHA)
        for _, (cx, cy), (tx, ty), _ in cam_specs:
            angle = math.atan2(ty - cy, tx - cx)
            spread = 0.34
            reach = 64
            p1 = (cx, cy - HEADER_HEIGHT)
            p2 = (
                cx + math.cos(angle - spread) * reach,
                cy - HEADER_HEIGHT + math.sin(angle - spread) * reach,
            )
            p3 = (
                cx + math.cos(angle + spread) * reach,
                cy - HEADER_HEIGHT + math.sin(angle + spread) * reach,
            )
            pygame.draw.polygon(cone_surf, (*CAM_CONE, 24), [p1, p2, p3])
        surface.blit(cone_surf, (0, HEADER_HEIGHT))

    for cam_id, (cx, cy), _, (lx_off, ly_off) in cam_specs:
        pygame.draw.circle(surface, (15, 18, 22), (cx, cy), 7)
        pygame.draw.circle(surface, CAM_BODY, (cx, cy), 5)
        pygame.draw.circle(surface, CAM_LENS, (cx, cy), 2)

        label_surf = font.render(cam_id, True, TEXT_PRIMARY)
        badge_rect = pygame.Rect(cx + lx_off, cy + ly_off, label_surf.get_width() + 8, label_surf.get_height() + 4)
        pygame.draw.rect(surface, HEADER_BG, badge_rect, border_radius=4)
        pygame.draw.rect(surface, CARD_BORDER, badge_rect, width=1, border_radius=4)
        surface.blit(label_surf, (badge_rect.x + 4, badge_rect.y + 2))

def draw_crosswalks(surface, left_edge, right_edge, top_edge, bottom_edge):
    stripe_w = 5
    stripe_gap = 6
    cw_depth = 14

    x = left_edge + 5
    while x + stripe_w < right_edge - 4:
        pygame.draw.rect(surface, CROSSWALK_COLOR, (x, top_edge - cw_depth - 4, stripe_w, cw_depth))
        pygame.draw.rect(surface, CROSSWALK_COLOR, (x, bottom_edge + 4, stripe_w, cw_depth))
        x += stripe_w + stripe_gap

    y = top_edge + 5
    while y + stripe_w < bottom_edge - 4:
        pygame.draw.rect(surface, CROSSWALK_COLOR, (left_edge - cw_depth - 4, y, cw_depth, stripe_w))
        pygame.draw.rect(surface, CROSSWALK_COLOR, (right_edge + 4, y, cw_depth, stripe_w))
        y += stripe_w + stripe_gap


def draw_signal_housing(surface, top_left, active_state="RED", orientation="vertical"):
    color_map = {
        "RED": LIGHT_RED,
        "YELLOW": LIGHT_YELLOW,
        "GREEN": LIGHT_GREEN,
    }
    lit_color = color_map.get(active_state, LIGHT_RED)

    if orientation == "vertical":
        box_w, box_h = 20, 54
        housing_rect = pygame.Rect(top_left[0], top_left[1], box_w, box_h)
        pygame.draw.rect(surface, LIGHT_HOUSING, housing_rect, border_radius=5)
        pygame.draw.rect(surface, CARD_BORDER, housing_rect, width=1, border_radius=5)
        lamp_specs = [
            ("RED", (housing_rect.centerx, housing_rect.top + 11)),
            ("YELLOW", (housing_rect.centerx, housing_rect.centery)),
            ("GREEN", (housing_rect.centerx, housing_rect.bottom - 11)),
        ]
    else:
        box_w, box_h = 54, 20
        housing_rect = pygame.Rect(top_left[0], top_left[1], box_w, box_h)
        pygame.draw.rect(surface, LIGHT_HOUSING, housing_rect, border_radius=5)
        pygame.draw.rect(surface, CARD_BORDER, housing_rect, width=1, border_radius=5)
        lamp_specs = [
            ("RED", (housing_rect.left + 11, housing_rect.centery)),
            ("YELLOW", (housing_rect.centerx, housing_rect.centery)),
            ("GREEN", (housing_rect.right - 11, housing_rect.centery)),
        ]

    for state_name, (cx, cy) in lamp_specs:
        col = lit_color if active_state == state_name else LIGHT_OFF
        pygame.draw.circle(surface, col, (int(cx), int(cy)), 4)


def draw_header_and_cards(surface, fonts, state_info):
    title_font, body_font, small_font = fonts

    # Top ITS Header Strip
    pygame.draw.rect(surface, HEADER_BG, (0, 0, WIDTH, HEADER_HEIGHT))
    pygame.draw.line(surface, CARD_BORDER, (0, HEADER_HEIGHT), (WIDTH, HEADER_HEIGHT), 2)
    surface.blit(title_font.render("ITS CONTROL ROOM  |  JCT-04 SIGNAL SIMULATOR", True, TEXT_PRIMARY), (14, 11))
    mode_label = f"{'PAUSED' if state_info['paused'] else 'LIVE'} | {state_info['phase']} ({state_info['signal']})"
    surface.blit(small_font.render(mode_label, True, ACCENT_GREEN if not state_info["paused"] else ACCENT_AMBER), (CANVAS_WIDTH + 14, 12))

    # Right Control & Telemetry Panel
    panel_x = CANVAS_WIDTH + 14
    card_w = PANEL_WIDTH - 28

    # Card 1: Simulation Controls
    ctrl_card = pygame.Rect(panel_x, HEADER_HEIGHT + 12, card_w, 152)
    pygame.draw.rect(surface, CARD_BG, ctrl_card, border_radius=8)
    pygame.draw.rect(surface, CARD_BORDER, ctrl_card, width=1, border_radius=8)
    surface.blit(body_font.render("SIMULATION CONTROLS", True, TEXT_PRIMARY), (panel_x + 12, ctrl_card.y + 10))

    start_pause_btn = pygame.Rect(panel_x + 12, ctrl_card.y + 34, (card_w - 32) // 2, 30)
    reset_btn = pygame.Rect(start_pause_btn.right + 8, ctrl_card.y + 34, (card_w - 32) // 2, 30)
    btn_col = ACCENT_GREEN if state_info["paused"] else ACCENT_AMBER
    btn_txt = "RESUME" if state_info["paused"] else "PAUSE"
    pygame.draw.rect(surface, btn_col, start_pause_btn, border_radius=5)
    pygame.draw.rect(surface, TEXT_PRIMARY, reset_btn, width=1, border_radius=5)
    surface.blit(small_font.render(btn_txt, True, HEADER_BG), (start_pause_btn.x + 26, start_pause_btn.y + 8))
    surface.blit(small_font.render("RESET", True, TEXT_PRIMARY), (reset_btn.x + 34, reset_btn.y + 8))

    density = state_info["spawn_density"]
    surface.blit(small_font.render(f"Traffic Density: {density:.1f}x  [C: Cams | T: Phase]", True, TEXT_PRIMARY), (panel_x + 12, ctrl_card.y + 76))
    slider_track = pygame.Rect(panel_x + 12, ctrl_card.y + 104, card_w - 24, 8)
    pygame.draw.rect(surface, PANEL_BG, slider_track, border_radius=4)
    ratio = max(0.0, min(1.0, (density - 0.5) / 3.5))
    knob_x = int(slider_track.x + ratio * slider_track.width)
    pygame.draw.rect(surface, ACCENT_BLUE, (slider_track.x, slider_track.y, knob_x - slider_track.x, slider_track.height), border_radius=4)
    pygame.draw.circle(surface, TEXT_PRIMARY, (knob_x, slider_track.centery), 6)

    # Card 2: Live Queue & Signal Telemetry
    telem_card = pygame.Rect(panel_x, ctrl_card.bottom + 12, card_w, 162)
    pygame.draw.rect(surface, CARD_BG, telem_card, border_radius=8)
    pygame.draw.rect(surface, CARD_BORDER, telem_card, width=1, border_radius=8)
    surface.blit(body_font.render("LIVE TELEMETRY & QUEUES", True, TEXT_PRIMARY), (panel_x + 12, telem_card.y + 10))

    q = state_info["queues"]
    ns_q = q["N"] + q["S"]
    ew_q = q["E"] + q["W"]
    surface.blit(small_font.render(f"NS Queue: {ns_q:2d} (N:{q['N']} S:{q['S']})", True, TEXT_PRIMARY), (panel_x + 12, telem_card.y + 36))
    surface.blit(small_font.render(f"EW Queue: {ew_q:2d} (E:{q['E']} W:{q['W']})", True, TEXT_PRIMARY), (panel_x + 12, telem_card.y + 58))

    # Mini queue bar indicator
    bar_w = card_w - 24
    pygame.draw.rect(surface, PANEL_BG, (panel_x + 12, telem_card.y + 82, bar_w, 8), border_radius=4)
    fill_ratio = min(1.0, (ns_q + ew_q) / 24.0)
    bar_col = ACCENT_GREEN if fill_ratio < 0.4 else (ACCENT_AMBER if fill_ratio < 0.75 else LIGHT_RED)
    pygame.draw.rect(surface, bar_col, (panel_x + 12, telem_card.y + 82, int(bar_w * fill_ratio), 8), border_radius=4)

    surface.blit(small_font.render(f"Waiting: {ns_q + ew_q:2d}  |  Step: {state_info['step']}", True, ACCENT_BLUE), (panel_x + 12, telem_card.y + 100))
    surface.blit(small_font.render(f"Live Wait Score: {state_info['live_wait']}", True, TEXT_MUTED), (panel_x + 12, telem_card.y + 124))

    # Card 3: AI vs. Baseline Benchmark Card
    bench_card = pygame.Rect(panel_x, telem_card.bottom + 12, card_w, 142)
    pygame.draw.rect(surface, CARD_BG, bench_card, border_radius=8)
    pygame.draw.rect(surface, CARD_BORDER, bench_card, width=1, border_radius=8)
    surface.blit(body_font.render("AI VS. BASELINE BENCHMARK", True, TEXT_PRIMARY), (panel_x + 12, bench_card.y + 10))
    surface.blit(small_font.render(f"Baseline Wait : {BASELINE_WAIT_BENCHMARK}", True, LIGHT_RED), (panel_x + 12, bench_card.y + 38))
    surface.blit(small_font.render(f"Q-Learn Target: {AI_TRAINED_BENCHMARK}", True, ACCENT_GREEN), (panel_x + 12, bench_card.y + 60))
    surface.blit(small_font.render(f"Live Cumul.   : {state_info['live_wait']}", True, TEXT_PRIMARY), (panel_x + 12, bench_card.y + 82))
    surface.blit(small_font.render("Hook: metrics_logger.py", True, TEXT_MUTED), (panel_x + 12, bench_card.y + 108))

    return start_pause_btn, reset_btn, slider_track


def draw_intersection_scene(surface, fonts, signal_states, show_cones):
    _, _, small_font = fonts
    left_edge = CENTER_X - ROAD_HALF_WIDTH
    right_edge = CENTER_X + ROAD_HALF_WIDTH
    top_edge = CENTER_Y - ROAD_HALF_WIDTH
    bottom_edge = CENTER_Y + ROAD_HALF_WIDTH

    # Ground, corner plots, and curbs
    pygame.draw.rect(surface, BG_GROUND, (0, HEADER_HEIGHT, CANVAS_WIDTH, CANVAS_HEIGHT))
    draw_corner_surroundings(surface, small_font, left_edge, right_edge, top_edge, bottom_edge)

    curb_pad = 4
    pygame.draw.rect(surface, CURB_COLOR, (left_edge - curb_pad, HEADER_HEIGHT, ROAD_HALF_WIDTH * 2 + curb_pad * 2, CANVAS_HEIGHT))
    pygame.draw.rect(surface, CURB_COLOR, (0, top_edge - curb_pad, CANVAS_WIDTH, ROAD_HALF_WIDTH * 2 + curb_pad * 2))

    # Multi-lane NS and EW roads
    pygame.draw.rect(surface, ROAD_ASPHALT, (left_edge, HEADER_HEIGHT, ROAD_HALF_WIDTH * 2, CANVAS_HEIGHT))
    pygame.draw.rect(surface, ROAD_ASPHALT, (0, top_edge, CANVAS_WIDTH, ROAD_HALF_WIDTH * 2))

    # Center intersection box
    inter_rect = pygame.Rect(left_edge, top_edge, ROAD_HALF_WIDTH * 2, ROAD_HALF_WIDTH * 2)
    pygame.draw.rect(surface, INTERSECTION_BOX, inter_rect)
    pygame.draw.rect(surface, LANE_DIVIDER, inter_rect, width=2)

    # Crosswalks
    draw_crosswalks(surface, left_edge, right_edge, top_edge, bottom_edge)

    # Solid yellow opposing-flow center lines
    pygame.draw.line(surface, CENTER_LINE, (CENTER_X, HEADER_HEIGHT), (CENTER_X, top_edge - 20), 2)
    pygame.draw.line(surface, CENTER_LINE, (CENTER_X, bottom_edge + 20), (CENTER_X, HEIGHT), 2)
    pygame.draw.line(surface, CENTER_LINE, (0, CENTER_Y), (left_edge - 20, CENTER_Y), 2)
    pygame.draw.line(surface, CENTER_LINE, (right_edge + 20, CENTER_Y), (CANVAS_WIDTH, CENTER_Y), 2)

    # Dashed lane dividers
    for lane_idx in range(1, LANES_PER_DIRECTION):
        offset = lane_idx * LANE_WIDTH
        draw_dashed_line(surface, LANE_DIVIDER, (CENTER_X - offset, HEADER_HEIGHT), (CENTER_X - offset, top_edge - 20))
        draw_dashed_line(surface, LANE_DIVIDER, (CENTER_X + offset, HEADER_HEIGHT), (CENTER_X + offset, top_edge - 20))
        draw_dashed_line(surface, LANE_DIVIDER, (CENTER_X - offset, bottom_edge + 20), (CENTER_X - offset, HEIGHT))
        draw_dashed_line(surface, LANE_DIVIDER, (CENTER_X + offset, bottom_edge + 20), (CENTER_X + offset, HEIGHT))

        draw_dashed_line(surface, LANE_DIVIDER, (0, CENTER_Y - offset), (left_edge - 20, CENTER_Y - offset))
        draw_dashed_line(surface, LANE_DIVIDER, (0, CENTER_Y + offset), (left_edge - 20, CENTER_Y + offset))
        draw_dashed_line(surface, LANE_DIVIDER, (right_edge + 20, CENTER_Y - offset), (CANVAS_WIDTH, CENTER_Y - offset))
        draw_dashed_line(surface, LANE_DIVIDER, (right_edge + 20, CENTER_Y + offset), (CANVAS_WIDTH, CENTER_Y + offset))

    # Stop lines before intersection
    stop_offset = 4
    pygame.draw.line(surface, STOP_LINE, (left_edge, top_edge - stop_offset), (CENTER_X, top_edge - stop_offset), 3)
    pygame.draw.line(surface, STOP_LINE, (CENTER_X, bottom_edge + stop_offset), (right_edge, bottom_edge + stop_offset), 3)
    pygame.draw.line(surface, STOP_LINE, (left_edge - stop_offset, CENTER_Y), (left_edge - stop_offset, bottom_edge), 3)
    pygame.draw.line(surface, STOP_LINE, (right_edge + stop_offset, top_edge), (right_edge + stop_offset, CENTER_Y), 3)

    # Signal housings at each approach (N, S, E, W)
    draw_signal_housing(surface, (left_edge - 26, top_edge - 60), signal_states["N"], orientation="vertical")
    draw_signal_housing(surface, (right_edge + 6, bottom_edge + 6), signal_states["S"], orientation="vertical")
    draw_signal_housing(surface, (left_edge - 62, bottom_edge + 6), signal_states["E"], orientation="horizontal")
    draw_signal_housing(surface, (right_edge + 6, top_edge - 26), signal_states["W"], orientation="horizontal")

    # Traffic cameras & optional FOV cones
    draw_cameras(surface, small_font, show_cones, left_edge, right_edge, top_edge, bottom_edge)


def compute_queues(vehicles):
    queues = {"N": 0, "S": 0, "E": 0, "W": 0}
    for v in vehicles:
        if v.waiting:
            queues[v.approach] += 1
    return queues
def should_switch_phase(active_phase, elapsed_in_phase, min_green, queues):
    if elapsed_in_phase < min_green:
        return False

    if active_phase == "EW":
        active_q = queues.get("E", 0) + queues.get("W", 0)
        waiting_q = queues.get("N", 0) + queues.get("S", 0)
    else:
        active_q = queues.get("N", 0) + queues.get("S", 0)
        waiting_q = queues.get("E", 0) + queues.get("W", 0)

    return active_q == 0 and waiting_q > 0
def main():
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("Smart Traffic Intersection Simulator - ITS Control Room")
    clock = pygame.time.Clock()

    fonts = (
        pygame.font.SysFont("consolas", 14, bold=True),
        pygame.font.SysFont("consolas", 13, bold=True),
        pygame.font.SysFont("consolas", 12),
    )

    def reset_sim():
        return {
            "vehicles": [],
            "phase": "NS",          # 'NS' or 'EW'
            "signal": "GREEN",      # 'GREEN', 'YELLOW', or 'RED'
            "phase_elapsed": 0.0,
            "green_duration": 6.0,
            "yellow_duration": 2.0,
            "spawn_timers": {"N": 0.0, "S": 0.0, "E": 0.0, "W": 0.0},
            "spawn_density": 1.8,   # Higher default density for crowded traffic
            "show_cones": True,
            "paused": False,
            "dragging_slider": False,
            "step": 0,
            "step_accum": 0.0,
            "live_wait": 0,
        }

    sim = reset_sim()
    approaches = ["N", "S", "E", "W"]

    running = True
    while running:
        dt = clock.tick(FPS) / 1000.0

        signal_states = {}
        for app in approaches:
            if sim["phase"] == "NS":
                signal_states[app] = sim["signal"] if app in ("N", "S") else "RED"
            else:
                signal_states[app] = sim["signal"] if app in ("E", "W") else "RED"

        queues = compute_queues(sim["vehicles"])
        state_info = {
            "paused": sim["paused"],
            "phase": sim["phase"],
            "signal": sim["signal"],
            "queues": queues,
            "step": sim["step"],
            "live_wait": sim["live_wait"],
            "spawn_density": sim["spawn_density"],
        }

        pygame.draw.rect(screen, PANEL_BG, (CANVAS_WIDTH, HEADER_HEIGHT, PANEL_WIDTH, CANVAS_HEIGHT))
        draw_intersection_scene(screen, fonts, signal_states, sim["show_cones"])
        start_pause_btn, reset_btn, slider_track = draw_header_and_cards(screen, fonts, state_info)

        # Clip vehicle rendering strictly to the intersection canvas so cars don't cross into the panel
        prev_clip = screen.get_clip()
        screen.set_clip(pygame.Rect(0, HEADER_HEIGHT, CANVAS_WIDTH, CANVAS_HEIGHT))
        for v in sim["vehicles"]:
            v.draw(screen)
        screen.set_clip(prev_clip)

        pygame.display.flip()

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_SPACE:
                    sim["paused"] = not sim["paused"]
                elif event.key == pygame.K_r:
                    sim = reset_sim()
                elif event.key == pygame.K_c:
                    sim["show_cones"] = not sim["show_cones"]
                elif event.key == pygame.K_t:
                    if sim["signal"] == "GREEN":
                        sim["signal"] = "YELLOW"
                        sim["phase_elapsed"] = 0.0
                    else:
                        sim["phase"] = "EW" if sim["phase"] == "NS" else "NS"
                        sim["signal"] = "GREEN"
                        sim["phase_elapsed"] = 0.0
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                pos = event.pos
                if start_pause_btn.collidepoint(pos):
                    sim["paused"] = not sim["paused"]
                elif reset_btn.collidepoint(pos):
                    sim = reset_sim()
                elif slider_track.inflate(0, 18).collidepoint(pos):
                    sim["dragging_slider"] = True
                    ratio = max(0.0, min(1.0, (pos[0] - slider_track.x) / slider_track.width))
                    sim["spawn_density"] = round(0.5 + ratio * 3.5, 1)
            elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                sim["dragging_slider"] = False
            elif event.type == pygame.MOUSEMOTION and sim["dragging_slider"]:
                ratio = max(0.0, min(1.0, (event.pos[0] - slider_track.x) / slider_track.width))
                sim["spawn_density"] = round(0.5 + ratio * 3.5, 1)

        if sim["paused"]:
            continue

        sim["phase_elapsed"] += dt
        cur_queues = compute_queues(sim["vehicles"])
        empty_early_exit = (
            sim["signal"] == "GREEN"
            and should_switch_phase(
                sim["phase"],
                sim["phase_elapsed"],
                min_green=3.0,
                queues=cur_queues,
            )
        )
        if (
            sim["signal"] == "GREEN" and sim["phase_elapsed"] >= sim["green_duration"]
        ) or empty_early_exit:
            sim["signal"] = "YELLOW"
            sim["phase_elapsed"] = 0.0
        elif sim["signal"] == "YELLOW" and sim["phase_elapsed"] >= sim["yellow_duration"]:
            sim["phase"] = "EW" if sim["phase"] == "NS" else "NS"
            sim["signal"] = "GREEN"
            sim["phase_elapsed"] = 0.0

        for app in approaches:
            if sim["phase"] == "NS":
                signal_states[app] = sim["signal"] if app in ("N", "S") else "RED"
            else:
                signal_states[app] = sim["signal"] if app in ("E", "W") else "RED"

        base_spawn_interval = 1.15
        effective_interval = max(0.22, base_spawn_interval / sim["spawn_density"])
        for app in approaches:
            sim["spawn_timers"][app] += dt
            if sim["spawn_timers"][app] >= effective_interval:
                sim["spawn_timers"][app] = 0.0
                lane_idx = random.randrange(LANES_PER_DIRECTION)
                too_close = False
                for other in sim["vehicles"]:
                    if other.approach == app and other.lane_idx == lane_idx:
                        if app == "S" and other.y < HEADER_HEIGHT + 28:
                            too_close = True
                        elif app == "N" and other.y > HEIGHT - 28:
                            too_close = True
                        elif app == "E" and other.x < 28:
                            too_close = True
                        elif app == "W" and other.x > CANVAS_WIDTH - 28:
                            too_close = True
                if not too_close:
                    sim["vehicles"].append(Vehicle(app, lane_idx, speed=2.4))

        updated_vehicles = []
        for app in approaches:
            for lane_idx in range(LANES_PER_DIRECTION):
                lane_cars = [v for v in sim["vehicles"] if v.approach == app and v.lane_idx == lane_idx]
                if app == "S":
                    lane_cars.sort(key=lambda c: c.y, reverse=True)
                elif app == "N":
                    lane_cars.sort(key=lambda c: c.y, reverse=False)
                elif app == "E":
                    lane_cars.sort(key=lambda c: c.x, reverse=True)
                elif app == "W":
                    lane_cars.sort(key=lambda c: c.x, reverse=False)

                for idx, car in enumerate(lane_cars):
                    ahead = lane_cars[idx - 1] if idx > 0 else None
                    car.update(signal_states[app], ahead_vehicle=ahead)
                    if not car.is_offscreen():
                        updated_vehicles.append(car)

        sim["vehicles"] = updated_vehicles

        sim["step_accum"] += dt
        if sim["step_accum"] >= 1.0:
            sim["step_accum"] -= 1.0
            sim["step"] += 1
            cur_q = compute_queues(sim["vehicles"])
            sim["live_wait"] += sum(cur_q.values())

    pygame.quit()


if __name__ == "__main__":
    main()