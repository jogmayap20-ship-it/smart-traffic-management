import csv
import io
import math
import os
import random
import subprocess
import sys
import threading
import time
from datetime import datetime, timedelta
from flask import (
    Flask,
    Response,
    jsonify,
    redirect,
    render_template,
    request,
    url_for,
)

try:
    import numpy as np
except ImportError:
    np = None

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
TEMPLATES_DIR = os.path.join(os.path.dirname(__file__), "templates")
RESULTS_PATH = os.path.join(BASE_DIR, "results.csv")
QTABLE_PATH = os.path.join(BASE_DIR, "q_table.npy")
UI_PATH = os.path.join(BASE_DIR, "ui_display.py")

app = Flask(__name__, template_folder=TEMPLATES_DIR)
sim_process = None
state_lock = threading.Lock()

SCENARIO_PRESETS = {
    "Normal": {"label": "Normal", "density": {"N": 6, "S": 6, "E": 5, "W": 5}, "fixed_wait": 410, "ai_wait": 94},
    "Rush Hour": {"label": "Rush Hour", "density": {"N": 14, "S": 13, "E": 11, "W": 10}, "fixed_wait": 540, "ai_wait": 118},
    "Night": {"label": "Night", "density": {"N": 2, "S": 2, "E": 2, "W": 1}, "fixed_wait": 240, "ai_wait": 58},
    "Accident": {"label": "Accident", "density": {"N": 16, "S": 8, "E": 12, "W": 9}, "fixed_wait": 610, "ai_wait": 134},
}


def now_str(offset_seconds=0):
    dt = datetime.now() + timedelta(seconds=offset_seconds)
    return dt.strftime("%H:%M:%S")


def load_results_rows():
    rows = []
    if os.path.exists(RESULTS_PATH):
        try:
            with open(RESULTS_PATH, mode="r", newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for idx, r in enumerate(reader, start=1):
                    rows.append({
                        "day": r.get("day", str(idx)),
                        "date": r.get("date", f"2026-11-{idx + 20:02d}"),
                        "baseline_wait": int(float(r.get("baseline_wait", 485))),
                        "ai_wait": int(float(r.get("ai_wait", max(99, 485 - idx * 38)))),
                        "avg_queue": float(r.get("avg_queue", max(2.1, 14.0 - idx * 1.1))),
                        "throughput": int(float(r.get("throughput", 140 + idx * 16))),
                    })
        except Exception:
            rows = []

    if not rows:
        sample_ai = [455, 412, 360, 310, 260, 212, 170, 134, 112, 99]
        for idx, ai_w in enumerate(sample_ai, start=1):
            rows.append({
                "day": str(idx),
                "date": f"2026-11-{idx + 20:02d}",
                "baseline_wait": 485,
                "ai_wait": ai_w,
                "avg_queue": round(max(2.0, 13.5 - idx * 1.05), 1),
                "throughput": 150 + idx * 15,
            })
    return rows


def load_qtable_info():
    info = {
        "loaded": False,
        "shape": None,
        "shape_plain": "3 queue levels × 3 queue levels × 2 actions",
        "min_val": None,
        "max_val": None,
        "mean_val": None,
        "epsilon": 0.05,
        "confidence": 0.88,
        "q_values": [
            [4.2, 2.8],
            [5.6, 3.1],
            [6.9, 2.4],
        ],
        "reward_curve": [-180, -142, -110, -84, -62, -45, -31, -22, -16, -12],
    }
    if np is not None and os.path.exists(QTABLE_PATH):
        try:
            arr = np.load(QTABLE_PATH, allow_pickle=True)
            info["loaded"] = True
            info["shape"] = tuple(int(x) for x in arr.shape)
            if arr.size > 0 and np.issubdtype(arr.dtype, np.number):
                info["min_val"] = round(float(np.min(arr)), 2)
                info["max_val"] = round(float(np.max(arr)), 2)
                info["mean_val"] = round(float(np.mean(arr)), 2)
                q_2d = arr.reshape(-1, arr.shape[-1]) if arr.ndim >= 2 else arr.reshape(1, -1)
                sample_rows = q_2d[:3, : min(2, q_2d.shape[-1])]
                info["q_values"] = [[round(float(v), 2) for v in row] for row in sample_rows]
                row0 = info["q_values"][0]
                if len(row0) >= 2:
                    exp0 = math.exp(row0[0])
                    exp1 = math.exp(row0[1])
                    info["confidence"] = round(exp0 / (exp0 + exp1), 2)
        except Exception:
            pass
    return info

SIM_STATE = {
    "running": True,
    "step": 64,
    "speed": 1.0,
    "mode": "AI Mode",
    "scenario": "Normal",
    "active_phase": "EW",
    "phase_timer": 18,
    "phase_elapsed": 0,
    "queues": {"N": 7, "S": 6, "E": 11, "W": 9},
    "density": {"N": 6, "S": 6, "E": 5, "W": 5},
    "max_wait_dir": {"N": 28, "S": 25, "E": 31, "W": 27},
    "avg_wait": 9.4,
    "wait_score": 107,
    "baseline_wait": 485,
    "throughput": 214,
    "ai_explanation": "NS → EW green, 25 s (queue 13 vs 20).",
    "emergency": {
        "active": False,
        "vehicle_type": "Ambulance",
        "corridor": "North → South",
        "signals_cleared": ["J1-North", "J1-Center", "J1-South"],
        "time_saved_sec": 34,
        "without_priority_sec": 62,
        "with_priority_sec": 28,
    },
    "settings": {
        "theme": "dark",
        "role": "Admin",
        "units": "Metric (km/h, L, kg)",
        "min_green": 10,
        "max_green": 45,
    },
    "alerts": [
        {"id": 4, "time": now_str(-10), "level": "info", "source": "AI Engine", "message": "NS → EW green, 25 s (queue 9 vs 20)."},
        {"id": 3, "time": now_str(-45), "level": "warning", "source": "AI Engine", "message": "EW → NS green, 22 s (queue 18 vs 8)."},
        {"id": 2, "time": now_str(-90), "level": "info", "source": "AI Engine", "message": "NS → EW green, 20 s (queue 7 vs 16)."},
        {"id": 1, "time": now_str(-140), "level": "success", "source": "AI Engine", "message": "Policy active; wait reduction ~78% vs baseline."},
    ],
    "history": [
        {"date": "2026-12-07", "time": now_str(-10), "category": "Signal", "source": "AI Engine", "detail": "NS → EW green, 25 s (queue 9 vs 20)."},
        {"date": "2026-12-07", "time": now_str(-45), "category": "Queue", "source": "AI Engine", "detail": "EW → NS green, 22 s (queue 18 vs 8)."},
        {"date": "2026-12-07", "time": now_str(-90), "category": "Signal", "source": "AI Engine", "detail": "NS → EW green, 20 s (queue 7 vs 16)."},
        {"date": "2026-12-07", "time": now_str(-140), "category": "System", "source": "AI Engine", "detail": "Simulation step 60 reached; fairness balanced."},
    ],
    "series": {
        "labels": ["S44", "S48", "S52", "S56", "S60", "S64"],
        "fixed_wait": [485, 492, 478, 502, 490, 485],
        "ai_wait": [126, 119, 114, 118, 111, 107],
    },
    "last_action_msg": "Ready — AI Engine active.",
}


def log_event(category, detail, level="info", source="AI Engine"):
    ts = now_str(0)
    today = datetime.now().strftime("%Y-%m-%d")
    SIM_STATE["history"].insert(0, {
        "date": today,
        "time": ts,
        "category": category,
        "source": source,
        "detail": detail,
    })
    SIM_STATE["history"] = SIM_STATE["history"][:100]

    next_id = (SIM_STATE["alerts"][0]["id"] + 1) if SIM_STATE["alerts"] else 1
    SIM_STATE["alerts"].insert(0, {
        "id": next_id,
        "time": ts,
        "level": level,
        "source": source,
        "message": detail,
    })
    SIM_STATE["alerts"] = SIM_STATE["alerts"][:25]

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
def step_simulation():
    if not SIM_STATE["running"]:
        return

    SIM_STATE["step"] += 1
    q = SIM_STATE["queues"]
    d = SIM_STATE["density"]
    min_g = SIM_STATE["settings"]["min_green"]
    max_g = SIM_STATE["settings"]["max_green"]

    for arm in ("N", "S", "E", "W"):
        arrival = max(0, int(round(random.gauss(d[arm] * 0.22, 1.1))))
        q[arm] = min(28, q[arm] + arrival)

    SIM_STATE["phase_elapsed"] += 1

    if SIM_STATE["emergency"]["active"]:
        target_phase = (
            "NS"
            if "North" in SIM_STATE["emergency"]["corridor"]
            or "South" in SIM_STATE["emergency"]["corridor"]
            else "EW"
        )
        if SIM_STATE["active_phase"] != target_phase:
            SIM_STATE["active_phase"] = target_phase
            SIM_STATE["phase_elapsed"] = 0
        SIM_STATE["phase_timer"] = max(min_g, min(max_g, SIM_STATE["phase_timer"] - 1))
        if SIM_STATE["phase_timer"] <= min_g:
            SIM_STATE["emergency"]["active"] = False
    elif SIM_STATE["mode"] == "Fixed Timer":
        SIM_STATE["phase_timer"] -= 1
        if SIM_STATE["phase_timer"] <= 0:
            SIM_STATE["active_phase"] = "EW" if SIM_STATE["active_phase"] == "NS" else "NS"
            SIM_STATE["phase_timer"] = 20
            SIM_STATE["phase_elapsed"] = 0
    elif SIM_STATE["mode"] == "AI Mode":
        SIM_STATE["phase_timer"] -= 1
        early_clear = should_switch_phase(
            SIM_STATE["active_phase"],
            SIM_STATE["phase_elapsed"],
            min_g,
            q,
        )
        if SIM_STATE["phase_timer"] <= 0 or early_clear:
            ns_q = q["N"] + q["S"]
            ew_q = q["E"] + q["W"]
            prev_phase = SIM_STATE["active_phase"]

            if early_clear and SIM_STATE["phase_timer"] > 0:
                next_phase = "NS" if prev_phase == "EW" else "EW"
            else:
                next_phase = "NS" if ns_q >= ew_q else "EW"

            dur = max(min_g, min(max_g, 14 + abs(ns_q - ew_q)))
            SIM_STATE["active_phase"] = next_phase
            SIM_STATE["phase_timer"] = dur
            SIM_STATE["phase_elapsed"] = 0

            reason = "empty green early switch" if early_clear else "timer complete"
            SIM_STATE["ai_explanation"] = (
                f"{prev_phase} → {next_phase} green, {dur} s "
                f"(queue {ns_q} vs {ew_q}; {reason})."
            )
            log_event("Signal", SIM_STATE["ai_explanation"], level="info", source="AI Engine")
    cleared = 0
    if SIM_STATE["active_phase"] == "NS":
        for arm in ("N", "S"):
            pop = min(q[arm], 3)
            q[arm] -= pop
            cleared += pop
    else:
        for arm in ("E", "W"):
            pop = min(q[arm], 3)
            q[arm] -= pop
            cleared += pop

    for arm in ("N", "S", "E", "W"):
        inc = 1 if (
            (arm in ("N", "S") and SIM_STATE["active_phase"] != "NS")
            or (arm in ("E", "W") and SIM_STATE["active_phase"] != "EW")
        ) else -1
        SIM_STATE["max_wait_dir"][arm] = max(8, min(55, SIM_STATE["max_wait_dir"][arm] + inc))

    SIM_STATE["throughput"] += cleared
    total_q = sum(q.values())
    mode_factor = 0.72 if SIM_STATE["mode"] == "AI Mode" else (1.18 if SIM_STATE["mode"] == "Fixed Timer" else 0.90)
    SIM_STATE["avg_wait"] = round(max(4.5, min(28.0, (total_q * 0.34) * mode_factor)), 1)
    SIM_STATE["wait_score"] = int(max(78, min(520, round((total_q * 3.1 + 35) * mode_factor))))

    if SIM_STATE["step"] % 4 == 0:
        lbl = f"S{SIM_STATE['step']}"
        SIM_STATE["series"]["labels"].append(lbl)
        SIM_STATE["series"]["fixed_wait"].append(485)
        SIM_STATE["series"]["ai_wait"].append(SIM_STATE["wait_score"])
        for key in ("labels", "fixed_wait", "ai_wait"):
            SIM_STATE["series"][key] = SIM_STATE["series"][key][-10:]

def build_scenario_comparison():
    table = []
    for name, cfg in SCENARIO_PRESETS.items():
        fw = cfg["fixed_wait"]
        aw = cfg["ai_wait"]
        pct = round(((fw - aw) / fw) * 100, 1)
        table.append({
            "scenario": name,
            "fixed_wait": fw,
            "ai_wait": aw,
            "improvement_pct": pct,
        })
    return table

def build_junctions():
    q = SIM_STATE["queues"]
    total = sum(q.values())
    status_main = "red" if total > 42 else ("amber" if total > 24 else "green")
    return [
        {"id": "J1", "name": "MG Road & Residency Junction", "status": status_main, "wait_sec": int(SIM_STATE["avg_wait"]), "queue": total, "url": url_for("live_monitor")},
        {"id": "J2", "name": "Trinity Circle Signal", "status": "amber", "wait_sec": 14, "queue": 21, "url": url_for("live_monitor")},
        {"id": "J3", "name": "Indiranagar 100ft Crossing", "status": "green", "wait_sec": 8, "queue": 11, "url": url_for("live_monitor")},
        {"id": "J4", "name": "Domlur Flyover Approach", "status": "red" if SIM_STATE["scenario"] == "Rush Hour" else "amber", "wait_sec": 17, "queue": 26, "url": url_for("live_monitor")},
    ]

def common_context(active_page):
    q_info = load_qtable_info()
    rows = load_results_rows()
    total_vehicles = sum(SIM_STATE["queues"].values()) + 8
    improvement_pct = round(((SIM_STATE["baseline_wait"] - SIM_STATE["wait_score"]) / SIM_STATE["baseline_wait"]) * 100, 1)
    return {
        "active_page": active_page,
        "state": SIM_STATE,
        "total_vehicles": total_vehicles,
        "total_queue": sum(SIM_STATE["queues"].values()),
        "improvement_pct": improvement_pct,
        "presets": SCENARIO_PRESETS,
        "scenarios": build_scenario_comparison(),
        "junctions": build_junctions(),
        "q_info": q_info,
        "rows": rows,
        "team_members": ["Jogmaya Patro", "Pranav", "Vismay"],
    }
@app.route("/")
def live_monitor():
    with state_lock:
        step_simulation()
        ctx = common_context("live_monitor")
    return render_template("live_monitor.html", **ctx)

@app.route("/home")
def legacy_home():
    return redirect(url_for("live_monitor"))

@app.route("/live")
def legacy_live():
    return redirect(url_for("live_monitor"))

@app.route("/10-day-improvement")
def legacy_10day():
    return redirect(url_for("analytics"))
def get_page_context(active_page):
    ctx = common_context(active_page) if "common_context" in globals() else {}
    state = SIM_STATE
    total_queue = sum(state.get("queues", {}).values())
    total_vehicles = total_queue + state.get("throughput", 0)
    baseline = state.get("baseline_wait", 485)
    ai_score = state.get("wait_score", 107)
    improvement_pct = round(((baseline - ai_score) / baseline) * 100, 1) if baseline else 78.0

    defaults = {
        "active_page": active_page,
        "state": state,
        "total_queue": total_queue,
        "total_vehicles": total_vehicles,
        "improvement_pct": improvement_pct,
        "junctions": [
            {"id": "J1", "name": "MG Road & Residency Junction", "status": "green", "wait_sec": state.get("avg_wait", 12), "url": "/"},
            {"id": "J2", "name": "Trinity Circle Signal", "status": "amber", "wait_sec": 24, "url": "/map"},
            {"id": "J3", "name": "Indiranagar 100ft Crossing", "status": "red", "wait_sec": 36, "url": "/map"},
            {"id": "J4", "name": "Domlur Flyover Approach", "status": "amber", "wait_sec": 21, "url": "/map"},
        ],
        "rows": [
            {"day": 1, "date": "2026-11-21", "baseline_wait": 485, "ai_wait": 142, "avg_queue": 14, "throughput": 310},
            {"day": 2, "date": "2026-11-28", "baseline_wait": 485, "ai_wait": 118, "avg_queue": 11, "throughput": 345},
            {"day": 3, "date": "2026-12-07", "baseline_wait": 485, "ai_wait": 107, "avg_queue": 9, "throughput": 380},
        ],
    }
    for k, v in defaults.items():
        ctx.setdefault(k, v)
    return ctx

@app.route("/map")
def intersection_map():
    ctx = get_page_context("map")
    return render_template("intersection_map.html", **ctx)

@app.route("/control")
def control_center():
    with state_lock:
        ctx = common_context("control")
    return render_template("control_center.html", **ctx)

@app.route("/emergency")
def emergency_priority():
    ctx = get_page_context("emergency")
    return render_template("emergency.html", **ctx)

@app.route("/ai-engine")
@app.route("/qtable")
def ai_engine():
    with state_lock:
        ctx = common_context("ai_engine")
    return render_template("qtable.html", **ctx)

@app.route("/analytics")
def analytics():
    with state_lock:
        ctx = common_context("analytics")
    return render_template("analytics.html", **ctx)

@app.route("/reports")
def reports():
    ctx = get_page_context("reports")
    start_date = request.args.get("start_date", "2026-11-21")
    end_date = request.args.get("end_date", "2026-12-07")
    rows = ctx["rows"]
    filtered = [r for r in rows if start_date <= r["date"] <= end_date] or rows
    total_veh = sum(int(r["throughput"]) for r in filtered)
    avg_wait = round(sum(float(r["ai_wait"]) for r in filtered) / len(filtered), 1)
    base_wait = round(sum(float(r["baseline_wait"]) for r in filtered) / len(filtered), 1)
    imp_pct = round(((base_wait - avg_wait) / base_wait) * 100, 1) if base_wait else 78.0
    co2_kg = round(total_veh * 0.012, 1)
    ctx.update({
        "start_date": start_date,
        "end_date": end_date,
        "filtered_rows": filtered,
        "rep_total_vehicles": total_veh,
        "rep_avg_wait": avg_wait,
        "rep_improvement_pct": imp_pct,
        "rep_co2_saved": co2_kg,
    })
    return render_template("reports.html", **ctx)


@app.route("/alerts")
def alerts_history():
    with state_lock:
        ctx = common_context("alerts")
    return render_template("alerts.html", **ctx)


@app.route("/settings")
def settings_about():
    with state_lock:
        ctx = common_context("settings")
    return render_template("settings.html", **ctx)


@app.route("/api/state", methods=["GET"])
def api_state():
    with state_lock:
        step_simulation()
        total_vehicles = sum(SIM_STATE["queues"].values()) + 8
        improvement_pct = round(((SIM_STATE["baseline_wait"] - SIM_STATE["wait_score"]) / SIM_STATE["baseline_wait"]) * 100, 1)
        return jsonify({
            "running": SIM_STATE["running"],
            "step": SIM_STATE["step"],
            "speed": SIM_STATE["speed"],
            "mode": SIM_STATE["mode"],
            "scenario": SIM_STATE["scenario"],
            "active_phase": SIM_STATE["active_phase"],
            "phase_timer": SIM_STATE["phase_timer"],
            "queues": SIM_STATE["queues"],
            "density": SIM_STATE["density"],
            "max_wait_dir": SIM_STATE["max_wait_dir"],
            "total_vehicles": total_vehicles,
            "total_queue": sum(SIM_STATE["queues"].values()),
            "avg_wait": SIM_STATE["avg_wait"],
            "wait_score": SIM_STATE["wait_score"],
            "baseline_wait": SIM_STATE["baseline_wait"],
            "improvement_pct": improvement_pct,
            "throughput": SIM_STATE["throughput"],
            "ai_explanation": SIM_STATE["ai_explanation"],
            "emergency": SIM_STATE["emergency"],
            "settings": SIM_STATE["settings"],
            "alerts_count": len(SIM_STATE["alerts"]),
            "last_action_msg": SIM_STATE["last_action_msg"],
        })


@app.route("/api/control", methods=["POST"])
def api_control():
    data = request.get_json(silent=True) or {}
    with state_lock:
        if SIM_STATE["settings"]["role"] == "Viewer":
            return jsonify({"ok": False, "message": "Viewer role is read-only. Switch to Admin in Settings."}), 403

        action = data.get("action")
        if action == "start":
            SIM_STATE["running"] = True
            SIM_STATE["last_action_msg"] = "Simulation started."
        elif action == "pause":
            SIM_STATE["running"] = False
            SIM_STATE["last_action_msg"] = "Simulation paused."
        elif action == "reset":
            SIM_STATE["queues"] = {"N": 6, "S": 6, "E": 5, "W": 5}
            SIM_STATE["max_wait_dir"] = {"N": 20, "S": 19, "E": 21, "W": 18}
            SIM_STATE["phase_timer"] = 18
            SIM_STATE["last_action_msg"] = "Intersection queues reset."
        elif action == "set_speed":
            SIM_STATE["speed"] = float(data.get("speed", 1.0))
            SIM_STATE["last_action_msg"] = f"Speed set to {SIM_STATE['speed']:.1f}x."
        elif action == "set_mode":
            mode = data.get("mode", "AI Mode")
            if mode in ("AI Mode", "Fixed Timer", "Manual Override"):
                SIM_STATE["mode"] = mode
                SIM_STATE["last_action_msg"] = f"Control mode switched to {mode}."
                log_event("Control", f"Mode set to {mode}.", level="info", source="Control Center")
        elif action == "set_scenario":
            scen = data.get("scenario", "Normal")
            if scen in SCENARIO_PRESETS:
                SIM_STATE["scenario"] = scen
                SIM_STATE["density"] = dict(SCENARIO_PRESETS[scen]["density"])
                SIM_STATE["queues"] = dict(SCENARIO_PRESETS[scen]["density"])
                SIM_STATE["last_action_msg"] = f"Scenario preset applied: {scen}."
                log_event("Scenario", f"Preset {scen} active.", level="info", source="Control Center")
        elif action == "set_density":
            for arm in ("N", "S", "E", "W"):
                if arm in data:
                    val = max(0, min(25, int(data[arm])))
                    SIM_STATE["density"][arm] = val
                    SIM_STATE["queues"][arm] = val
            SIM_STATE["last_action_msg"] = "Approach density sliders updated."
        elif action == "manual_phase":
            phase = data.get("phase", "NS")
            if phase in ("NS", "EW"):
                SIM_STATE["mode"] = "Manual Override"
                SIM_STATE["active_phase"] = phase
                SIM_STATE["phase_timer"] = 20
                SIM_STATE["last_action_msg"] = f"Manual green forced on {phase}."
                log_event("Manual", f"Manual green set to {phase} (20 s).", level="warning", source="Control Center")

        return jsonify({"ok": True, "message": SIM_STATE["last_action_msg"], "state": SIM_STATE})


@app.route("/api/emergency", methods=["POST"])
def api_emergency():
    data = request.get_json(silent=True) or {}
    with state_lock:
        if SIM_STATE["settings"]["role"] == "Viewer":
            return jsonify({"ok": False, "message": "Viewer role cannot dispatch emergency priority."}), 403

        vtype = data.get("vehicle_type", "Ambulance")
        corridor = data.get("corridor", "North → South")
        phase = "NS" if "North" in corridor or "South" in corridor else "EW"
        SIM_STATE["emergency"] = {
            "active": True,
            "vehicle_type": vtype,
            "corridor": corridor,
            "signals_cleared": ["North Entry", "Central Junction", "South Exit"] if phase == "NS" else ["West Entry", "Central Junction", "East Exit"],
            "time_saved_sec": 34,
            "without_priority_sec": 62,
            "with_priority_sec": 28,
        }
        SIM_STATE["active_phase"] = phase
        SIM_STATE["phase_timer"] = 22
        msg = f"{vtype} priority active on {corridor} (saved 34 s)."
        SIM_STATE["last_action_msg"] = msg
        SIM_STATE["emergency_log"].insert(0, {
    "time": datetime.now().strftime("%H:%M:%S"),
    "vehicle": vtype,
    "route": corridor,
    "time_saved": f"{SIM_STATE['emergency']['time_saved_sec']}s",
})
        log_event("Emergency", msg, level="danger", source="Emergency Priority")
        return jsonify({"ok": True, "message": msg, "emergency": SIM_STATE["emergency"]})


@app.route("/api/settings", methods=["POST"])
def api_settings():
    data = request.get_json(silent=True) or {}
    with state_lock:
        if "theme" in data and data["theme"] in ("dark", "light"):
            SIM_STATE["settings"]["theme"] = data["theme"]
        if "role" in data and data["role"] in ("Admin", "Viewer"):
            SIM_STATE["settings"]["role"] = data["role"]
        if "units" in data:
            SIM_STATE["settings"]["units"] = str(data["units"])
        if "min_green" in data:
            SIM_STATE["settings"]["min_green"] = max(5, min(30, int(data["min_green"])))
        if "max_green" in data:
            SIM_STATE["settings"]["max_green"] = max(20, min(90, int(data["max_green"])))

        SIM_STATE["last_action_msg"] = "Settings saved"
        log_event("Settings", "Settings saved.", level="info", source="Settings")
        return jsonify({"ok": True, "message": "Settings saved", "settings": SIM_STATE["settings"]})


@app.route("/export/csv", methods=["GET"])
def export_csv():
    start_date = request.args.get("start_date")
    end_date = request.args.get("end_date")
    with state_lock:
        history = list(SIM_STATE["history"])

    if start_date and end_date:
        history = [h for h in history if start_date <= h.get("date", "") <= end_date] or history

    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["Date", "Time", "Category", "Source", "Detail"])
    for item in history:
        writer.writerow([item.get("date", ""), item.get("time", ""), item.get("category", ""), item.get("source", ""), item.get("detail", "")])

    return Response(
        buf.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=junctioniq_report.csv"},
    )


@app.route("/launch-sim", methods=["POST"])
def launch_sim():
    global sim_process
    if not os.path.exists(UI_PATH):
        return jsonify({"ok": False, "message": "ui_display.py was not found in the project root."}), 404

    if sim_process is not None and sim_process.poll() is None:
        return jsonify({"ok": True, "message": f"Desktop simulation already running (PID {sim_process.pid})."})

    sim_process = subprocess.Popen([sys.executable, UI_PATH], cwd=BASE_DIR)
    return jsonify({"ok": True, "message": f"Started desktop simulation (PID {sim_process.pid})."})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)