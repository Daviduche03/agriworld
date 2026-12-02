# server.py -- HTTP API + dashboard for the AgriWorld world model on the ESP32-S3.
import gc
import socket
import time
import ujson

import agri
import gru
import ui_html
import config
from meta import STATE0, NORM_MEAN, NORM_STD

DEFAULT_WEATHER = (22.13, 31.51, 5.01, 11.73)


# ---------------------------------------------------------------- wifi
def connect_wifi(ssid, password, timeout=20):
    import network
    wlan = network.WLAN(network.STA_IF)
    wlan.active(True)
    if not ssid:
        return None, None
    wlan.connect(ssid, password)
    t = 0.0
    while not wlan.isconnected() and t < timeout:
        time.sleep(0.5)
        t += 0.5
    if wlan.isconnected():
        return wlan.ifconfig()[0], "STA"
    return None, None


def start_ap():
    import network
    ap = network.WLAN(network.AP_IF)
    ap.active(True)
    ap.config(essid=config.AP_SSID, password=config.AP_PASSWORD,
              authmode=network.AUTH_WPA2_PSK)
    return ap.ifconfig()[0]


def setup_wifi():
    """Always bring up the hotspot (AP), and also join the home WiFi (STA) if configured."""
    ip_ap = start_ap()
    ip_sta, _mode = connect_wifi(config.WIFI_SSID, config.WIFI_PASSWORD)
    if ip_sta:
        return ip_sta, ip_ap, "STA+AP"
    return None, ip_ap, "AP"


# ---------------------------------------------------------------- http helpers
def _recv_request(conn):
    """Return (method, path, query, headers dict, body bytes)."""
    data = b""
    while b"\r\n\r\n" not in data:
        chunk = conn.recv(512)
        if not chunk:
            break
        data += chunk
        if len(data) > 16384:
            break
    head, _, body = data.partition(b"\r\n\r\n")
    lines = head.split(b"\r\n")
    req = lines[0].decode("utf-8", "replace").split(" ")
    method = req[0] if len(req) > 0 else ""
    url = req[1] if len(req) > 1 else "/"
    path = url.split("?")[0]
    query = url.split("?")[1] if "?" in url else ""
    headers = {}
    for ln in lines[1:]:
        if b":" in ln:
            k, _, v = ln.partition(b":")
            headers[k.strip().decode().lower()] = v.strip().decode()
    try:
        cl = int(headers.get("content-length", "0"))
    except ValueError:
        cl = 0
    while len(body) < cl:
        chunk = conn.recv(512)
        if not chunk:
            break
        body += chunk
    return method, path, query, headers, body[:cl]


def _send(conn, code, ctype, body):
    if isinstance(body, str):
        body = body.encode("utf-8")
    status = {200: "OK", 400: "Bad Request", 404: "Not Found", 500: "Internal Server Error"}
    header = (
        "HTTP/1.1 %d %s\r\n"
        "Content-Type: %s\r\n"
        "Content-Length: %d\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Cache-Control: no-store, no-cache, must-revalidate\r\n"
        "Pragma: no-cache\r\n"
        "Connection: close\r\n\r\n"
        % (code, status.get(code, "?"), ctype, len(body))
    )
    try:
        conn.sendall(header.encode("utf-8") + body)
    except Exception:
        pass


def _json(conn, obj, code=200):
    _send(conn, code, "application/json", ujson.dumps(obj))


def _err(conn, msg, code=400):
    _json(conn, {"error": msg}, code)


def _num(x, default=0.0):
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


def _get_state(body):
    st = body.get("state")
    if isinstance(st, list) and len(st) == 6:
        return [float(v) for v in st]
    return list(STATE0)


# ---------------------------------------------------------------- api handlers
def api_info():
    return {
        "model": "AgriWorld GRU world model (hidden=128, layers=2, int8/fixed-point)",
        "features": ["swc", "depletion_mm", "gdd", "stage_frac", "biomass", "stress",
                     "tmin", "tmax", "rain", "eto", "irrigation_mm"],
        "targets": ["swc_frac", "depletion_mm", "stress_factor", "biomass_kg_ha"],
        "default_state": STATE0,
        "default_weather": DEFAULT_WEATHER,
        "free_mem": gc.mem_free(),
        "season_days": agri.SEASON_DAYS,
        "climate_profiles": ["seasonal", "drought", "intermittent", "heavy_rain", "normal"],
        "policies": ["rainfed", "fixed", "threshold", "constant", "rule"],
        "endpoints": ["/api/info", "/api/predict", "/api/scenario", "/api/evaluate"],
    }


def api_predict(body):
    state = _get_state(body)
    wd = body.get("weather")
    if not isinstance(wd, (list, tuple)) or len(wd) < 4:
        wd = DEFAULT_WEATHER
    irr = _num(body.get("irrigation", 0.0))
    s, pred, _, _ = agri.next_day(state, tuple(wd[0:4]), irr, None, None)
    return {
        "state": [round(x, 4) for x in state],
        "weather": list(wd[0:4]),
        "irrigation_mm": irr,
        "prediction": {
            "swc_frac": round(pred[0], 4),
            "depletion_mm": round(pred[1], 2),
            "stress_factor": round(pred[2], 4),
            "biomass_kg_ha": round(pred[3], 1),
        },
        "next_state": [round(x, 4) for x in s],
        "note": "learned world-model day-ahead prediction (model-vs-physics bias is normal)",
    }


def api_scenario(body):
    state = _get_state(body)
    n_days = min(365, max(1, int(_num(body.get("n_days", 10)))))
    weather = body.get("weather")
    if isinstance(weather, list) and weather:
        weather = [tuple(w[0:4]) for w in weather if isinstance(w, (list, tuple)) and len(w) >= 4]
        if len(weather) < n_days:
            n_days = len(weather)
    else:
        profile = str(body.get("profile", "seasonal"))
        seed = int(_num(body.get("seed", 3)))
        weather = agri.gen_weather(seed, n_days, profile)

    mode = str(body.get("irrigation_mode", "single"))
    irrigation = []
    if mode == "policy":
        policy = str(body.get("policy", "rainfed"))
        extra = body.get("policy_extra")
        for day in range(n_days):
            irrigation.append(agri.policy_irrigation(policy, state, day, state[2], extra))
    elif mode == "schedule":
        sch = body.get("irrigation")
        irrigation = [float(x) for x in sch] if isinstance(sch, list) else [0.0] * n_days
    else:
        irr = _num(body.get("irrigation", 0.0))
        irrigation = [irr] + [0.0] * (n_days - 1)

    traj, summary = agri.rollout(state, weather, irrigation)
    return {
        "n_days": n_days,
        "profile": body.get("profile") if "weather" not in body else "explicit",
        "trajectory": traj,
        "summary": summary,
        "note": "full-season runs use the learned model as the environment "
                "(validated in simulation only)",
    }


def api_evaluate(body):
    state = _get_state(body)
    n_days = min(300, max(1, int(_num(body.get("n_days", agri.SEASON_DAYS)))))
    profile = str(body.get("profile", "seasonal"))
    seed = int(_num(body.get("seed", 3)))
    weather = agri.gen_weather(seed, n_days, profile)
    policies = body.get("policies")
    if isinstance(policies, list) and policies:
        policies = [str(p) for p in policies]
    else:
        policies = ["rainfed", "fixed", "rule"]
    extra = body.get("policy_extra")
    want_traj = bool(body.get("trajectory", False))
    results = []
    for p in policies:
        if p in ("rainfed", "fixed", "threshold", "constant", "rule"):
            results.append(agri.evaluate_policy(p, extra, weather, state, with_trajectory=want_traj))
        else:
            results.append({"policy": p, "error": "unknown policy"})
    return {
        "profile": profile,
        "seed": seed,
        "n_days": n_days,
        "weather_seed": seed,
        "results": results,
        "note": "yield = FAO-33 response from predicted daily stress; "
                "weather is synthetic (seeded) on-device",
    }


# ---------------------------------------------------------------- routing
def route(conn, method, path, query, headers, body):
    path = path.rstrip("/") or "/"
    if method == "GET" and path == "/":
        _send(conn, 200, "text/html; charset=utf-8", ui_html.HTML)
    elif method == "GET" and path == "/api/info":
        _json(conn, api_info())
    elif method == "POST" and path == "/api/predict":
        try:
            _json(conn, api_predict(ujson.loads(body) if body else {}))
        except Exception as e:
            _err(conn, "predict: %s" % e)
    elif method == "POST" and path == "/api/scenario":
        try:
            _json(conn, api_scenario(ujson.loads(body) if body else {}))
        except Exception as e:
            _err(conn, "scenario: %s" % e)
    elif method == "POST" and path == "/api/evaluate":
        try:
            _json(conn, api_evaluate(ujson.loads(body) if body else {}))
        except Exception as e:
            _err(conn, "evaluate: %s" % e)
    else:
        _err(conn, "not found: %s %s" % (method, path), 404)


# ---------------------------------------------------------------- http server
def _worker(conn, lock):
    try:
        method, path, query, headers, body = _recv_request(conn)
        lock.acquire()
        try:
            route(conn, method, path, query, headers, body)
        finally:
            lock.release()
    except Exception as e:
        print("request error:", e)
    finally:
        try:
            conn.close()
        except Exception:
            pass


def serve(port=80):
    import _thread
    _thread.stack_size(16384)
    lock = _thread.allocate_lock()
    addr = socket.getaddrinfo("0.0.0.0", port)[0][-1]
    s = socket.socket()
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind(addr)
    s.listen(4)
    print("AgriWorld API listening on http://%s:%d" % (addr[0], port))
    while True:
        try:
            conn, _ = s.accept()
            conn.settimeout(15)
            _thread.start_new_thread(_worker, (conn, lock))
        except Exception as e:
            print("accept error:", e)
            time.sleep(0.2)
