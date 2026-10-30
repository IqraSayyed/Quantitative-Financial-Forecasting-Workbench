import os, subprocess, sys, time, signal, pathlib

ROOT = pathlib.Path(r"C:\Users\om jadhav\Industry-Project\quant-risk-forecast")
LOGDIR = ROOT / "logs"
LOGDIR.mkdir(exist_ok=True)
BACKEND_LOG = LOGDIR / "backend.log"
FRONTEND_LOG = LOGDIR / "frontend.log"

env = os.environ.copy()
env["PROJECT_ROOT"] = str(ROOT)
env["PYTHONPATH"] = str(ROOT)
env["MARKET_DATA_SOURCE"] = "auto"
env["MODEL_LOADING_ENABLED"] = "true"
env["LOG_LEVEL"] = "INFO"
env["CORS_ORIGINS"] = "http://localhost:5173,http://127.0.0.1:5173"
env["DATABASE_URL"] = "postgresql://neondb_owner:npg_4cmpRUV1odrG@ep-ancient-pond-aoyoiv2w-pooler.c-2.ap-southeast-1.aws.neon.tech/neondb?sslmode=require&channel_binding=require"

def start(cmd, cwd, log_path, name):
    log_f = open(log_path, "wb")
    try:
        setsid = os.setsid
    except AttributeError:
        setsid = None
    p = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        env=env,
        stdout=log_f,
        stderr=subprocess.STDOUT,
        preexec_fn=setsid,
        shell=False,
    )
    print(f"[STARTED] {name} pid={p.pid} log={log_path}")
    return p, log_f

def waitForLine(popen, log_path, name, marker, timeout=90):
    start = time.time()
    with open(log_path, "rb") as f:
        f.seek(0, 2)
        while time.time() - start < timeout:
            line = f.readline()
            if not line:
                time.sleep(0.2)
                continue
            text = line.decode("utf-8", "replace").strip()
            if marker.lower() in text.lower():
                print(f"[READY] {name} matched '{marker}': {text[:160]}")
                return True
            if "error" in text.lower() and "traceback" in text.lower():
                print(f"[ERROR] {name} early traceback: {text[:300]}")
            if time.time() - start > timeout:
                print(f"[TIMEOUT] {name} did not match '{marker}' within {timeout}s; tail:")
                with open(log_path, "rb") as f2:
                    f2.seek(max(0, f2.tell()-512), 0)
                    print(f2.read().decode("utf-8","replace"))
                return False
    return False

# Backend
backend_cmd = [sys.executable, "-m", "uvicorn", "api_server:app", "--port", "8000", "--host", "127.0.0.1"]
backend_p, backend_log = start(backend_cmd, ROOT, BACKEND_LOG, "backend")
ready = waitForLine(backend_p, BACKEND_LOG, "backend", "Application startup complete", timeout=90)
if not ready:
    print("[WARN] backend readiness marker not found; trying HTTP probe")
    import urllib.request, json
    for _ in range(20):
        try:
            with urllib.request.urlopen("http://127.0.0.1:8000/api/health", timeout=3) as r:
                data = json.loads(r.read().decode())
            print("[BACKEND] health probe OK:", data.get("status"), data.get("timesfmModelLoaded"), data.get("modelLoadingEnabled"))
            break
        except Exception as e:
            time.sleep(0.5)
    else:
        print("[FAIL] backend health probe failed")

print("\nBackend log tail (last 40 lines):")
with open(BACKEND_LOG, "rb") as f:
    f.seek(0,2)
    sz = f.tell()
    f.seek(max(0, sz-4096), 0)
    tail = f.read().decode("utf-8","replace")
    for ln in tail.splitlines()[-40:]:
        print(ln)

# Frontend (Vite dev)
frontend_dir = pathlib.Path(r"C:\Users\om jadhav\Industry-Project\frontend")
frontend_cmd = ["npm.cmd", "run", "dev", "--", "--port", "5173", "--host", "127.0.0.1"]
frontend_p, frontend_log = start(frontend_cmd, frontend_dir, FRONTEND_LOG, "frontend")
ready = waitForLine(frontend_p, FRONTEND_LOG, "frontend", "Local:", timeout=60) or waitForLine(frontend_p, FRONTEND_LOG, "frontend", "vite", timeout=60)
if not ready:
    print("[WARN] frontend readiness marker not found; tail:")
    with open(FRONTEND_LOG, "rb") as f:
        f.seek(0,2)
        print(f.read().decode("utf-8","replace"))

print("\nFrontend log tail (last 30 lines):")
with open(FRONTEND_LOG, "rb") as f:
    f.seek(0,2)
    sz = f.tell()
    f.seek(max(0, sz-2048), 0)
    print(f.read().decode("utf-8","replace"))

print("\nServers:")
print(f"  Backend  -> http://127.0.0.1:8000  pid {backend_p.pid}")
print(f"  Frontend -> http://127.0.0.1:5173  pid {frontend_p.pid}")
print("Logs: backend=" + str(BACKEND_LOG), "frontend=" + str(FRONTEND_LOG))
