import subprocess, re, sys
def run(cmd, timeout=120):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, cwd="C:/Users/om jadhav/Industry-Project")
    except subprocess.TimeoutExpired as e:
        out = (e.stdout or b"").decode("utf-8","replace") + (e.stderr or b"").decode("utf-8","replace")
        print(f"[TIMEOUT after {timeout}s]\nREPO:\n{out}")
        return None
    if p.stderr.strip():
        print(f"[EXIT {p.returncode}]\nSTDOUT:\n{p.stdout[-3500:]}\nSTDERR:\n{p.stderr[-1500:]}")
    else:
        print(f"[EXIT {p.returncode}]\nSTDOUT:\n{p.stdout[-3500:]}")
    return p

print("=== markers ===")
run("python -m pytest --markers -q")
print("=== deselected summary (default) ===")
run("python -m pytest -q 2>&1 | tail -4")
print("=== live_model ===")
run("python -m pytest -q -m live_model 2>&1 | tail -4", timeout=180)
print("=== database ===")
run("python -m pytest -q -m database 2>&1 | tail -4", timeout=120)
