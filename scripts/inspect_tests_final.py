import importlib, inspect, os, sys
sys.path.insert(0, os.getcwd())
os.chdir("C:/Users/om jadhav/Industry-Project")

# conftest is a top-level package only under pytest.ini pythonpath=.
# import via direct file path using importlib.util
print("=== conftest.py marking-relevant source (raw read) ===")
with open("C:/Users/om jadhav/Industry-Project/quant-risk-forecast/tests/conftest.py") as f:
    src = f.read()
for line in src.splitlines():
    if any(k in line for k in ["live_model","database","_UNIT_TESTS","_INTEGRATION_TESTS","_ALL_TEST_MARKERS","pytest.mark.unit","pytest.mark.integration","add_marker","filterwarnings","markers =","markers=","@pytest.mark"]):
        print(line)
print()

import subprocess, re
print("=== default collection tail ===")
p = subprocess.run(["python","-m","pytest","--collect-only","--tb=no","-q"],
                   capture_output=True, text=True, timeout=180,
                   cwd="C:/Users/om jadhav/Industry-Project")
print("COLLECT EXIT", p.returncode)
print(p.stdout[-1500:])
print()
print("=== live_model collected ===")
p = subprocess.run(["python","-m","pytest","--collect-only","--tb=no","-q","-m","live_model"],
                   capture_output=True, text=True, timeout=180,
                   cwd="C:/Users/om jadhav/Industry-Project")
print(p.stdout[-600:])
print("=== database collected ===")
p = subprocess.run(["python","-m","pytest","--collect-only","--tb=no","-q","-m","database"],
                   capture_output=True, text=True, timeout=180,
                   cwd="C:/Users/om jadhav/Industry-Project")
print(p.stdout[-600:])
print()
print("=== overlap (live_model and database) ===")
p = subprocess.run(["python","-m","pytest","--collect-only","--tb=no","-q","-m","live_model and database"],
                   capture_output=True, text=True, timeout=180,
                   cwd="C:/Users/om jadhav/Industry-Project")
print("exit", p.returncode)
print(p.stdout[-600:])
