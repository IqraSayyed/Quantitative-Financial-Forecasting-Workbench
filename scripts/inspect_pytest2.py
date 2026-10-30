import subprocess, sys, re, os
os.chdir("C:/Users/om jadhav/Industry-Project")
REPO="C:/Users/om jadhav/Industry-Project"
env=dict(os.environ)
env["PYTEST_ADDOPTS"]=""

def run(args, timeout=180):
    p=subprocess.run(["python","-m","pytest","--collect-only","-q"]+args,
                     capture_output=True, text=True, timeout=timeout,
                     cwd=REPO, env=env)
    return p

all_tests=[]
for marker in ["", "live_model", "database"]:
    p=run([]) if not marker else run(["-m", marker])
    if p.returncode not in (0,1):
        print("collect failed", marker, p.returncode, p.stderr[-2000:])
        continue
    out=p.stdout
    # parse lines like: tests/api/test_health.py::TestHealth::test_health_default → model
    for line in out.splitlines():
        m=re.match(r"^(.*?)::(.*?)(::(.*?))?$", line.strip())
        if m:
            path, cls, _, meth = m.groups()
            all_tests.append((path, cls, meth or ""))

seen=set()
rows=[]
for path,cls,meth in all_tests:
    key=(path,cls,meth)
    if key in seen: continue
    seen.add(key)
    rows.append((path,cls,meth))

print("TOTAL COLLECTED:", len(rows))
print("path|class|method")
for r in rows:
    print(f"{r[0]}|{r[1]}|{r[2]}")
print()
# Now run per suite to get deselected counts
print("=== per-suite deselected counts ===")
for suite in ["default","live_model","database"]:
    if suite=="default":
        args=[]
    else:
        args=["-m", suite]
    # count tests collected under this filter
    p=subprocess.run(["python","-m","pytest","--collect-only","-q"]+args,
                     capture_output=True, text=True, timeout=180,
                     cwd=REPO, env=env)
    out=p.stdout
    cnt=0
    for line in out.splitlines():
        if re.match(r"^(.*?)::(.*?)(::(.*?))?$", line.strip()):
            cnt+=1
    print(f"{suite}: collected={cnt} (exit {p.returncode})")
    if out.strip()[-500:]:
        print("tail:\n"+out.strip()[-500:])
    print()
print("=== END ===")
