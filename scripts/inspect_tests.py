import importlib, inspect, os, sys
sys.path.insert(0, os.getcwd())
PROJECT = os.getcwd()
MARK_DESELECTED_DEFAULT = { 'live_model', 'database' }

def discover():
    mods = []
    for root, _, files in os.walk(os.path.join(PROJECT, 'tests')):
        for f in files:
            if os.path.splitext(f)[0].startswith('test_') and f.endswith('.py'):
                rel = os.path.relpath(os.path.join(root, f), PROJECT)
                mods.append(rel)
    return sorted(mods)

def collect(modname):
    parts = modname.replace('.py','').replace(os.sep,'.').split(os.sep)
    # tests/integration/test_live_database.py -> tests.integration.test_live_database
    pkg = parts[:-1]  # ['tests','integration']
    mod = parts[-1]  # 'test_live_database'
    full = '.'.join(['tests'] + pkg[1:] + [mod]) if pkg[1:] else 'tests.' + mod
    try:
        m = importlib.import_module(full)
    except Exception as e:
        return []
    items = []
    from pytest import FixtureFunctionMarker as _FM
    raw_markers = getattr(meth, 'pytestmark', None)
    markers = raw_markers if raw_markers is not None else []
    if not isinstance(markers, (list, tuple)):
        markers = [markers]
    item_markers = set()
    reasons = []
    for mk in markers:
        if isinstance(mk, pytest.mark.MarkDecorator):
            # MarkDecorator wraps a Mark; get the underlying Mark via .mark
            mmark = getattr(mk, 'mark', None)
            if mmark is None:
                continue
            mk = mmark
        if isinstance(mk, pytest.Mark):
            kwargs = getattr(mk, 'kwargs', {})
            args = getattr(mk, 'args', ())
            if mk.name == 'skip':
                reasons.append(kwargs.get('reason') or (args[0] if args else 'skip'))
            elif mk.name == 'skipif':
                cond = kwargs.get('condition')
                if cond is not False and cond is not None:
                    reasons.append('skipif(%s)' % (kwargs.get('reason') or str(cond)))
            elif mk.name in MARK_DESELECTED_DEFAULT:
                item_markers.add(mk.name)
            else:
                item_markers.add(mk.name)
        else:
            pass
    items.append({
        'class': name,
        'method': meth_name,
        'module': modname,
        'markers': sorted(item_markers),
        'reasons': reasons,
    })
    return items

import pytest
rows = []
for mod in discover():
    for it in collect(mod):
        rows.append(it)

print("count:", len(rows))
print("module|class|method|markers|reason|checks-header")
for r in rows:
    mark = ','.join(r['markers']) or ''
    reason = ';'.join(r['reasons']) or ''
    print(f"{r['module']}|{r['class']}|{r['method']}|{mark}|{reason}|")
print()
print("markers-only breakdown:")
from collections import Counter
c = Counter()
for r in rows:
    if r['markers']:
        c[tuple(sorted(r['markers']))] += 1
    else:
        c[()] += 1
for k,v in c.most_common():
    print(v, k)
