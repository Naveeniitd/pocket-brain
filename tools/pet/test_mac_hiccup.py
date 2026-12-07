#!/usr/bin/env python3
"""What does the pet do when the Mac brain has a hiccup? (experiment E10)

  .venv/bin/python tools/pet/test_mac_hiccup.py slow|stop [--no-build]

slow: the brain server makes its 4th chat request wait 6 s (over the app's 4 s limit), then answers normally again.
stop: the brain server stops itself at its 4th chat request (as if the Mac went away).
12 typed lines (tools/pet/hiccup_lines.json, our own SYNTHETIC lines), cameras and owner check off. Prints which brain answered each
line and how long it took. Phone unlocked and plugged in. The normal server is started again afterwards. Log: logs/hiccup-<case>-<time>.json
"""
import glob
import json
import os
import subprocess
import sys
import time
import urllib.request

root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
case = sys.argv[1]
lines = json.load(open(os.path.join(root, "tools/pet/hiccup_lines.json")))


def server(env):
    subprocess.run(["pkill", "-f", "brain_server.py"], check=False)
    time.sleep(1)
    subprocess.Popen(".venv/bin/python tools/pet/brain_server.py > build/pet-brain.log 2>&1", shell=True, cwd=root, env={**os.environ, **env},
                     stdin=subprocess.DEVNULL, start_new_session=True)     # its own group: never holds the caller's pipes
    token = open(os.path.join(root, "build/pet-brain-token")).read().strip()
    for _ in range(90):
        time.sleep(1)
        try:
            urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8765/ping", headers={"X-Pet-Token": token}), timeout=2)
            return token
        except OSError:
            pass
    sys.exit("the brain server did not start: see build/pet-brain.log")


token = server({"PET_BRAIN_SLOW_AT": "4"} if case == "slow" else {"PET_BRAIN_STOP_AT": "4"})
name = subprocess.run(["scutil", "--get", "LocalHostName"], capture_output=True, text=True).stdout.strip()
build = ["--no-build"] if "--no-build" in sys.argv else []
subprocess.run([os.path.join(root, "tools/run.sh"), *build, "--seconds", "240", "--env", "BRAIN_PET=1",
                "--env", f"BRAIN_PET_MAC=http://{name}.local:8765", "--env", f"BRAIN_PET_MAC_TOKEN={token}",
                "--env", "BRAIN_PET_SAY=" + json.dumps(lines), "--env", "BRAIN_PET_LOOK=0", "--env", "BRAIN_PET_OWNER_CHECK=0"],
               cwd=root, check=True, stdout=subprocess.DEVNULL)
log = sorted(glob.glob(os.path.join(root, "logs/run-*.log")))[-1]
events = [json.loads(l[6:]) for l in open(log, errors="replace") if l.startswith("BRAIN {")]
rows, n = [], 0
for e in events:
    if e["event"] == "pet_turn":
        n += 1
        rows.append({"line": n, "brain": e["brain"], "think_ms": e["think_ms"], "heard": e["heard"]})
        print(f"line {n:2} {e['brain']:5} {e['think_ms']:5} ms  {e['heard']}")
    elif e["event"] in ("pet_mac_failed", "pet_mac_check"):
        print(f"        {e['event']} {dict((k, v) for k, v in e.items() if k in ('message', 'ms', 'reachable', 'ping_ms', 'rest_s'))}")
waits = sum(1 for e in events if e["event"] == "pet_mac_failed")
print(f"{case}: {len(rows)}/{len(lines)} lines; phone answered lines {[r['line'] for r in rows if r['brain'] == 'phone']}; Mac requests that failed: {waits}; log {os.path.basename(log)}")
json.dump({"case": case, "log": os.path.basename(log), "rows": rows}, open(os.path.join(root, "logs", f"hiccup-{case}-{time.strftime('%Y%m%d-%H%M%S')}.json"), "w"), indent=1)
server({})          # back to the normal server
