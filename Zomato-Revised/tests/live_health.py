"""Run Uvicorn on localhost and check the HTTP health response."""

import subprocess
import sys
import time
import urllib.request
import json

cmd = [
    sys.executable,
    "-m",
    "uvicorn",
    "app.main:app",
    "--host",
    "127.0.0.1",
    "--port",
    "8000",
    "--log-level",
    "warning",
]
print(" ".join(["python"] + cmd[1:]), flush=True)
server = subprocess.Popen(cmd)
try:
    for _ in range(240):
        if server.poll() is not None:
            raise RuntimeError("Uvicorn exited before health check")
        try:
            with urllib.request.urlopen(
                "http://127.0.0.1:8000/health", timeout=3
            ) as response:
                status = response.status
                data = json.load(response)
                assert status == 200 and data == {"status": "ok"}
                print("GET /health", status, json.dumps(data))
                break
        except OSError:
            time.sleep(0.5)
    else:
        raise RuntimeError("Timed out waiting for Uvicorn")
finally:
    server.terminate()
    server.wait(timeout=30)
