#!/usr/bin/env bash
# Safe, self-cleaning Colab GPU launcher for v1 (AM-RADIO + PHI-S -> ViT-Small).
# Automatically provisions GPU, uploads v1_code/*.py, executes job with --timeout 0,
# downloads results back to local v1_runs/, and ALWAYS terminates the Colab VM on exit!
#
# Usage:
#   bash v1_code/run_colab_job.sh <session_name> <gpu:T4|L4|A100|H100> <remote_out_dir> <local_out_dir> "<python_cmd>"

set -euo pipefail

if [[ -d "${HOME}/.venvs/colab/bin" ]]; then
  export PATH="${HOME}/.venvs/colab/bin:${PATH}"
fi

SESSION="${1:?session name required}"
GPU_LIST="${2:?gpu tier(s) required (e.g. L4,T4 or A100,L4,T4 or T4)}"
REMOTE_OUT="${3:?remote output dir required}"
LOCAL_OUT="${4:?local output dir required}"
PY_CMD="${5:?python command required}"

CODE_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "${CODE_DIR}/.." && pwd)"
V2_CODE_DIR="${REPO_ROOT}/v2_code"
MOUNT_OK=0

flush_drive() {
  if [[ "${MOUNT_DRIVE:-0}" == "1" && "${MOUNT_OK:-0}" == "1" ]]; then
    echo "[launcher] Flushing Google Drive FUSE upload queue (drive.flush_and_unmount)..."
    timeout 600 colab exec -s "${SESSION}" --timeout 600 <<'PYEOF' || true
from google.colab import drive
drive.flush_and_unmount()
print("[remote] Google Drive flushed and unmounted cleanly!", flush=True)
PYEOF
    MOUNT_OK=0
  fi
}

cleanup() {
  flush_drive
  echo "[launcher] Stopping Colab session '${SESSION}' to protect Compute Units..."
  colab stop -s "${SESSION}" 2>/dev/null || true
  colab usage 2>/dev/null || true
}
trap cleanup EXIT

mkdir -p "${LOCAL_OUT}"

if [[ "${REUSE_SESSION:-0}" == "1" ]]; then
  echo "[launcher] Reusing existing session '${SESSION}' (skipping provision & code upload)..."
  colab usage
else
  # Try each GPU tier in comma-separated priority order (up to PROVISION_ROUNDS with cooldown)
  PROVISION_ROUNDS="${PROVISION_ROUNDS:-3}"
  PROVISIONED=""
  IFS=',' read -ra TIERS <<< "${GPU_LIST}"
  for round in $(seq 1 "${PROVISION_ROUNDS}"); do
    for g in "${TIERS[@]}"; do
      echo "[launcher] Round ${round}: trying session '${SESSION}' with --gpu ${g} (timeout 110s)..."
      if COLAB_CLI_ASSIGN_RETRIES=1 COLAB_CLI_RETRY_BACKOFF=5 COLAB_CLI_REQUEST_TIMEOUT=45 timeout 110 colab new -s "${SESSION}" --gpu "${g}" </dev/null; then
        PROVISIONED="${g}"
        break 2
      else
        echo "[launcher] GPU '${g}' unavailable/503; trying next tier..."
        colab stop -s "${SESSION}" 2>/dev/null || true
      fi
    done
    echo "[launcher] All tiers 503 on round ${round}; waiting 25s before retry..."
    sleep 25
  done
  if [[ -z "${PROVISIONED}" ]]; then
    echo "[launcher] ERROR: Failed to provision any GPU from '${GPU_LIST}'" >&2
    exit 1
  fi
  echo "[launcher] Successfully provisioned GPU: ${PROVISIONED}"
  colab usage

  echo "[launcher] Uploading v1_code modules to /content/..."
  for f in phis.py teachers.py teachers_v2.py student_radio.py student_radio_v2.py hybrid_student.py stage2_mtl.py stage2_v13.py stage2_v14_zs.py train_stage1.py train_stage1_v2.py train_stage2.py eval_utils.py demo_visualize.py day1_probe.py run_day4_all_stage2.py phase0_fast_mtl.py run_phase0.py phase1a_probe.py extract_phase1_cache.py run_phase2_stage1.py run_v13_stage2.py run_v14_zs.py; do
    if [[ -f "${CODE_DIR}/${f}" ]]; then
      UP_OK=0
      for u_try in 1 2 3; do
        if colab upload -s "${SESSION}" "${CODE_DIR}/${f}" "/content/${f}"; then
          UP_OK=1
          break
        fi
        echo "[launcher] Upload retry ${u_try}/3 failed for ${f}; sleeping 3s..."
        sleep 3
      done
      if [[ "${UP_OK}" != "1" ]]; then
        echo "[launcher] ERROR: Upload permanently failed for ${f}" >&2
        exit 1
      fi
    fi
  done

  if [[ -d "${V2_CODE_DIR}" ]]; then
    echo "[launcher] Uploading v2_code modules to /content/v2_code/..."
    timeout 60 colab exec -s "${SESSION}" --timeout 45 <<< 'import os; os.makedirs("/content/v2_code", exist_ok=True)' >/dev/null
    for fp in "${V2_CODE_DIR}"/*.py; do
      [[ -f "${fp}" ]] || continue
      bn="$(basename "${fp}")"
      UP_OK=0
      for u_try in 1 2 3; do
        if colab upload -s "${SESSION}" "${fp}" "/content/v2_code/${bn}"; then
          UP_OK=1
          break
        fi
        echo "[launcher] Upload retry ${u_try}/3 failed for v2_code/${bn}; sleeping 3s..."
        sleep 3
      done
      if [[ "${UP_OK}" != "1" ]]; then
        echo "[launcher] ERROR: Upload permanently failed for v2_code/${bn}" >&2
        exit 1
      fi
    done
  fi
fi

if [[ "${MOUNT_DRIVE:-0}" == "1" ]]; then
  COLAB_BIN="$(command -v colab)"
  COLAB_PY="$(head -n 1 "${COLAB_BIN}" | sed 's/^#!//' | tr -d '\r')"
  [[ -x "${COLAB_PY}" ]] || COLAB_PY="${HOME}/.venvs/colab/bin/python3"
  echo "[launcher] Mounting Google Drive via colab_cli (timeout_ms=600000) -> /content/drive..."
  MOUNT_OK=0
  for try_m in 1 2 3; do
    FORCE_REMOUNT=0
    if (( try_m > 1 )); then
      FORCE_REMOUNT=1
    fi
    echo "[launcher] Drive mount attempt ${try_m}/3 (force_remount=${FORCE_REMOUNT}, timeout_ms=600000)..."
    # Use setsid so /dev/tty is detached -> colab-cli reads from stdin pipe; BROWSER=/bin/true prevents headless Chrome DBus noise.
    BROWSER=/bin/true setsid "${COLAB_PY}" -u -c '
import os, sys
from colab_cli.common import state, setup_logging
from colab_cli.auth import AuthProvider
from colab_cli.commands.automation import run_automation

session_name = sys.argv[1]
force_flag = (sys.argv[2] == "1")
state.client_oauth_config = os.path.expanduser("~/.colab-cli-oauth-config.json")
state.config_path = None
state.logtostderr = False
state.auth_provider = AuthProvider.OAUTH2
setup_logging(False)
name = state.resolve_session(session_name)
code = (
    "from google.colab import drive\n"
    f"drive.mount(\"/content/drive\", force_remount={force_flag}, timeout_ms=600000)\n"
)
run_automation(
    name,
    "drivemount",
    code,
    allow_stdin=True,
    path="/content/drive",
    timeout=600,
)
' "${SESSION}" "${FORCE_REMOUNT}" || true

    VERIFY_OUT="$(timeout 60 colab exec -s "${SESSION}" --timeout 45 <<'PYEOF' 2>&1 || true
import os
ok_dir = os.path.isdir("/content/drive/MyDrive")
with open("/proc/mounts", "r", encoding="utf-8", errors="replace") as f:
    ok_mnt = any("/content/drive" in line for line in f)
if ok_dir and ok_mnt:
    print("DRIVE_MOUNT_VERIFIED")
else:
    print(f"DRIVE_MOUNT_MISSING ok_dir={ok_dir} ok_mnt={ok_mnt}")
PYEOF
)"
    if echo "${VERIFY_OUT}" | grep -q "^DRIVE_MOUNT_VERIFIED$"; then
      echo "[launcher] Google Drive mounted and verified cleanly!"
      MOUNT_OK=1
      break
    else
      echo "[launcher] WARNING: Google Drive mount verification failed on attempt ${try_m}/3 (ensure the target Google account is selected and all Google Drive permission checkboxes are ticked). Output: ${VERIFY_OUT}"
      sleep 5
    fi
  done
  if [[ "${MOUNT_OK}" != "1" ]]; then
    echo "[launcher] ERROR: Failed to mount and verify Google Drive after 3 attempts." >&2
    exit 1
  fi
fi

if [[ -n "${EXTRA_UPLOADS:-}" ]]; then
  IFS=';' read -ra PAIRS <<< "${EXTRA_UPLOADS}"
  for pair in "${PAIRS[@]}"; do
    src="${pair%%:*}"
    dst="${pair#*:}"
    dst_dir="$(dirname "${dst}")"
    fsize=$(stat -c%s "${src}")
    echo "[launcher] Uploading extra file ${src} ($(awk "BEGIN{printf \"%.1f\", ${fsize}/1048576}") MB) -> ${dst}..."
    if (( fsize > 4194304 )); then
      # Large binary file: stream raw bytes via colab ssh (avoids Jupyter Contents API JSON 500 limit!)
      SSH_UP_OK=0
      for ssh_try in 1 2 3; do
        if timeout 180 colab ssh -s "${SESSION}" -- "mkdir -p '${dst_dir}' && cat > '${dst}'" < "${src}"; then
          echo "[launcher] Streamed ${dst} cleanly via colab ssh."
          SSH_UP_OK=1
          break
        fi
        if (( ssh_try < 3 )); then
          echo "[launcher] colab ssh attempt ${ssh_try}/3 failed for ${dst}; sleeping 6s for SSH slot release..."
          sleep 6
        fi
      done
      if [[ "${SSH_UP_OK}" != "1" ]]; then
        echo "[launcher] colab ssh failed after 3 attempts; falling back to 4MB chunked upload..."
        tmpd="$(mktemp -d)"
        split -b 4m -d -a 3 "${src}" "${tmpd}/part_"
        printf 'import os; os.makedirs("%s", exist_ok=True)\n' "${dst_dir}" | timeout 60 colab exec -s "${SESSION}" --timeout 45 >/dev/null
        for p in "${tmpd}"/part_*; do
          pn="$(basename "${p}")"
          for c_try in 1 2 3; do
            if colab upload -s "${SESSION}" "${p}" "${dst}.${pn}"; then
              break
            fi
            sleep 3
          done
        done
        printf 'import glob, shutil, os\nparts=sorted(glob.glob("%s.part_*"))\nwith open("%s","wb") as out:\n for p in parts:\n  with open(p,"rb") as f: shutil.copyfileobj(f,out)\n  os.remove(p)\nprint("Reassembled %s bytes:", os.path.getsize("%s"))\n' "${dst}" "${dst}" "${dst}" "${dst}" | timeout 60 colab exec -s "${SESSION}" --timeout 45
        rm -rf "${tmpd}"
      fi
    else
      printf 'import os; os.makedirs("%s", exist_ok=True)\n' "${dst_dir}" | timeout 60 colab exec -s "${SESSION}" --timeout 45 >/dev/null
      colab upload -s "${SESSION}" "${src}" "${dst}"
    fi
  done
fi

echo "[launcher] Executing remote job (resilient detached + auto-reconnect): ${PY_CMD}"
# Clear any stale runner metadata on this VM before starting
colab exec -s "${SESSION}" --timeout 60 <<'PYEOF' || true
import os
for p in ("/content/_job.log", "/content/_job.rc", "/content/_job.pid", "/content/_job.off"):
    if os.path.exists(p):
        os.remove(p)
PYEOF

attach_once() {
  colab exec -s "${SESSION}" --timeout 0 --env "COLAB_PY_CMD=${PY_CMD}" <<'PYEOF'
import os, subprocess, sys, time

log_path = "/content/_job.log"
rc_path = "/content/_job.rc"
pid_path = "/content/_job.pid"
off_path = "/content/_job.off"

def is_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False

running_pid = None
if os.path.exists(pid_path):
    try:
        p = int(open(pid_path).read().strip())
        if is_alive(p):
            running_pid = p
    except Exception:
        pass

if running_pid is None and not os.path.exists(rc_path):
    cmd = os.environ["COLAB_PY_CMD"]
    print("[remote] Launching detached:", cmd, flush=True)
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONPATH"] = "/content" + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    lf = open(log_path, "ab")
    proc = subprocess.Popen(
        ["bash", "-c", f"{cmd}; echo $? > {rc_path}"],
        cwd="/content",
        env=env,
        stdout=lf,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    open(pid_path, "w").write(str(proc.pid))
    running_pid = proc.pid
    print(f"[remote] Detached PID={running_pid}", flush=True)
else:
    print(f"[remote] Re-attaching to PID={running_pid}", flush=True)

offset = int(open(off_path).read().strip()) if os.path.exists(off_path) else 0
with open(log_path, "rb") as f:
    f.seek(offset)
    while True:
        chunk = f.read(65536)
        if chunk:
            sys.stdout.write(chunk.decode("utf-8", errors="replace"))
            sys.stdout.flush()
            offset += len(chunk)
            open(off_path, "w").write(str(offset))
        else:
            if os.path.exists(rc_path):
                tail = f.read()
                if tail:
                    sys.stdout.write(tail.decode("utf-8", errors="replace"))
                    sys.stdout.flush()
                rc = int(open(rc_path).read().strip())
                print(f"\n[remote] Detached job exited with rc={rc}", flush=True)
                break
            if running_pid is not None and not is_alive(running_pid):
                time.sleep(2)
                if os.path.exists(rc_path):
                    continue
                raise RuntimeError("Detached remote process vanished without rc file!")
            time.sleep(1.5)
PYEOF
}

JOB_FINAL_RC="UNKNOWN"
for attempt in $(seq 1 40); do
  attach_once || true
  sleep 3
  STATUS=$(timeout 60 colab exec -s "${SESSION}" --timeout 45 <<< 'import os; print("DONE_" + open("/content/_job.rc").read().strip() if os.path.exists("/content/_job.rc") else "ALIVE")' 2>/dev/null | grep -E "^(DONE_|ALIVE)" | tail -n 1 || echo "RETRY")
  if [[ "${STATUS}" == "DONE_0" ]]; then
    JOB_FINAL_RC="0"
    break
  elif [[ "${STATUS}" == DONE_* ]]; then
    JOB_FINAL_RC="${STATUS#DONE_}"
    echo "[launcher] ERROR: Remote job failed (status=${STATUS}); attempting partial artifact download..." >&2
    break
  fi
  echo "[launcher] Attacher disconnected or job still running (attempt ${attempt}, status=${STATUS}); re-attaching in 6s..."
  sleep 6
done

download_artifacts() {
  echo "[launcher] Downloading artifacts from ${REMOTE_OUT} -> ${LOCAL_OUT}..."
  colab exec -s "${SESSION}" --timeout 0 <<PYEOF
import os, tarfile
exclude_pt = "${EXCLUDE_PT_DOWNLOAD:-0}" == "1"
def _filt(ti):
    if exclude_pt and ti.name.endswith((".pt", ".pth", ".ckpt")):
        return None
    return ti
if os.path.exists("${REMOTE_OUT}"):
    # Fast uncompressed tar (avoids gzip CPU timeout on large artifacts)
    out_tar = "/content/job_artifacts.tar"
    with tarfile.open(out_tar, "w") as tf:
        tf.add("${REMOTE_OUT}", arcname=".", filter=_filt)
    print("Packed /content/job_artifacts.tar:", round(os.path.getsize(out_tar) / 1e6, 2), "MB", flush=True)
PYEOF
  if colab download -s "${SESSION}" /content/job_artifacts.tar "${LOCAL_OUT}/job_artifacts.tar"; then
    tar -xf "${LOCAL_OUT}/job_artifacts.tar" -C "${LOCAL_OUT}"
    rm -f "${LOCAL_OUT}/job_artifacts.tar"
    echo "[launcher] Local artifacts saved in ${LOCAL_OUT}"
    return 0
  fi
  return 1
}

if [[ "${JOB_FINAL_RC}" == "0" ]]; then
  download_artifacts
else
  download_artifacts || true
  echo "[launcher] ERROR: Remote job failed (status=${JOB_FINAL_RC})." >&2
  if [[ "${JOB_FINAL_RC}" =~ ^[0-9]+$ ]] && (( JOB_FINAL_RC > 0 )); then
    exit "${JOB_FINAL_RC}"
  fi
  exit 1
fi
echo "[launcher] Done! Local artifacts saved in ${LOCAL_OUT}"
