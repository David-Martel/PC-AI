#!/usr/bin/env bash
# Install a long-lived Claude Code OAuth token (`claude setup-token` output) as the login of the
# merge autopilot's claude reviewer on a Linux/WSL host.
#
# Why a credentials file and not CLAUDE_CODE_OAUTH_TOKEN: the autopilot runs every reviewer with
# reviewer_env(), which drops each variable matching SECRET_ENV (TOKEN, AUTH, ...), and with
# --setting-sources "", so neither an env token nor an apiKeyHelper reaches `claude`. The CLI does
# read a setup-token stored as claudeAiOauth.accessToken in <config dir>/.credentials.json
# (checked 2026-11-30 on claude 2.1.311 Linux and Windows: `auth status` reports loggedIn and the
# API receives the token).
#
# The token arrives on stdin only, never in argv or the environment, and is never printed.
#
# Usage: <token on stdin> install-claude-reviewer-token.sh [--config-dir DIR] [--issued YYYY-MM-DD]
#                                                          [--verify] [--service] [--dry-run]
#   --config-dir  directory to hold .credentials.json (default: $HOME/.config/merge-autopilot/claude-reviewer,
#                 which the service reads through CLAUDE_CONFIG_DIR, see claude-reviewer.conf)
#   --issued      the token's issue date; expiresAt is set to issued + 365 days (default: today)
#   --verify      run `claude auth status` and one reviewer-shaped prompt under env -i afterwards
#   --service     install the merge-autopilot.service drop-in that sets CLAUDE_CONFIG_DIR, daemon-reload,
#                 and request a DRAIN restart (only after --verify passed, when both are given)
#   --dry-run     validate the token shape and print what would change; write nothing
#   --check [--config-dir DIR]  print the days left on the stored token; exit 6 under 30 days
#                 (must be the first argument; reads no stdin)
#
# Docs: PC-AI docs/usb4/fleet-storage.md#claude-reviewer-login-on-dtm-work
set -euo pipefail

config_dir="$HOME/.config/merge-autopilot/claude-reviewer"
issued="$(date -u +%Y-%m-%d)"
verify=0
dry_run=0
service=0
while [ $# -gt 0 ]; do
  case "$1" in
    --check)
      # Days until the stored token's expiresAt; exit 6 when fewer than 30 remain. A setup-token is
      # never refreshed, so this date is the only expiry signal. No stdin is read.
      shift
      [ "${1:-}" = "--config-dir" ] && config_dir="$2"
      CREDS="$config_dir/.credentials.json" python3 - <<'PY'
import json, os, sys, time
with open(os.environ["CREDS"], encoding="utf-8") as fh:
    exp = (json.load(fh).get("claudeAiOauth") or {}).get("expiresAt") or 0
days = int((exp / 1000 - time.time()) // 86400)
print(f"claude reviewer token: {days} days left (expiresAt {time.strftime('%Y-%m-%d', time.gmtime(exp / 1000))})")
sys.exit(6 if days < 30 else 0)
PY
      exit $? ;;
    --service) service=1; shift ;;
    --config-dir) config_dir="$2"; shift 2 ;;
    --issued) issued="$2"; shift 2 ;;
    --verify) verify=1; shift ;;
    --dry-run) dry_run=1; shift ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

# Read the whole of stdin and strip CR/LF: PowerShell pipes append CRLF, and a token carrying it gets a 401.
token="$(cat | tr -d '\r\n')"
case "$token" in
  sk-ant-oat01-*) ;;
  *) echo "refused: stdin is not a Claude Code OAuth token (expected the sk-ant-oat01- shape)" >&2; exit 3 ;;
esac
if [ "${#token}" -lt 90 ] || [ "${#token}" -gt 200 ]; then
  echo "refused: token length ${#token} is outside 90..200" >&2
  exit 3
fi

expires_ms="$(date -u -d "$issued + 365 days" +%s)000"
creds="$config_dir/.credentials.json"
echo "config dir: $config_dir"
echo "token: sk-ant-oat01 shape, length ${#token}; expiresAt $(date -u -d "@${expires_ms%000}" +%Y-%m-%dT%H:%M:%SZ)"
if [ "$dry_run" = 1 ]; then
  echo "dry run: no file written"
  exit 0
fi

umask 077
mkdir -p "$config_dir"
chmod 700 "$config_dir"
# Merge: replace claudeAiOauth only and keep every other key (mcpOAuth in a shared ~/.claude).
# The previous file is kept once as .credentials.json.bak (no dated names, workspace naming rule).
TOKEN="$token" EXPIRES_MS="$expires_ms" CREDS="$creds" python3 - <<'PY'
import json, os, shutil, tempfile
path = os.environ["CREDS"]
data = {}
if os.path.exists(path):
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    shutil.copy2(path, path + ".bak")
    os.chmod(path + ".bak", 0o600)
data["claudeAiOauth"] = {
    "accessToken": os.environ["TOKEN"],
    "refreshToken": None,
    "expiresAt": int(os.environ["EXPIRES_MS"]),
    "scopes": ["user:inference"],
    "subscriptionType": None,
}
fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), prefix=".credentials.", suffix=".tmp")
with os.fdopen(fd, "w", encoding="utf-8") as fh:
    json.dump(data, fh)
os.chmod(tmp, 0o600)
os.replace(tmp, path)
print("wrote", path, "keys:", sorted(data))
PY
unset token

if [ "$verify" = 1 ]; then
  # Same shape as the service: a bare environment with the unit's PATH, and the reviewer's flags.
  run() {
    env -i HOME="$HOME" PATH="$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin" CLAUDE_CONFIG_DIR="$config_dir" "$@"
  }
  run claude auth status | grep -E '"loggedIn"|"authMethod"'
  # The CLI can exit 0 on a 401 (seen on Linux 2.1.311), so the answer itself is the check.
  answer="$(echo 'Reply with exactly: OK' | run claude -p --permission-mode dontAsk --tools "Read,Grep,Glob" \
    --max-turns 2 --strict-mcp-config --setting-sources "" --no-session-persistence --output-format text 2>&1 || true)"
  if [ "$(printf '%s' "$answer" | tr -d '[:space:]')" != "OK" ]; then
    echo "verify FAILED: ${answer:0:300}" >&2
    exit 4
  fi
  echo "verify ok: the reviewer-shaped prompt answered OK"
fi

if [ "$service" = 1 ]; then
  # Point merge-autopilot.service at the dedicated config dir. CLAUDE_CONFIG_DIR does not match the
  # autopilot's SECRET_ENV filter, so it reaches the reviewer. Then DRAIN, not restart: the autopilot
  # lets running reviews finish, removes DRAIN and exits 75, and Restart=on-failure starts it again.
  dropin_dir="$HOME/.config/systemd/user/merge-autopilot.service.d"
  mkdir -p "$dropin_dir"
  printf '[Service]\n# Claude reviewer login: PC-AI Tools/SystemScripts/install-claude-reviewer-token.sh\nEnvironment=CLAUDE_CONFIG_DIR=%s\n' \
    "$config_dir" > "$dropin_dir/claude-reviewer.conf"
  systemctl --user daemon-reload
  if systemctl --user show merge-autopilot.service -p Environment | grep -q "CLAUDE_CONFIG_DIR=$config_dir"; then
    touch "$HOME/.local/state/merge-autopilot/DRAIN"
    echo "drop-in installed; DRAIN requested (the service restarts once its running reviews finish)"
  else
    echo "drop-in not visible in the unit's Environment; DRAIN not requested" >&2
    exit 5
  fi
fi
