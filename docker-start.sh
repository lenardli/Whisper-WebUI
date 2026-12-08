#!/bin/bash

set -euo pipefail

# Load .env from project root if present (HF_TOKEN, SSL_HOST, ...).
if [ -f ./.env ]; then
  # shellcheck disable=SC1091
  set -a
  source ./.env
  set +a
fi

if [ -z "${HF_TOKEN:-}" ]; then
  echo "Warning: HF_TOKEN is not set."
  echo "Long audio (>25s) with GigaAM needs access to pyannote/segmentation-3.0."
  echo "Create a token at https://huggingface.co/settings/tokens"
  echo "Accept terms at https://huggingface.co/pyannote/segmentation-3.0"
  echo "Then: export HF_TOKEN=hf_xxx  OR  put HF_TOKEN=hf_xxx into ./.env"
fi

# Prefer --gpus all (mounts libcuda + driver userspace). Raw --device alone
# exposes /dev/nvidia* but torch still fails with "Found no NVIDIA driver".
GPU_ARGS=()
if [ -e /dev/nvidia0 ]; then
  if sudo docker run --help 2>/dev/null | grep -q -- '--gpus'; then
    echo "Using Docker --gpus all"
    GPU_ARGS=(--gpus all)
  else
    echo "Passing host NVIDIA devices into the container (fallback)"
    GPU_ARGS=(
      --device /dev/nvidiactl
      --device /dev/nvidia-uvm
      --security-opt=label=disable
    )
    [ -e /dev/nvidia-uvm-tools ] && GPU_ARGS+=(--device /dev/nvidia-uvm-tools)
    for dev in /dev/nvidia[0-9]*; do
      [ -e "$dev" ] && GPU_ARGS+=(--device "$dev")
    done
  fi
else
  echo "Warning: /dev/nvidia0 not found. Container will run on CPU."
fi

# Detect host LAN IPs for certificate SAN. Override via SSL_HOST in .env if needed.
detect_ssl_hosts() {
  if [ -n "${SSL_HOST:-}" ]; then
    printf '%s' "$SSL_HOST"
    return
  fi

  local ips=""
  # Prefer IP of the default route interface.
  if command -v ip >/dev/null 2>&1; then
    ips="$(ip -4 route get 1.1.1.1 2>/dev/null | awk '{for (i = 1; i <= NF; i++) if ($i == "src") { print $(i + 1); exit }}' || true)"
  fi
  # Add all non-loopback IPv4 addresses from the host.
  if command -v hostname >/dev/null 2>&1; then
    for ip in $(hostname -I 2>/dev/null || true); do
      case "$ip" in
        127.*|"") continue ;;
        *:* ) continue ;; # skip IPv6 here
        *)
          case ",$ips," in
            *",$ip,"*) ;;
            *) ips="${ips:+$ips,}$ip" ;;
          esac
          ;;
      esac
    done
  fi
  printf '%s' "${ips:-localhost}"
}

SSL_HOST="$(detect_ssl_hosts)"
echo "SSL_HOST=${SSL_HOST}"

# Rebuild when Dockerfile/app code changes. Comment out for faster restarts.
sudo docker build -t whisper-giga-app .
sudo docker rm -f whisper-container 2>/dev/null || true
# Publish host:7860 -> container:7860 (Gradio listens on 7860 inside).
sudo docker run -dit \
  -p 7860:7860 \
  --name whisper-container \
  "${GPU_ARGS[@]}" \
  -e NVIDIA_VISIBLE_DEVICES=all \
  -e NVIDIA_DRIVER_CAPABILITIES=compute,utility \
  -e HF_TOKEN="${HF_TOKEN:-}" \
  -e HUGGINGFACE_HUB_TOKEN="${HF_TOKEN:-}" \
  -e SSL_HOST="${SSL_HOST}" \
  -e WHISPER_RT_MAX_PARALLEL="${WHISPER_RT_MAX_PARALLEL:-1}" \
  -e WHISPER_RT_SESSION_TTL="${WHISPER_RT_SESSION_TTL:-1800}" \
  -v ./outputs/:/Whisper-WebUI/outputs \
  -v ./models/:/Whisper-WebUI/models \
  -v ./configs/:/Whisper-WebUI/configs \
  whisper-giga-app

echo "UI:"
IFS=',' read -r -a _ssl_hosts <<< "${SSL_HOST}"
for host in "${_ssl_hosts[@]}"; do
  echo "  https://${host}:7860"
done

