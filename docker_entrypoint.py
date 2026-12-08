#!/usr/bin/env python3
"""Generate TLS cert with SAN for LAN host(s), then start the app."""
from __future__ import annotations

import ipaddress
import os
import subprocess
import sys
from typing import List


def _is_ip(value: str) -> bool:
    try:
        ipaddress.ip_address(value)
        return True
    except ValueError:
        return False


def _unique(items: List[str]) -> List[str]:
    seen = set()
    result = []
    for item in items:
        if item and item not in seen:
            seen.add(item)
            result.append(item)
    return result


def discover_hosts() -> List[str]:
    """
    Prefer SSL_HOST from the environment (set by docker-start.sh on the host).
    Supports a single value or comma-separated list.
    Falls back to non-loopback addresses visible inside the container.
    """
    hosts: List[str] = []
    env_hosts = os.environ.get("SSL_HOST", "").strip()
    if env_hosts:
        hosts.extend(part.strip() for part in env_hosts.split(",") if part.strip())

    try:
        output = subprocess.check_output(["hostname", "-I"], text=True, stderr=subprocess.DEVNULL)
        for part in output.split():
            if _is_ip(part) and not part.startswith("127."):
                hosts.append(part)
    except (OSError, subprocess.CalledProcessError):
        pass

    hosts = _unique(hosts)
    return hosts or ["localhost"]


def ensure_certs(hosts: List[str]) -> tuple[str, str]:
    cert_file = "cert.pem"
    key_file = "key.pem"
    marker_file = "cert.pem.host"
    marker_value = ",".join(hosts)

    current = ""
    if os.path.isfile(marker_file):
        with open(marker_file, encoding="utf-8") as fh:
            current = fh.read().strip()

    need_generate = (
        not os.path.isfile(cert_file)
        or not os.path.isfile(key_file)
        or current != marker_value
    )
    if not need_generate:
        return cert_file, key_file

    primary = hosts[0]
    san_parts = ["DNS:localhost", "IP:127.0.0.1"]
    for host in hosts:
        if _is_ip(host):
            san_parts.append(f"IP:{host}")
        else:
            san_parts.append(f"DNS:{host}")
    san_parts = _unique(san_parts)
    san = ",".join(san_parts)

    print(f"Generating TLS certificate for CN={primary}; SAN={san}")
    subprocess.run(
        [
            "openssl", "req", "-x509", "-newkey", "rsa:4096",
            "-keyout", key_file,
            "-out", cert_file,
            "-days", "825",
            "-nodes",
            "-subj", f"/CN={primary}",
            "-addext", f"subjectAltName={san}",
            "-addext", "basicConstraints=critical,CA:FALSE",
            "-addext", "keyUsage=critical,digitalSignature,keyEncipherment",
            "-addext", "extendedKeyUsage=serverAuth",
        ],
        check=True,
    )
    with open(marker_file, "w", encoding="utf-8") as fh:
        fh.write(marker_value)
    return cert_file, key_file


def main() -> int:
    hosts = discover_hosts()
    cert_file, key_file = ensure_certs(hosts)

    cmd = [
        sys.executable, "app.py",
        "--server_name", "0.0.0.0",
        "--server_port", "7860",
        "--inbrowser", "False",
        "--ssl_certfile", cert_file,
        "--ssl_keyfile", key_file,
        "--ssl_verify", "False",
    ]
    print("Open UI (inside container; host may remap the port):")
    for host in hosts:
        print(f"  https://{host}:7860")
    os.execvp(cmd[0], cmd)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
