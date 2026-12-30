#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

set -euo pipefail
umask 077
mkdir -p /run/sshd /root/.ssh
chmod 700 /root/.ssh
if [[ -n ${PUBLIC_KEY:-} ]]; then
  [[ $PUBLIC_KEY == ssh-* ]] || { echo 'invalid public SSH key' >&2; exit 1; }
  printf '%s\n' "$PUBLIC_KEY" > /root/.ssh/authorized_keys
  chmod 600 /root/.ssh/authorized_keys
fi
cat > /etc/ssh/sshd_config.d/parse35.conf <<'EOF'
PasswordAuthentication no
KbdInteractiveAuthentication no
PermitRootLogin prohibit-password
PubkeyAuthentication yes
X11Forwarding no
AllowTcpForwarding no
PermitTunnel no
EOF
unset RUNPOD_API_KEY PUBLIC_KEY
exec /usr/sbin/sshd -D -e
