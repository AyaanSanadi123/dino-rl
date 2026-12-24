#!/usr/bin/env bash
set -euo pipefail

echo "==> Installing Docker Engine & Compose plugin..."
sudo apt-get update -y
sudo apt-get install -y ca-certificates curl
curl -fsSL https://get.docker.com | sudo sh
sudo usermod -aG docker "$USER"

echo "==> Setting up /opt/dino-rl..."
sudo mkdir -p /opt/dino-rl/models
sudo chown -R "$USER:$USER" /opt/dino-rl

curl -fsSL https://raw.githubusercontent.com/AyaanSanadi123/dino-rl/main/deploy/docker-compose.prod.yml \
  -o /opt/dino-rl/docker-compose.yml

if [ ! -f /opt/dino-rl/.env ]; then
  cat <<'EOF' > /opt/dino-rl/.env
DINO_MODE=both
DINO_MODEL_PATH=/app/models/best_model.npz
DINO_HF_REPO=AyaanSanadi1234/dino-rl-ppo
DINO_RETRAIN_EVERY=50
DINO_COOLDOWN_BASE_MIN=15
DINO_COOLDOWN_MAX_MIN=360
DINO_GH_REPO=AyaanSanadi123/dino-rl
DINO_GH_TOKEN=
DINO_RELOAD_SECRET=
DINO_FPS=60
EOF
  chmod 600 /opt/dino-rl/.env
  echo "==> Created /opt/dino-rl/.env (edit it to add DINO_GH_TOKEN and DINO_RELOAD_SECRET)"
fi

echo "==> Setup complete! Next:"
echo "  1. Edit /opt/dino-rl/.env (add DINO_GH_TOKEN & DINO_RELOAD_SECRET)"
echo "  2. Run: cd /opt/dino-rl && sudo docker compose up -d"
