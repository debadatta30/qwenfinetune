#!/bin/bash
# ═══════════════════════════════════════════════════════════════
# setup_server.sh — Run ONCE after first SSH into A100 server
# ═══════════════════════════════════════════════════════════════
set -e

echo "╔══════════════════════════════════════════╗"
echo "║   A100 Server Setup — Qwen Distillation  ║"
echo "╚══════════════════════════════════════════╝"

# ── 1. System packages ──
echo "▶ [1/6] Updating system..."
sudo apt-get update -qq && sudo apt-get upgrade -y -qq
sudo apt-get install -y -qq \
    curl wget git build-essential \
    python3.11 python3.11-venv python3.11-dev python3-pip \
    nginx certbot python3-certbot-nginx \
    htop tmux screen

# ── 2. Check GPU ──
echo "▶ [2/6] Checking GPU..."
if ! command -v nvidia-smi &> /dev/null; then
    echo "  Installing CUDA drivers..."
    wget -q https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb
    sudo dpkg -i cuda-keyring_1.1-1_all.deb
    sudo apt-get update -qq && sudo apt-get install -y cuda-drivers
    echo "  Reboot required: sudo reboot — then re-run this script"
    exit 0
fi
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# ── 3. Python venv ──
echo "▶ [3/6] Creating Python environment..."
sudo mkdir -p /opt/qwen/{data,output,logs,scripts}
sudo chown -R $USER:$USER /opt/qwen
cd /opt/qwen
python3.11 -m venv venv
source venv/bin/activate
pip install --upgrade pip -q

# ── 4. ML packages ──
echo "▶ [4/6] Installing ML packages (5-10 min)..."
pip install -q torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install -q \
    "transformers>=4.45.0" "accelerate>=0.26.0" \
    "peft>=0.10.0" "trl>=0.8.0" "bitsandbytes>=0.43.0" \
    "datasets>=2.18.0" huggingface_hub sentencepiece protobuf \
    fastapi "uvicorn[standard]" pydantic python-dotenv gpustat

python3 -c "
import torch
print(f'  PyTorch {torch.__version__}')
print(f'  CUDA: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'  GPU: {torch.cuda.get_device_name(0)}')
    print(f'  VRAM: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB')
"

# ── 5. Create .env ──
echo "▶ [5/6] Creating .env config..."
cat > /opt/qwen/.env << 'ENVEOF'
MODEL_PATH=/opt/qwen/output/final-model
USE_4BIT=false
MAX_TOKENS=2048
HOST=127.0.0.1
PORT=8000
API_KEY=CHANGE_THIS_TO_A_STRONG_RANDOM_KEY
HF_TOKEN=
ENVEOF

# ── 6. Systemd service ──
echo "▶ [6/6] Creating systemd service..."
cat > /tmp/qwen-api.service << SVCEOF
[Unit]
Description=Qwen Distilled Model API
After=network.target

[Service]
Type=simple
User=$USER
WorkingDirectory=/opt/qwen
EnvironmentFile=/opt/qwen/.env
ExecStart=/opt/qwen/venv/bin/python /opt/qwen/api_server.py
Restart=always
RestartSec=10
StandardOutput=append:/opt/qwen/logs/api.log
StandardError=append:/opt/qwen/logs/api_error.log
Environment=CUDA_VISIBLE_DEVICES=0

[Install]
WantedBy=multi-user.target
SVCEOF
sudo mv /tmp/qwen-api.service /etc/systemd/system/qwen-api.service
sudo systemctl daemon-reload
sudo systemctl enable qwen-api

echo ""
echo "SETUP COMPLETE"
echo "Next: nano /opt/qwen/.env  — set your API_KEY"
