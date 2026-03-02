#!/bin/bash
# ═══════════════════════════════════════════════════════════════
# server_commands.sh — Daily management cheatsheet
# ═══════════════════════════════════════════════════════════════

# ── GPU monitoring ──────────────────────────────────────────────
gpustat                            # quick: VRAM, utilization, temp
watch -n 2 gpustat                 # live refresh every 2 seconds
nvtop                              # full GPU monitor (htop style)
nvidia-smi                         # detailed GPU info

# ── API service ─────────────────────────────────────────────────
sudo systemctl start   qwen-api    # start
sudo systemctl stop    qwen-api    # stop
sudo systemctl restart qwen-api    # restart (after any changes)
sudo systemctl status  qwen-api    # is it running?
sudo journalctl -u qwen-api -f     # live logs

# ── Log files ───────────────────────────────────────────────────
tail -f  /opt/qwen/logs/api.log
tail -50 /opt/qwen/logs/api_error.log

# ── Test API ────────────────────────────────────────────────────
# Health check
curl http://localhost:8000/health | python3 -m json.tool

# Chat test
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $(grep API_KEY /opt/qwen/.env | cut -d= -f2)" \
  -d '{"messages": [{"role": "user", "content": "Hello!"}]}' \
  | python3 -m json.tool

# Via domain (after Nginx setup)
curl https://api.yourdomain.com/health

# ── VRAM check ──────────────────────────────────────────────────
python3 -c "
import torch
u = torch.cuda.memory_allocated(0)/1e9
t = torch.cuda.get_device_properties(0).total_memory/1e9
print(f'Used:  {u:.1f}GB | Free: {t-u:.1f}GB | Total: {t:.1f}GB')
"

# ── Run distillation (in tmux) ──────────────────────────────────
tmux new -s distill
# inside tmux:
# cd /opt/qwen && source venv/bin/activate && python distill_train.py
# Ctrl+B then D = detach (keeps running)
tmux attach -t distill             # reattach
tmux ls                            # list sessions

# ── Deploy updates ──────────────────────────────────────────────
# After new distillation or code change:
sudo systemctl restart qwen-api

# ── Nginx ───────────────────────────────────────────────────────
sudo nginx -t                      # test config syntax
sudo nginx -s reload               # reload without downtime
sudo tail -f /var/log/nginx/error.log

# ── SSL ─────────────────────────────────────────────────────────
sudo certbot renew --dry-run       # test renewal
sudo certbot renew                 # force renew

# ── Disk space ──────────────────────────────────────────────────
df -h                              # disk usage
du -sh /opt/qwen/*                 # folder sizes
