#!/bin/bash
# ═══════════════════════════════════════════════════════════════
# setup_nginx.sh — HTTPS reverse proxy
# Usage: ./setup_nginx.sh api.yourdomain.com
# Run AFTER distillation is done and API tested locally
# ═══════════════════════════════════════════════════════════════
set -e

DOMAIN=$1
[ -z "$DOMAIN" ] && echo "Usage: ./setup_nginx.sh api.yourdomain.com" && exit 1

echo "Setting up HTTPS for: $DOMAIN"

# Firewall
sudo ufw allow 22/tcp
sudo ufw allow 80/tcp
sudo ufw allow 443/tcp
sudo ufw deny 8000/tcp
sudo ufw --force enable
echo "Firewall configured"

# Nginx config
sudo tee /etc/nginx/sites-available/qwen-api > /dev/null << NGINXEOF
server {
    listen 80;
    server_name $DOMAIN;
    return 301 https://\$host\$request_uri;
}

server {
    listen 443 ssl;
    server_name $DOMAIN;

    ssl_certificate     /etc/letsencrypt/live/$DOMAIN/fullchain.pem;
    ssl_certificate_key /etc/letsencrypt/live/$DOMAIN/privkey.pem;
    include             /etc/letsencrypt/options-ssl-nginx.conf;
    ssl_dhparam         /etc/letsencrypt/ssl-dhparams.pem;

    add_header Access-Control-Allow-Origin "*" always;
    add_header Access-Control-Allow-Methods "GET, POST, OPTIONS" always;
    add_header Access-Control-Allow-Headers "Authorization, Content-Type" always;

    if (\$request_method = OPTIONS) { return 204; }

    client_max_body_size 10M;
    proxy_read_timeout    300s;
    proxy_connect_timeout  60s;
    proxy_send_timeout    300s;

    location / {
        proxy_pass         http://127.0.0.1:8000;
        proxy_http_version 1.1;
        proxy_set_header   Host \$host;
        proxy_set_header   X-Real-IP \$remote_addr;
        proxy_set_header   X-Forwarded-Proto \$scheme;
        proxy_buffering    off;
        proxy_cache        off;
    }
}
NGINXEOF

sudo ln -sf /etc/nginx/sites-available/qwen-api /etc/nginx/sites-enabled/
sudo rm -f /etc/nginx/sites-enabled/default
sudo nginx -t

# SSL cert
sudo certbot --nginx -d $DOMAIN --non-interactive --agree-tos -m admin@$DOMAIN
echo "0 12 * * * /usr/bin/certbot renew --quiet" | sudo crontab -
sudo systemctl restart nginx

echo ""
echo "HTTPS READY"
echo "API live at: https://$DOMAIN"
echo "Test: curl https://$DOMAIN/health"
echo ""
echo "Now set in Lovable env vars:"
echo "VITE_API_URL = https://$DOMAIN"
