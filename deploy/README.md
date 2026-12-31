# GeoProbe host operations

Tailscale Funnel terminates public HTTPS and sends traffic to Caddy on `127.0.0.1:8081`. Caddy requires a password, caps request bodies at 11 MiB, blocks cross-site POSTs and hides the FastAPI documentation. The backend listens on `127.0.0.1:8000`. Keep Funnel pointed at Caddy when changing the deployment.

The `systemd/` units assume the Node, Caddy and Tailscale binaries are under `~/.local/share/geoprobe-host`. The `current` symlink in that directory selects the backend release. The Caddyfile and hashed accounts file are under `~/.config/geoprobe-host`. The accounts file is private to the host user and has one `username hash` entry per line.

## Rotate the demo password

Run the following on the host. Caddy prompts for the new password. Store the resulting hash next to the username in `accounts.caddy`, then restart `geoprobe-proxy.service`. Keep the plaintext password out of Git and terminal command arguments.

```sh
~/.local/share/geoprobe-host/caddy hash-password --algorithm argon2id
systemctl --user restart geoprobe-proxy.service
```

## CI and deployment

GitHub Actions builds GeoProbe, checks dependencies and validates the predictions from the repository's demo image. The host's `geoprobe-deploy.timer` polls GitHub every ten minutes. Deployment requires a successful push run of `ci.yml` for the exact current `main` commit in `Le-Anh-Duy/geoprobe`. Branches and pull requests can run CI without triggering deployment.

The host stages each eligible commit with its own Python environment and runs the sample prediction offline. It then switches the `current` symlink and checks the live backend. A failed restart or health check returns to the previous release. The host keeps the current and previous managed releases. The host's deploy script and systemd configuration are installed separately from application releases.

```sh
systemctl --user list-timers geoprobe-deploy.timer
systemctl --user start geoprobe-deploy.service
journalctl --user -u geoprobe-deploy.service -n 60
```

For a manual rollback, pause the timer and confirm that `previous` points to the intended release first.

```sh
systemctl --user stop geoprobe-deploy.timer geoprobe-deploy.service
cd ~/.local/share/geoprobe-host
readlink -e previous
ln -sfn "$(readlink -e previous)" current
systemctl --user restart geoprobe-host-web.service
```

These user services start with the host user's systemd session. Starting them at boot before the user logs in requires systemd lingering for that user.
