# GeoProbe host operations

Tailscale Funnel terminates public HTTPS and sends traffic to Caddy on `127.0.0.1:8081`. Anyone with the URL can use GeoProbe. Caddy caps request bodies at 11 MiB, blocks cross-site POSTs and hides the FastAPI documentation. The backend listens on `127.0.0.1:8000`. In public host mode it accepts up to three concurrent POSTs and rejects images over 24 megapixels. Keep Funnel pointed at Caddy when changing the deployment.

The `systemd/` units assume the Node, Caddy and Tailscale binaries are under `~/.local/share/geoprobe-host`. The `current` symlink in that directory selects the backend release. The Caddyfile is at `~/.config/geoprobe-host/Caddyfile`.

## Saved runs

Runs saved on the page are in `~/.local/share/geoprobe-host/history`, outside the releases, so deployments do not touch them. Everyone who opens the public page can see, add and delete them. GPS position and other metadata are removed from stored images.

The folder holds at most 200 runs and 2 GB, deleted runs included. Deleting a run on the page only moves it to `deleted/`; move it back to restore it, without a restart:

```sh
cd ~/.local/share/geoprobe-host/history
ls -lt deleted
mv deleted/1799000000000 .
```

Empty `deleted/` by hand when the page says that the history has no space left.

## CI and deployment

GitHub Actions builds GeoProbe, checks dependencies and validates the predictions from the repository's demo image. The host's `geoprobe-deploy.timer` polls GitHub every ten minutes. Deployment requires a successful push run of `ci.yml` for the exact current `main` commit in `Le-Anh-Duy/geoprobe`. Branches and pull requests can run CI without triggering deployment.

Anyone who can merge or push to `main` can change code that runs under the host user's account, including the CI workflow that approves it. Repository administrators should restrict direct pushes and require reviews for `main` if more collaborators get write access.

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
