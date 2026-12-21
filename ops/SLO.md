# Resume agent — SLO and operations

## Service level objectives

| What | Target | How measured |
|---|---|---|
| Availability | **99.5%** per 30 days (≈3.6 h error budget) | `ops/probe.py` every minute from the NUC (Mac, Hermes cron `d9ff60727a83`), log `~/Library/Logs/resume-probe/uptime.jsonl`, mirrored to the VPS at `/var/log/resume-probe/nuc-mirror.jsonl`. HTTPS GET `https://yangresume.work/_stcore/health`, 2xx within 10 s. GitHub Actions `uptime.yml` is a coarse second opinion (its free cron fires every few hours) |
| Health latency | p95 < 2 s | same probe, `ms` field |
| Chat turn latency | p95 < 20 s | `sessions.jsonl` `elapsed_ms` |
| Answer honesty | 0 unverified claims served | `response_verifier` gate + nightly eval sweep `0223bef4c9ba` |

A probe counts as failed on any non-2xx status, timeout, or connection error. A run that
GitHub never schedules does not count (it is a missed sample, not downtime).

## Alerting

- Probe (NUC): 3 consecutive failed probes → one email via SMTP; recovery email on the first success after a trip.
- Dead-man (VPS): cron `run_deadman.sh` every minute reads the mirrored probe log; if the newest mirrored sample is older than 420 s (NUC off / home internet down / probe broken) → one alert email, plus a recovery email when it resumes.
- GitHub failed-run email as backup.

## Known facts (Dec 2026)

- Host (since 2026-12-20): VPS `probe.yangresume.work` (2 GB RAM, 2 vCPU, Ubuntu 24.04). App at `/opt/resume-agent` under systemd `resume-agent` on 127.0.0.1:8501; Cloudflare tunnel `yangresume.work` runs on the same VPS as systemd `cloudflared-resume` (config `/etc/cloudflared/config.yml`, tunnel id 6c6245c4-bc3e-4f08-aaeb-e13e892b3ab1).
- The Mac (NUC, iMac16,1, 16 GB) is now the monitor host: every-minute probe + its alert email, plus the cold standby below. Its old launchd app/tunnel/watchdog/digest agents are disabled (`*.disabled-vps-20261220` in `/Library/LaunchDaemons` and `~/Library/LaunchAgents`), the ngrok agent is not loaded, the Tailscale funnel on 443 is off (8443 dashboard funnel still on).
- Session logs live on the VPS under `/root/Library/Logs/resume-agent/` (`sessions.jsonl`, `access-requests.jsonl`, `query-counts.json`, ...); digest emails are sent by `resume-agent-digest.timer` on the VPS every 15 min.
- Cold standby (NUC): `~/scripts/resume-probe/standby.py`, run from the probe tick. 3 consecutive failed public probes → starts the local app (`~/projects/resume-agent/.venv/bin/streamlit` on 8501) plus a cloudflared connector (same tunnel id), pids in `~/Library/Logs/resume-probe/standby-state.json`; once ssh to the VPS and its loopback health answer, it stops both. Logs: `~/Library/Logs/resume-probe/standby.log`, `standby-app.log`, `standby-cloudflared.log`. Limits: home power/internet; data is as of the local checkout/last pull; while the VPS connector is still registered a partial share of requests can still hit it.
- Deploy: push to master → GitHub Actions `eval` → `deploy` on the Mac's self-hosted runner: rsync the canonical checkout to `probe:/opt/resume-agent`, `chown`, `systemctl restart resume-agent`, check `https://yangresume.work/_stcore/health`.
- `ops/uptime.jsonl` is a symlink to the NUC probe log (`~/Library/Logs/resume-probe/uptime.jsonl`); it merges the old VPS-probe lines (Dec 19 07:30Z → Dec 21 03:15Z) with the NUC lines from Dec 21 03:13Z.
- The probe MUST send a User-Agent: plain urllib gets 403 from Cloudflare (found Dec 17).
- Watchdog restarts do not equal downtime; the probe log is the authoritative uptime record.

## Runbook

1. **Probe failing, app process up** → `ssh probe 'journalctl -u resume-agent -n 50'`; `ssh probe 'systemctl restart resume-agent'`.
2. **Tunnel down** → `ssh probe 'systemctl restart cloudflared-resume; journalctl -u cloudflared-resume -n 50'`; config `/etc/cloudflared/config.yml` on the VPS.
3. **Model 429 / provider down** → app falls back opencode → Gemini free tier (gemini-2.5-flash, Google AI Studio) → OpenRouter free → OpenRouter paid (`get_llm`); keys in `/opt/resume-agent/.streamlit/secrets.toml` on the VPS. (`GEMINI_API_KEY` is an unpaid-quota key: Google may use submitted content to improve products.)
4. **VPS down** → the NUC cold standby starts after 3 failed minute probes (`tail ~/Library/Logs/resume-probe/standby.log`); it stops itself when the VPS is healthy again. Manual stop: kill the pids in `standby-state.json`, delete the file. The probe alerts after 3 failures if standby can't cover.
5. **No alerts and no data** → the VPS dead-man emails when the NUC mirror goes stale.
6. **Recovery check** → `python3 ops/slo_report.py ops/uptime.jsonl --days=1`.
7. **Deploy code** → push to master (CI rsync + restart), or manual: rsync + `ssh probe 'systemctl restart resume-agent'`.
