# Resume agent — SLO and operations

## Service level objectives

| What | Target | How measured |
|---|---|---|
| Availability | **99.5%** per 30 days (≈3.6 h error budget) | `ops/probe.py` every minute from `probe.yangresume.work` (VPS cron), log `/var/log/resume-probe/uptime.jsonl`, HTTPS GET `https://yangresume.work/_stcore/health`, 2xx within 10 s. GitHub Actions `uptime.yml` is a coarse second opinion (its free cron fires every few hours) |
| Health latency | p95 < 2 s | same probe, `ms` field |
| Chat turn latency | p95 < 20 s | `sessions.jsonl` `elapsed_ms` |
| Answer honesty | 0 unverified claims served | `response_verifier` gate + nightly eval sweep `0223bef4c9ba` |

A probe counts as failed on any non-2xx status, timeout, or connection error. A run that
GitHub never schedules does not count (it is a missed sample, not downtime).

## Alerting

- 3 consecutive failed probes → one email via SMTP from the VPS (verified Dec 19 with a fake host: [DOWN] and [UP] both arrived); GitHub failed-run email as backup.
- Recovery email on the first success after a trip.

## Known facts (Dec 2026)

- Host: this Mac (iMac16,1, 16 GB). App on 127.0.0.1:8501 via launchd `com.yang.resume-agent`;
  Cloudflare tunnel `yangresume.work`; Tailscale funnel `yang-resume.tail7e8fff.ts.net`.
- Watchdog (`~/scripts/resume-agent-watchdog.sh`) restarts the app if loopback health fails;
  restart log: 23 app restarts Nov 3–Dec 7, funnel watchdog log 3.1 MB (last write Dec 14).
- The probe MUST send a User-Agent: plain urllib gets 403 from Cloudflare (found Dec 17).
- Watchdog restarts do not equal downtime; the probe log is the authoritative uptime record.

## Runbook

1. **Probe failing, app process up** → check `~/Library/Logs/resume-agent/streamlit*.log`; `launchctl kickstart -k gui/$(id -u)/com.yang.resume-agent`.
2. **Tunnel down** → `launchctl kickstart -k gui/$(id -u)/com.yang.resume-agent-tunnel`; check `~/.cloudflared/config.yml`.
3. **Model 429 / provider down** → app falls back opencode → OpenRouter → Z.AI (`get_llm`); check keys in `.env`.
4. **Mac powered off / asleep** → nothing remote can restart it; this is the single point of failure.
5. **Recovery check** → `python3 ops/slo_report.py uptime.jsonl --days=1`.
