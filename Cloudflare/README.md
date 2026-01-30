# ViewerDBX Credibility Learning Scheduler - Cloudflare Worker

## Overview

This Cloudflare Worker runs every 48 hours to:
1. Fetch latest external rankings (FlixPatrol, IMDB, RT)
2. Compare against ViewerDBX predictions
3. Calculate and apply weight adjustments
4. Store learning history for audit

## Deployment

### Prerequisites
- Cloudflare account with Workers enabled
- Wrangler CLI installed: `npm install -g wrangler`
- R2 bucket created: `viewerdbx-credibility`
- KV namespace created: `viewerdbx_credibility_state`

### Setup

1. Login to Cloudflare:
```bash
wrangler login
```

2. Create R2 bucket:
```bash
wrangler r2 bucket create viewerdbx-credibility
```

3. Create KV namespace:
```bash
wrangler kv:namespace create CREDIBILITY_STATE
# Copy the ID to wrangler.toml
```

4. Set secrets:
```bash
wrangler secret put FLIXPATROL_API_KEY
wrangler secret put OMDB_API_KEY
wrangler secret put API_SECRET
```

5. Upload initial data to R2:
```bash
# From the Credibility folder
wrangler r2 object put viewerdbx-credibility/external/flixpatrol_top100_tv.json --file=External/flixpatrol_top100_tv.json
wrangler r2 object put viewerdbx-credibility/viewerdbx/viewerdbx_top100_tv.json --file=ViewerDBX/viewerdbx_top100_tv.json
```

6. Deploy:
```bash
wrangler deploy
```

### Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/status` | GET | Current status and last run info |
| `/weights` | GET | Current learned weights |
| `/health` | GET | Health check |
| `/run` | POST | Manual trigger (requires Bearer auth) |

### Cron Schedule

The worker runs automatically at:
- **Schedule**: Every 48 hours at 2:00 AM UTC
- **Cron expression**: `0 2 */2 * *`

### Monitoring

View logs:
```bash
wrangler tail
```

Check status:
```bash
curl https://viewerdbx-credibility-scheduler.<your-subdomain>.workers.dev/status
```

### Integration with Local System

The local scheduler (`scheduler_local.py`) and Cloudflare Worker work together:
- Local: Processes full BFD database, runs ML inference
- Cloudflare: Lightweight monitoring, external data fetching, weight updates

Sync learned weights to local:
```bash
curl https://viewerdbx-credibility-scheduler.<your-subdomain>.workers.dev/weights > Credibility/Engine/LEARNED_WEIGHTS.json
```

## Files

| File | Purpose |
|------|---------|
| `wrangler.toml` | Cloudflare Worker configuration |
| `src/worker.js` | Main worker code |
| `package.json` | Node.js dependencies |

## Version History

| Version | Date | Changes |
|---------|------|---------|
| 1.0.0 | 2026-01-17 | Initial release |

---

*ViewerDBX Credibility System v1.0*
