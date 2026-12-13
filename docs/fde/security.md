# Security and data handling

- **Data stored:** the catalogue (public song metadata) and, if enabled, feedback events: tenant, a pseudonymous session ID (validated to letters, digits, `-` and `_`, so emails are rejected), event type, track ID and time. No names, emails, IP addresses or listening histories of real people are stored by the API.
- **Secrets:** only in environment variables or provider secret stores (Hugging Face Space secrets, GitHub Actions secrets). `.env` is git-ignored; `.env.example` contains placeholders only; `detect-secrets` runs in pre-commit.
- **AuthN/Z:** read endpoints are public and rate-limited per IP. Admin routes (`/v1/admin/*`, `/v1/events`) require `X-API-Key`, compared in constant time. With no key configured, admin routes are disabled.
- **Input validation:** every parameter is bounded (Pydantic). Track IDs match `^[A-Za-z0-9_-]{1,64}$`. Unknown request fields are rejected. CSV export escapes spreadsheet formulas.
- **LLM safety:** the model only fills a fixed schema; song titles in it are search queries; returned IDs always come from the catalogue (tested with injection prompts). There is a spend cap and caching, and the rule parser takes over on any failure.
- **Supply chain:** `uv.lock` and `package-lock.json` pin dependencies; Trivy scans the image in CI and fails on fixable critical/high CVEs. The image runs as UID 1000 on a read-only filesystem in Compose.
- **Bundle integrity:** it is downloaded over HTTPS, verified against `BUNDLE_SHA256`, and extracted with Python's `data` filter (blocks path traversal and links).
- **Licensing:** the Kaggle-derived bundle is not redistributed publicly (see the deployment guide).
