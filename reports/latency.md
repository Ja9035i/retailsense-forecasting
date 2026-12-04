# Service response time

Built by `python -m retailsense.serving.latency`. Service running: in Docker on the development laptop. One request at a time from the same computer, so this says nothing about many users at once.

| request | count | p50 ms | p95 ms | slowest ms |
|---|---|---|---|---|
| /forecast (16 days) | 200 | 694 | 732 | 876 |
| /replenish | 200 | 38 | 49 | 53 |
