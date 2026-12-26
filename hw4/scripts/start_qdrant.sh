#!/usr/bin/env bash
# Start Qdrant in Docker and wait until it accepts requests.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

docker compose up -d
for _ in {1..60}; do
    if curl --silent --fail --output /dev/null http://localhost:6333/readyz; then
        echo "Qdrant is ready: http://localhost:6333/dashboard"
        exit 0
    fi
    sleep 1
done
echo "Qdrant has not started in 60 s, see 'docker compose logs qdrant'" >&2
exit 1
