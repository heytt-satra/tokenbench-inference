"""Check actual scrape, alert provisioning and Grafana datasource connectivity."""

import json
import sys
import time
from urllib.parse import urlencode
from urllib.request import urlopen


def get(url):
    with urlopen(url, timeout=5) as response:
        return json.load(response)


def main():
    end = time.monotonic() + 90
    while time.monotonic() < end:
        try:
            assert get("http://127.0.0.1:8000/ready")["ready"]
            query = urlencode({"query": 'up{job="tokenbench"}'})
            result = get("http://127.0.0.1:9090/api/v1/query?" + query)["data"]["result"]
            assert float(result[0]["value"][1]) == 1
            dashboard = get("http://127.0.0.1:3000/api/dashboards/uid/tokenbench-serving")["dashboard"]
            assert len(dashboard["panels"]) == 8
            proxy = get(
                "http://127.0.0.1:3000/api/datasources/proxy/uid/tokenbench-prom/api/v1/query?" + query
            )
            assert float(proxy["data"]["result"][0]["value"][1]) == 1
            rules = get("http://127.0.0.1:9090/api/v1/rules")["data"]["groups"]
            assert len(rules[0]["rules"]) == 3
            print(
                "Gateway ready; Prometheus target and rules healthy; Grafana serves dashboard and queries its datasource."
            )
            return
        except (OSError, AssertionError, KeyError, IndexError, ValueError) as exc:
            print(type(exc).__name__, file=sys.stderr)
            time.sleep(3)
    raise SystemExit("stack did not become healthy")


if __name__ == "__main__":
    main()
