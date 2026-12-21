import re
from pathlib import Path


def test_published_ports_bind_to_localhost_only():
    compose = (Path(__file__).resolve().parent.parent / "docker-compose.yml").read_text()
    ports = re.findall(r'^\s*-\s*"([^"]+:\d+)"\s*(?:#.*)?$', compose, re.M)
    assert ports and all(p.startswith("127.0.0.1:") for p in ports), ports
