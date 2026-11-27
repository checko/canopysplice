import pytest
from pydantic import ValidationError

from canopysplice.config import Backend, Model


@pytest.mark.parametrize(
    "host", ["api.provider.example", "192.0.2.1", "[2001:db8::1]", "localhost"]
)
def test_backend_requires_https_unless_host_is_literal_loopback(host):
    with pytest.raises(ValidationError, match="HTTPS"):
        Backend(base_url=f"http://{host}:18080/v1", models=[Model(id="chat")])


@pytest.mark.parametrize(
    "base_url",
    ["http://127.0.0.1:18080", "http://[::1]:18080", "https://api.provider.example/v1"],
)
def test_backend_accepts_loopback_http_or_remote_https(base_url):
    backend = Backend(base_url=base_url, models=[Model(id="chat")])
    assert backend.base_url == base_url
