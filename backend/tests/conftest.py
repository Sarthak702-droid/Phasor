import pytest
from httpx import ASGITransport, AsyncClient

from app.main import app


@pytest.fixture
async def anon_client():
    """Unauthenticated client (for 401/403 assertions)."""
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver") as client:
        yield client


@pytest.fixture
async def api_client():
    """Client authenticated as the seeded OPS_HEAD; tests may override with explicit headers."""
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver") as client:
        r = await client.post("/api/v1/auth/login", json={"username": "ops_head", "password": "phasor123"})
        assert r.status_code == 200, r.text
        client.headers["Authorization"] = f"Bearer {r.json()['access_token']}"
        yield client


@pytest.fixture
def login_headers():
    """`await login_headers(client, "ops_head")` -> Bearer header for a seeded demo user (app.seed.demo_seeder)."""

    async def _login(client: AsyncClient, username: str, password: str = "phasor123") -> dict[str, str]:
        r = await client.post("/api/v1/auth/login", json={"username": username, "password": password})
        assert r.status_code == 200, r.text
        return {"Authorization": f"Bearer {r.json()['access_token']}"}

    return _login
