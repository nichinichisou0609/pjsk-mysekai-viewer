from __future__ import annotations

from typing import Any


class GameApiError(RuntimeError):
    def __init__(self, message: str, status_code: int = 502):
        super().__init__(message)
        self.status_code = int(status_code)


class GameApiClient:
    def __init__(self, target_home_url: str):
        required = ("{region}", "{target_user_id}")
        missing = [placeholder for placeholder in required if placeholder not in target_home_url]
        if missing:
            raise ValueError(
                "game_api.target_home_url is missing placeholders: "
                + ", ".join(missing)
            )
        self.target_home_url = target_home_url

    async def fetch_target_home(
        self, client: Any, *, region: str, target_user_id: str
    ) -> dict[str, Any]:
        try:
            url = self.target_home_url.format(
                region=region,
                target_user_id=target_user_id,
            )
            response = await client.get(url, timeout=60)
        except Exception as exc:
            raise GameApiError(f"cannot connect to game API: {exc}") from exc
        if response.status_code != 200:
            detail = response.text[:500]
            raise GameApiError(
                f"game API returned HTTP {response.status_code}: {detail}",
                response.status_code,
            )
        try:
            value = response.json()
        except ValueError as exc:
            raise GameApiError("game API returned invalid JSON") from exc
        if not isinstance(value, dict):
            raise GameApiError("game API response is not an object")
        return value
