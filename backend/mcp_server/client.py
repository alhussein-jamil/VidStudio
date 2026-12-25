"""HTTP client wrapper for the VidStudio FastAPI backend with optional auto-start."""

from __future__ import annotations

import atexit
import mimetypes
import os
import subprocess
import time
from pathlib import Path
from typing import Any

import httpx

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
DEFAULT_API_URL = "http://127.0.0.1:7860"


class VidStudioAPIError(RuntimeError):
    """Raised when the VidStudio backend returns a non-2xx response or cannot be reached."""


def enrich_paths(obj: Any) -> Any:
    """Recursively attach `abs_path` next to any `rel_path` field in API payloads."""
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            out[k] = enrich_paths(v)
        rel = obj.get("rel_path")
        if isinstance(rel, str) and rel and "abs_path" not in out:
            out["abs_path"] = str((ROOT_DIR / rel).resolve())
        return out
    if isinstance(obj, list):
        return [enrich_paths(x) for x in obj]
    return obj


class VidStudioClient:
    """Thread-safe HTTP client targeting the local VidStudio backend."""

    def __init__(
        self,
        base_url: str | None = None,
        autostart: bool | None = None,
        timeout_s: float = 120.0,
    ) -> None:
        raw_url = base_url or os.environ.get("VIDSTUDIO_API_URL") or DEFAULT_API_URL
        self.base_url = raw_url.rstrip("/")
        if autostart is None:
            self.autostart = os.environ.get("VIDSTUDIO_MCP_AUTOSTART", "1") != "0"
        else:
            self.autostart = autostart
        self.timeout_s = timeout_s
        self._http = httpx.Client(timeout=timeout_s)
        self._spawned_proc: subprocess.Popen[bytes] | None = None
        atexit.register(self.close)

    def close(self) -> None:
        try:
            self._http.close()
        except Exception:
            pass
        if self._spawned_proc is not None and self._spawned_proc.poll() is None:
            try:
                self._spawned_proc.terminate()
                self._spawned_proc.wait(timeout=3.0)
            except Exception:
                try:
                    self._spawned_proc.kill()
                except Exception:
                    pass
        self._spawned_proc = None

    def _is_healthy(self) -> bool:
        try:
            r = self._http.get(f"{self.base_url}/api/health", timeout=2.0)
            return r.status_code == 200
        except Exception:
            return False

    def ensure_running(self) -> None:
        if self._is_healthy():
            return
        if not self.autostart:
            raise VidStudioAPIError(
                f"VidStudio backend unreachable at {self.base_url} and autostart is disabled. "
                "Start it with `./launch.sh`."
            )
        uvicorn_bin = ROOT_DIR / ".venv" / "bin" / "uvicorn"
        if not uvicorn_bin.exists():
            raise VidStudioAPIError(f"uvicorn not found at {uvicorn_bin}")

        # Parse host/port from base_url if local
        parsed = httpx.URL(self.base_url)
        host = parsed.host or "127.0.0.1"
        port = str(parsed.port or 7860)
        log_dir = ROOT_DIR / "data" / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        log_file = open(log_dir / "mcp_autostart.log", "ab")

        env = os.environ.copy()
        env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        env.setdefault("TOKENIZERS_PARALLELISM", "false")

        self._spawned_proc = subprocess.Popen(
            [str(uvicorn_bin), "backend.app.main:app", "--host", host, "--port", port],
            cwd=str(ROOT_DIR),
            stdout=log_file,
            stderr=log_file,
            env=env,
        )
        for _ in range(60):
            if self._is_healthy():
                return
            if self._spawned_proc.poll() is not None:
                raise VidStudioAPIError(
                    f"Auto-started VidStudio backend exited with code {self._spawned_proc.returncode}. "
                    f"Check {log_dir / 'mcp_autostart.log'}."
                )
            time.sleep(0.25)
        raise VidStudioAPIError(
            f"Timed out waiting for VidStudio backend at {self.base_url}. "
            f"Check {log_dir / 'mcp_autostart.log'}."
        )

    def request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
        data: dict[str, Any] | None = None,
        files: Any = None,
        timeout_s: float | None = None,
    ) -> Any:
        self.ensure_running()
        url = f"{self.base_url}{path if path.startswith('/') else '/' + path}"
        clean_params = {k: v for k, v in (params or {}).items() if v is not None}
        try:
            r = self._http.request(
                method,
                url,
                params=clean_params or None,
                json=json_body,
                data=data,
                files=files,
                timeout=timeout_s or self.timeout_s,
            )
        except httpx.HTTPError as exc:
            raise VidStudioAPIError(f"HTTP error calling {method} {path}: {exc}") from exc

        if r.status_code >= 400:
            detail = r.text
            try:
                payload = r.json()
                detail = payload.get("detail", detail)
            except Exception:
                pass
            raise VidStudioAPIError(f"{method} {path} failed ({r.status_code}): {detail}")

        if not r.content:
            return {"ok": True}
        return enrich_paths(r.json())

    def get(self, path: str, params: dict[str, Any] | None = None) -> Any:
        return self.request("GET", path, params=params)

    def post(
        self,
        path: str,
        json_body: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
    ) -> Any:
        return self.request("POST", path, params=params, json_body=json_body)

    def patch(self, path: str, json_body: dict[str, Any]) -> Any:
        return self.request("PATCH", path, json_body=json_body)

    def delete(self, path: str) -> Any:
        return self.request("DELETE", path)

    def upload_file(
        self,
        path: str,
        file_path: str,
        *,
        field_name: str = "file",
        form_data: dict[str, Any] | None = None,
    ) -> Any:
        fp = Path(file_path).expanduser().resolve()
        if not fp.is_file():
            raise VidStudioAPIError(f"Local file not found: {fp}")
        mime = mimetypes.guess_type(str(fp))[0] or "application/octet-stream"
        with open(fp, "rb") as fh:
            return self.request(
                "POST",
                path,
                data=form_data or {},
                files={field_name: (fp.name, fh, mime)},
            )

    def upload_files(
        self,
        path: str,
        file_paths: list[str],
        *,
        field_name: str = "files",
        form_data: dict[str, Any] | None = None,
    ) -> Any:
        if not file_paths:
            raise VidStudioAPIError("At least one file path is required")
        handles = []
        file_tuples = []
        try:
            for raw in file_paths:
                fp = Path(raw).expanduser().resolve()
                if not fp.is_file():
                    raise VidStudioAPIError(f"Local file not found: {fp}")
                mime = mimetypes.guess_type(str(fp))[0] or "application/octet-stream"
                fh = open(fp, "rb")
                handles.append(fh)
                file_tuples.append((field_name, (fp.name, fh, mime)))
            return self.request("POST", path, data=form_data or {}, files=file_tuples)
        finally:
            for fh in handles:
                try:
                    fh.close()
                except Exception:
                    pass
