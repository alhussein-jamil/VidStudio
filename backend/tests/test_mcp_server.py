"""End-to-end MCP protocol test over stdio using the official `mcp` 2.x client."""

from __future__ import annotations

import asyncio
import json
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np
import uvicorn
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent.parent.parent


def _parse_tool_result(res) -> dict:
    """Extract JSON dict from an MCP CallToolResult."""
    assert not getattr(res, "is_error", False), f"MCP tool returned error: {res}"
    sc = getattr(res, "structured_content", None)
    if isinstance(sc, dict) and sc:
        # mcp 2.x may wrap dict under "result" or return directly
        return sc["result"] if list(sc.keys()) == ["result"] and isinstance(sc["result"], dict) else sc
    text = ""
    for item in res.content or []:
        if hasattr(item, "text") and item.text:
            text += item.text
    return json.loads(text)


def _ensure_live_backend(port: int = 7860) -> tuple[str, uvicorn.Server | None, threading.Thread | None]:
    url = f"http://127.0.0.1:{port}"
    try:
        with urllib.request.urlopen(f"{url}/api/health", timeout=1.5) as r:
            if r.status == 200:
                return url, None, None
    except Exception:
        pass

    # Fall back to an ephemeral in-process uvicorn server on port 7869
    from backend.app.main import app

    port = 7869
    url = f"http://127.0.0.1:{port}"
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    for _ in range(40):
        try:
            with urllib.request.urlopen(f"{url}/api/health", timeout=1.0) as r:
                if r.status == 200:
                    return url, server, thread
        except Exception:
            time.sleep(0.15)
    raise RuntimeError("Failed to start backend for MCP test")


async def _run_mcp_stdio_workflow(api_url: str, tmp_dir: Path) -> None:
    photo1 = tmp_dir / "ref1.png"
    photo2 = tmp_dir / "ref2.png"
    Image.fromarray(np.full((96, 96, 3), [110, 150, 210], dtype=np.uint8)).save(photo1)
    Image.fromarray(np.full((96, 96, 3), [220, 130, 90], dtype=np.uint8)).save(photo2)

    params = StdioServerParameters(
        command=str(ROOT_DIR / "vidstudio-mcp"),
        args=["--api-url", api_url, "--no-autostart"],
    )
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            # 1. Verify full tool/resource/prompt registration
            tools_res = await session.list_tools()
            tool_names = {t.name for t in tools_res.tools}
            required = {
                "vidstudio_system_status",
                "vidstudio_list_models",
                "vidstudio_create_project",
                "vidstudio_create_character",
                "vidstudio_upload_character_photos",
                "vidstudio_create_demo_beat",
                "vidstudio_manage_lyrics",
                "vidstudio_update_shot",
                "vidstudio_sync_storyboard_to_timeline",
                "vidstudio_manage_timeline_clip",
                "vidstudio_export_video",
                "vidstudio_chain_animate_shot",
                "vidstudio_extract_video_frames",
                "vidstudio_manage_loras",
            }
            assert required.issubset(tool_names), f"Missing MCP tools: {required - tool_names}"
            assert len(tool_names) >= 35

            resources_res = await session.list_resources()
            res_uris = {str(r.uri) for r in resources_res.resources}
            assert "vidstudio://hardware" in res_uris
            assert "vidstudio://models" in res_uris

            prompts_res = await session.list_prompts()
            prompt_names = {p.name for p in prompts_res.prompts}
            assert {"plan_music_video", "create_consistent_character"}.issubset(prompt_names)

            # 2. Read resource
            hw_read = await session.read_resource("vidstudio://hardware")
            hw_data = json.loads(hw_read.contents[0].text)
            assert hw_data["health"]["status"] == "ok"

            # 3. Full end-to-end MCP music-video workflow
            status = _parse_tool_result(await session.call_tool("vidstudio_system_status", {}))
            assert status["health"]["status"] == "ok"

            proj = _parse_tool_result(
                await session.call_tool(
                    "vidstudio_create_project",
                    {"name": "MCP E2E Anime Test", "style_preset": "anime_film"},
                )
            )
            pid = proj["id"]
            assert proj["style_preset"] == "anime_film"
            uploaded_asset_ids: list[str] = []
            export_asset_id: str | None = None
            track_id: str | None = None
            try:
                ch = _parse_tool_result(
                    await session.call_tool(
                        "vidstudio_create_character",
                        {"name": "MCPTeacher", "project_id": pid, "appearance_prompt": "anime piano teacher"},
                    )
                )
                up = _parse_tool_result(
                    await session.call_tool(
                        "vidstudio_upload_character_photos",
                        {"character_id": ch["id"], "file_paths": [str(photo1), str(photo2)]},
                    )
                )
                assert len(up["uploaded"]) == 2
                uploaded_asset_ids = [u["asset_id"] for u in up["uploaded"]]
                assert "abs_path" in up["uploaded"][0]["asset"]

                track = _parse_tool_result(
                    await session.call_tool(
                        "vidstudio_create_demo_beat",
                        {"project_id": pid, "bpm": 120.0, "duration_s": 5.0},
                    )
                )
                track_id = track["id"]
                assert track["bpm"] >= 90.0

                sec = _parse_tool_result(
                    await session.call_tool(
                        "vidstudio_manage_lyrics",
                        {
                            "action": "create",
                            "project_id": pid,
                            "audio_track_id": track_id,
                            "title": "Intro",
                            "lyrics_text": "Sunlit keys\nPetals fall",
                            "start_s": 0.0,
                            "end_s": 4.0,
                        },
                    )
                )
                scene_out = _parse_tool_result(
                    await session.call_tool(
                        "vidstudio_manage_lyrics",
                        {"action": "to_scene", "section_id": sec["id"], "shot_duration_s": 2.0},
                    )
                )
                shots = scene_out["shots"]
                assert len(shots) == 2

                # Attach character photos as Start/End frames on first shot
                _parse_tool_result(
                    await session.call_tool(
                        "vidstudio_update_shot",
                        {
                            "shot_id": shots[0]["id"],
                            "keyframe_asset_id": uploaded_asset_ids[0],
                            "duration_s": 1.2,
                        },
                    )
                )
                _parse_tool_result(
                    await session.call_tool(
                        "vidstudio_update_shot",
                        {
                            "shot_id": shots[1]["id"],
                            "keyframe_asset_id": uploaded_asset_ids[1],
                            "duration_s": 1.2,
                        },
                    )
                )

                synced = _parse_tool_result(
                    await session.call_tool("vidstudio_sync_storyboard_to_timeline", {"project_id": pid})
                )
                assert len(synced["clips"]) == 2

                clip_upd = _parse_tool_result(
                    await session.call_tool(
                        "vidstudio_manage_timeline_clip",
                        {
                            "action": "update",
                            "clip_id": synced["clips"][0]["id"],
                            "duration_s": 1.0,
                        },
                    )
                )
                assert clip_upd["duration_s"] == 1.0

                # Real FFmpeg export over MCP with wait=True
                exp = _parse_tool_result(
                    await session.call_tool(
                        "vidstudio_export_video",
                        {
                            "project_id": pid,
                            "source": "timeline",
                            "audio_track_id": track_id,
                            "width": 320,
                            "height": 180,
                            "fps": 12,
                            "transition": "crossfade",
                            "wait": True,
                            "timeout_s": 60.0,
                        },
                    )
                )
                assert exp["job"]["status"] == "completed"
                export_asset_id = exp["job"]["result"]["asset_id"]
                export_abs = Path(exp["job"]["result"]["abs_path"])
                assert export_abs.is_file() and export_abs.stat().st_size > 2000

                # Cleanup test artifacts
                await session.call_tool("vidstudio_delete_asset", {"asset_id": export_asset_id})
                export_asset_id = None
            finally:
                for aid in uploaded_asset_ids:
                    await session.call_tool("vidstudio_delete_asset", {"asset_id": aid})
                if export_asset_id:
                    await session.call_tool("vidstudio_delete_asset", {"asset_id": export_asset_id})
                if track_id:
                    await session.call_tool("vidstudio_delete_audio", {"track_id": track_id})
                await session.call_tool("vidstudio_delete_project", {"project_id": pid})


def test_mcp_server_stdio_end_to_end():
    url, server, thread = _ensure_live_backend()
    try:
        with tempfile.TemporaryDirectory() as td:
            asyncio.run(_run_mcp_stdio_workflow(url, Path(td)))
    finally:
        if server is not None:
            server.should_exit = True
        if thread is not None:
            thread.join(timeout=3.0)
