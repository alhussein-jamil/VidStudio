# VidStudio MCP Server

Official `mcp` 2.x (`MCPServer`) server exposing every VidStudio studio capability over `stdio` or `streamable-http`.

It connects to the local FastAPI backend (`VIDSTUDIO_API_URL`, default `http://127.0.0.1:7860`) so:
- Every change shows up **live in the browser UI** via WebSockets.
- A **single GPU worker lock and SQLite owner** prevent dual-process CUDA OOM collisions on 8 GB VRAM.
- If the backend isn't running yet, the server auto-starts it (`VIDSTUDIO_MCP_AUTOSTART=1` by default).
- All returned asset and export objects include `abs_path` so agents can inspect files directly on disk.

## Quick Run

```bash
# Default stdio transport (Antigravity, Claude Desktop, Cursor, Hermes)
./vidstudio-mcp

# Streamable HTTP transport
./vidstudio-mcp --transport streamable-http --port 7861

# Connect to an already-running server without auto-starting
./vidstudio-mcp --api-url http://127.0.0.1:7860 --no-autostart
```

## Client Registration (stdio)

```json
{
  "mcpServers": {
    "vidstudio": {
      "command": "/home/ajvendetta/Projects/VidStudio/vidstudio-mcp",
      "args": []
    }
  }
}
```

## Tools Catalog

| Category | Tools |
| :--- | :--- |
| **System & Models** | `vidstudio_system_status`, `vidstudio_clear_cache`, `vidstudio_list_models`, `vidstudio_recommend_model`, `vidstudio_get_benchmarks` |
| **Projects** | `vidstudio_list_projects`, `vidstudio_get_project`, `vidstudio_create_project`, `vidstudio_update_project`, `vidstudio_delete_project` |
| **Characters** | `vidstudio_list_characters`, `vidstudio_create_character`, `vidstudio_update_character`, `vidstudio_upload_character_photos`, `vidstudio_manage_character_ref`, `vidstudio_delete_character` |
| **Storyboard** | `vidstudio_get_storyboard`, `vidstudio_create_scene`, `vidstudio_delete_scene`, `vidstudio_create_shot`, `vidstudio_update_shot`, `vidstudio_reorder_shots`, `vidstudio_delete_shot` |
| **Generation** | `vidstudio_generate_image`, `vidstudio_generate_video`, `vidstudio_chain_animate_shot` (all support `wait=True` + MCP progress) |
| **Jobs** | `vidstudio_list_jobs`, `vidstudio_get_job`, `vidstudio_wait_job`, `vidstudio_manage_job` (`cancel` / `retry` / `set_priority`) |
| **Assets & LoRAs** | `vidstudio_list_assets`, `vidstudio_get_asset`, `vidstudio_upload_asset`, `vidstudio_extract_video_frames`, `vidstudio_delete_asset`, `vidstudio_manage_loras` |
| **Audio, Lyrics & Timeline** | `vidstudio_list_audio`, `vidstudio_upload_audio`, `vidstudio_create_demo_beat`, `vidstudio_delete_audio`, `vidstudio_manage_lyrics`, `vidstudio_get_timeline`, `vidstudio_manage_timeline_clip`, `vidstudio_sync_storyboard_to_timeline` |
| **Export** | `vidstudio_list_exports`, `vidstudio_export_video` (`source`: `timeline` / `storyboard` / `clips`, `upscaler`: `lanczos` / `realesrgan-anime` / `realesrgan-photo`, `wait=True`) |

## Resources & Prompts

- **Resources**: `vidstudio://hardware`, `vidstudio://models`, `vidstudio://benchmarks`, `vidstudio://projects`, `vidstudio://projects/{project_id}/storyboard`
- **Prompts**: `plan_music_video`, `create_consistent_character`
