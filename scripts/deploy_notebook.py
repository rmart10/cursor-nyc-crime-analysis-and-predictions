"""
Deploy a local notebook to your Databricks workspace.
Uses ~/.databrickscfg (or DATABRICKS_HOST + DATABRICKS_TOKEN).

Usage:
  python scripts/deploy_notebook.py
  python scripts/deploy_notebook.py notebooks/nyc_crime_aggregates_and_forecast.py
"""
import io
import os
import sys
from pathlib import Path

from databricks.sdk import WorkspaceClient
from databricks.sdk.service.workspace import ImportFormat

# Default notebook to deploy
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_NOTEBOOK = REPO_ROOT / "notebooks" / "nyc_crime_aggregates_and_forecast.py"


def deploy_notebook(local_path: Path, workspace_dir: str | None = None, overwrite: bool = True) -> tuple[str, str]:
    print("Connecting to Databricks...")
    w = WorkspaceClient()
    print(f"Host: {w.config.host}")

    user = w.current_user.me()
    print(f"User: {user.user_name or user.display_name or 'unknown'}")

    if workspace_dir:
        parent = workspace_dir.rstrip("/")
    else:
        parent = f"/Users/{user.user_name or 'unknown'}"

    # Use .py in path so AUTO imports as notebook (extension is removed by workspace)
    name = local_path.name
    workspace_path = f"{parent}/{name}"
    print(f"Reading: {local_path}")
    content = local_path.read_bytes()
    print(f"Uploading to: {workspace_path} ({len(content)} bytes)...")

    w.workspace.mkdirs(parent)
    w.workspace.upload(
        workspace_path,
        io.BytesIO(content),
        format=ImportFormat.AUTO,
        overwrite=overwrite,
    )

    host = (w.config.host or "").rstrip("/")
    # Workspace stores notebook without .py extension when using AUTO
    display_path = f"{parent}/{local_path.stem}"
    path_encoded = display_path.replace("/", "%2F")
    url = f"{host}/#workspace/{path_encoded}"
    return url, display_path


def main():
    if len(sys.argv) > 1:
        local_path = Path(sys.argv[1])
        if not local_path.is_absolute():
            local_path = (REPO_ROOT / local_path).resolve()
    else:
        local_path = DEFAULT_NOTEBOOK

    if not local_path.exists():
        print(f"Not found: {local_path}", file=sys.stderr)
        sys.exit(1)

    try:
        workspace_dir = os.environ.get("DATABRICKS_WORKSPACE_DIR")
        url, workspace_path = deploy_notebook(local_path, workspace_dir=workspace_dir)
        print("")
        print("Deployed successfully.")
        print(f"  Notebook: {local_path.name}")
        print(f"  Path:     {workspace_path}")
        print(f"  URL:      {url}")
    except Exception as e:
        print(f"Deploy failed: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
