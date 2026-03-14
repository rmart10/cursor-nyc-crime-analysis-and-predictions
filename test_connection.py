"""
Test connection to your Databricks workspace.
Uses DATABRICKS_HOST + DATABRICKS_TOKEN, or ~/.databrickscfg (including token).
Run: python test_connection.py
"""
from databricks.sdk import WorkspaceClient

def main():
    w = WorkspaceClient()
    user = w.current_user.me()
    print(f"Connected to workspace: {w.config.host}")
    print(f"Logged in as: {user.user_name or user.display_name or 'unknown'}")
    print("Connection OK.")

if __name__ == "__main__":
    main()
