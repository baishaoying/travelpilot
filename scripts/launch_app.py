"""One-click launcher for TravelPilot (stdlib only, works both in source tree and frozen exe).

Responsibilities:
1. Locate the TravelPilot source directory (supports exe placed beside an extracted folder).
2. Ensure a local ``.venv`` with server dependencies exists (auto-creates and installs, with
   a domestic PyPI mirror fallback on install failure).
3. Reuse an already-running TravelPilot instance on the target port, or pick a free port.
4. Start ``python -m travel_assistant`` and open the browser once /api/health is ready.

Can be packaged as a standalone executable with PyInstaller (``--onefile``), so end users
only need to double-click one program without pre-installing project dependencies.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path

DEFAULT_PORT = 18082
MIRROR_URL = "https://pypi.tuna.tsinghua.edu.cn/simple"
DEP_CHECK_CMD = "import fastapi, uvicorn, httpx, pydantic, travel_assistant"


def _base_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[1]


def _looks_like_project(path: Path) -> bool:
    return (path / "pyproject.toml").is_file() and (path / "src" / "travel_assistant").is_dir()


def find_project_root(
    base_dir: Path | None = None,
    explicit: str | None = None,
    env_value: str | None = None,
) -> Path:
    """Search explicit arg, env var, base dir (and its travelpilot-* subfolders) for the project."""
    candidates: list[Path] = []
    for raw in (explicit, env_value or os.environ.get("TRAVELPILOT_HOME")):
        if raw and raw.strip():
            candidates.append(Path(raw.strip()).resolve())

    bases = [base_dir] if base_dir is not None else []
    bases.extend([_base_dir(), _base_dir().parent, Path.cwd()])
    for b in bases:
        if b not in candidates:
            candidates.append(b)
        if b.is_dir():
            for sub in sorted(b.glob("travelpilot*")):
                if sub.is_dir() and sub not in candidates:
                    candidates.append(sub)

    for c in candidates:
        if _looks_like_project(c):
            return c
    raise FileNotFoundError(
        "未找到 TravelPilot 项目目录（需包含 pyproject.toml 与 src/travel_assistant）。\n"
        "请把启动器放在项目根目录或压缩包解压目录，或用 --project-dir 指定项目路径。"
    )


def is_travelpilot_running(host: str, port: int, timeout: float = 2.0) -> bool:
    display_host = "127.0.0.1" if host in ("0.0.0.0", "::") else host
    try:
        with urllib.request.urlopen(
            f"http://{display_host}:{port}/api/health", timeout=timeout
        ) as resp:
            return resp.status == 200
    except Exception:
        return False


def is_port_in_use(host: str, port: int) -> bool:
    import socket

    try:
        with socket.create_connection((host, port), timeout=0.5):
            return True
    except OSError:
        return False


def choose_port(host: str, preferred: int) -> tuple[int, bool]:
    """Return (port, already_running). Reuse running TravelPilot, or skip occupied ports."""
    if is_travelpilot_running(host, preferred):
        return preferred, True
    for offset in range(50):
        port = preferred + offset
        if not is_port_in_use(host, port):
            return port, False
    raise RuntimeError(f"端口 {preferred} 起连续 50 个端口均被占用，请用 --port 指定其他端口")


def venv_python_path(project_dir: Path) -> Path:
    if sys.platform.startswith("win"):
        return project_dir / ".venv" / "Scripts" / "python.exe"
    return project_dir / ".venv" / "bin" / "python"


def _works_as_python(prefix: list[str]) -> bool:
    try:
        r = subprocess.run(
            prefix + ["-c", "import sys; assert sys.version_info >= (3, 11)"],
            capture_output=True,
            timeout=15,
        )
        return r.returncode == 0
    except Exception:
        return False


def _bootstrap_python() -> list[str]:
    """Return an interpreter command prefix (NOT the frozen exe itself) with Python >= 3.11."""
    frozen = bool(getattr(sys, "frozen", False))
    candidates: list[list[str]] = []
    if not frozen and Path(sys.executable).is_file():
        candidates.append([sys.executable])
    candidates.extend([["py", "-3.13"], ["py", "-3.12"]])
    which_py = shutil.which("python")
    if (
        which_py
        and "WindowsApps" not in which_py
        and os.path.normcase(which_py) != os.path.normcase(sys.executable)
    ):
        candidates.append([which_py])
    candidates.extend([["py", "-3"], ["python3"], ["python"]])

    for prefix in candidates:
        if _works_as_python(prefix):
            return prefix
    raise RuntimeError(
        "未找到 Python >= 3.11 解释器。请先安装 Python 3.12/3.13（https://www.python.org/downloads/）后重试。"
    )


def _deps_ok(py: Path, project_dir: Path) -> bool:
    env = dict(os.environ, PYTHONPATH=str(project_dir / "src"))
    r = subprocess.run([str(py), "-c", DEP_CHECK_CMD], env=env, capture_output=True)
    return r.returncode == 0


def ensure_environment(project_dir: Path, force_install: bool = False) -> Path:
    py = venv_python_path(project_dir)
    if not py.is_file():
        boot = _bootstrap_python()
        print(f"[1/3] 未检测到虚拟环境，正在创建 .venv（解释器: {' '.join(boot)}）...")
        subprocess.run(
            boot + ["-m", "venv", str(project_dir / ".venv")],
            cwd=str(project_dir),
            check=True,
        )

    if not force_install and _deps_ok(py, project_dir):
        print("[1/3] 运行环境与依赖已就绪，跳过安装。")
        return py

    print("[2/3] 正在安装项目依赖（首次安装需要联网，约 1-3 分钟）...")
    env = dict(os.environ, PYTHONPATH=str(project_dir / "src"))
    installed = False
    uv_bin = shutil.which("uv")
    if uv_bin:
        print("检测到 uv，优先使用 uv 安装依赖（速度更快）...")
        subprocess.run(
            [uv_bin, "pip", "install", "--python", str(py), "-e", ".[server]"],
            cwd=str(project_dir),
            env=env,
        )
        installed = _deps_ok(py, project_dir)

    if not installed:
        has_pip = subprocess.run([str(py), "-c", "import pip"], capture_output=True).returncode == 0
        if not has_pip:
            subprocess.run([str(py), "-m", "ensurepip", "--upgrade"], cwd=str(project_dir))
        install_cmd = [str(py), "-m", "pip", "install", "-e", ".[server]"]
        r = subprocess.run(install_cmd, cwd=str(project_dir), env=env)
        if r.returncode != 0:
            print("默认源安装失败，正在切换到国内镜像（清华 PyPI）重试...")
            r = subprocess.run(
                install_cmd + ["-i", MIRROR_URL],
                cwd=str(project_dir),
                env=env,
            )
        installed = r.returncode == 0 and _deps_ok(py, project_dir)

    if not installed:
        raise RuntimeError(
            "依赖自动安装失败。请检查网络后手动执行：\n"
            f"  {py} -m pip install -e .[server] -i {MIRROR_URL}"
        )
    return py


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="TravelPilot 一键启动器")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--project-dir", default=None, help="项目根目录（默认自动查找）")
    parser.add_argument("--no-browser", action="store_true", help="启动后不自动打开浏览器")
    parser.add_argument("--reinstall", action="store_true", help="强制重新安装依赖")
    args = parser.parse_args(argv)

    print("=" * 56)
    print("  TravelPilot 旅途小助手 - 一键启动器")
    print("=" * 56)

    project_dir = find_project_root(explicit=args.project_dir)
    print(f"项目目录: {project_dir}")

    port, running = choose_port(args.host, args.port)
    url = f"http://{args.host}:{port}"
    if running:
        print(f"检测到服务已在 {url} 运行，直接为您打开浏览器（关闭本窗口不影响服务）。")
        if not args.no_browser:
            webbrowser.open(url)
        return 0

    py = ensure_environment(project_dir, force_install=args.reinstall)
    print(f"[3/3] 正在启动 TravelPilot 服务: {url}")
    if port != args.port:
        print(f"（默认端口 {args.port} 被其他程序占用，已自动改用端口 {port}）")

    env = dict(os.environ, PYTHONPATH=str(project_dir / "src"))
    proc = subprocess.Popen(
        [str(py), "-m", "travel_assistant", "--host", args.host, "--port", str(port)],
        cwd=str(project_dir),
        env=env,
    )

    opened = args.no_browser
    try:
        while proc.poll() is None:
            if not opened and is_travelpilot_running(args.host, port):
                print(f"服务已就绪，正在打开浏览器: {url}")
                print("提示：关闭本控制台窗口或按 Ctrl+C 可停止服务。")
                webbrowser.open(url)
                opened = True
            time.sleep(0.5)
        return proc.returncode or 0
    except KeyboardInterrupt:
        print("\n正在停止 TravelPilot 服务...")
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        return 0


if __name__ == "__main__":
    sys.exit(main())
