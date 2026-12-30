"""Offline tests for one-click launcher and auto-browser startup."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
from offline_env import isolate_offline_runtime

isolate_offline_runtime()

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import launch_app  # noqa: E402

from travel_assistant.__main__ import _open_browser_when_ready  # noqa: E402
from travel_assistant.__main__ import main as cli_main  # noqa: E402


def _make_project(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    (path / "pyproject.toml").write_text("[project]\nname='x'\n", encoding="utf-8")
    pkg = path / "src" / "travel_assistant"
    pkg.mkdir(parents=True, exist_ok=True)
    (pkg / "__main__.py").write_text("", encoding="utf-8")
    return path


class AutoBrowserTests(unittest.TestCase):
    def test_opens_browser_after_health_becomes_ready(self):
        fake_resp = mock.MagicMock()
        fake_resp.status = 200
        fake_resp.__enter__.return_value = fake_resp
        with (
            mock.patch(
                "travel_assistant.__main__.urllib.request.urlopen",
                side_effect=[OSError("starting"), fake_resp],
            ),
            mock.patch("travel_assistant.__main__.webbrowser.open") as m_open,
            mock.patch("travel_assistant.__main__.time.sleep"),
        ):
            _open_browser_when_ready("http://127.0.0.1:18099", timeout_s=5)
        m_open.assert_called_once_with("http://127.0.0.1:18099")

    def test_cli_open_browser_flag_starts_daemon_thread_and_uvicorn(self):
        with (
            mock.patch("sys.argv", ["travel_assistant", "--port", "18099", "--open-browser"]),
            mock.patch("travel_assistant.__main__.threading.Thread") as m_thread,
            mock.patch("travel_assistant.__main__.uvicorn.run") as m_run,
        ):
            cli_main()
        m_thread.assert_called_once()
        self.assertTrue(m_thread.call_args.kwargs["daemon"])
        m_thread.return_value.start.assert_called_once()
        self.assertEqual(m_run.call_args.kwargs["port"], 18099)

    def test_cli_default_does_not_spawn_browser_thread(self):
        with (
            mock.patch("sys.argv", ["travel_assistant"]),
            mock.patch("travel_assistant.__main__.threading.Thread") as m_thread,
            mock.patch("travel_assistant.__main__.uvicorn.run") as m_run,
        ):
            cli_main()
        m_thread.assert_not_called()
        self.assertEqual(m_run.call_args.kwargs["port"], 18082)


class LauncherTests(unittest.TestCase):
    def test_find_project_root_direct_and_extracted_subfolder(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            proj = _make_project(base / "travelpilot-0.2.1")
            found = launch_app.find_project_root(base_dir=base, explicit=None, env_value="")
            self.assertEqual(found, proj)

            direct = _make_project(base / "direct")
            self.assertEqual(
                launch_app.find_project_root(base_dir=direct, explicit=None, env_value=""),
                direct,
            )

    def test_find_project_root_missing_raises_clear_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            with (
                mock.patch.object(launch_app, "_base_dir", return_value=Path(tmp)),
                mock.patch("pathlib.Path.cwd", return_value=Path(tmp)),
            ):
                with self.assertRaises(FileNotFoundError):
                    launch_app.find_project_root(base_dir=Path(tmp), env_value="")

    def test_choose_port_reuses_running_or_skips_occupied(self):
        with (
            mock.patch.object(launch_app, "is_travelpilot_running", return_value=True),
            mock.patch.object(launch_app, "is_port_in_use", return_value=False),
        ):
            self.assertEqual(launch_app.choose_port("127.0.0.1", 18082), (18082, True))

        with (
            mock.patch.object(launch_app, "is_travelpilot_running", return_value=False),
            mock.patch.object(
                launch_app, "is_port_in_use", side_effect=lambda h, p: p in (18082, 18083)
            ),
        ):
            self.assertEqual(launch_app.choose_port("127.0.0.1", 18082), (18084, False))

    def test_bootstrap_python_never_returns_frozen_exe_itself(self):
        fake_exe = r"F:\fake_dir\TravelPilot.exe"
        with (
            mock.patch.object(sys, "frozen", True, create=True),
            mock.patch.object(sys, "executable", fake_exe),
            mock.patch.object(launch_app, "_works_as_python", return_value=True),
        ):
            boot = launch_app._bootstrap_python()
        self.assertNotEqual(boot, [fake_exe])
        assert fake_exe not in boot

    def test_bootstrap_python_skips_broken_or_store_stub_candidates(self):
        with (
            mock.patch.object(launch_app, "_works_as_python", side_effect=[False, False, True]),
            mock.patch.object(launch_app.shutil, "which", return_value=None),
        ):
            boot = launch_app._bootstrap_python()
        self.assertEqual(boot, ["py", "-3.12"])

    def test_main_reuses_running_server_and_opens_browser(self):
        with tempfile.TemporaryDirectory() as tmp:
            proj = _make_project(Path(tmp))
            with (
                mock.patch.object(launch_app, "find_project_root", return_value=proj),
                mock.patch.object(launch_app, "choose_port", return_value=(18082, True)),
                mock.patch.object(launch_app, "ensure_environment") as m_env,
                mock.patch("webbrowser.open") as m_open,
            ):
                rc = launch_app.main(["--port", "18082"])
            self.assertEqual(rc, 0)
            m_env.assert_not_called()
            m_open.assert_called_once_with("http://127.0.0.1:18082")


if __name__ == "__main__":
    unittest.main()


class ColloquialPlanIntentTests(unittest.TestCase):
    def test_common_colloquial_trip_requests_route_to_plan(self):
        from travel_assistant.intents import classify_intent

        for text in (
            "成都3日游怎么安排",
            "成都三日游怎么安排",
            "成都3天怎么玩",
            "成都3天怎么安排",
            "带父母去云南6日游怎么安排比较好",
        ):
            self.assertEqual(classify_intent(text)[0], "plan", text)
        # Policy / rule questions containing day counts must still stay knowledge.
        self.assertEqual(classify_intent("三日游退款手续费怎么收")[0], "knowledge")

python - <<'EOF'
from pathlib import Path
p = Path(r"F:/旅游/README.md")
s = p.read_text(encoding="utf-8")
s = s.replace("77 个离线单元测试", "79 个离线单元测试").replace("运行单元测试（77 个离线单测）", "运行单元测试（79 个离线单测）")
p.write_text(s, encoding="utf-8")
