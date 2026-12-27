from __future__ import annotations

import ctypes
import logging
import os
import sys
import threading
from typing import Any

from ben_assistant.config import BenConfig
from ben_assistant.desktop_backend import BenDesktopBackend, BenDesktopServer
from ben_assistant.logger import get_logger

FLOATING_WIDTH = 256
FLOATING_HEIGHT = 296


def _primary_scale(main_window: Any = None) -> float:
    if os.name != "nt":
        return 1.0
    try:
        if main_window is not None:
            import webview.platforms.winforms as wf

            form = wf.BrowserView.instances.get(main_window.uid)
            if form is not None:
                return max(1.0, float(form._scale))
        dpi = ctypes.windll.user32.GetDpiForSystem()
        if dpi:
            return max(1.0, float(dpi) / 96.0)
    except Exception:
        pass
    return 1.0


def _logical_screens(main_window: Any = None) -> list[tuple[int, int, int, int]]:
    if os.name == "nt":
        try:
            import webview.platforms.winforms as wf

            dpi_aware = bool(ctypes.windll.user32.IsProcessDPIAware())
            scale = _primary_scale(main_window) if dpi_aware else 1.0
            screens = []
            for s in wf.WinForms.Screen.AllScreens:
                b = s.WorkingArea
                w = int(int(b.Width) / scale)
                h = int(int(b.Height) / scale)
                if w > 0 and h > 0:
                    screens.append((int(int(b.X) / scale), int(int(b.Y) / scale), w, h))
            if screens:
                return screens
        except Exception:
            pass
    try:
        import webview

        screens = list(getattr(webview, "screens", None) or [])
        if screens:
            return [
                (int(s.x), int(s.y), int(s.width), int(s.height))
                for s in screens
                if int(getattr(s, "width", 0)) > 0 and int(getattr(s, "height", 0)) > 0
            ]
    except Exception:
        pass
    return []


def _virtual_screen_bounds(main_window: Any = None) -> tuple[int, int, int, int]:
    screens = _logical_screens(main_window)
    if screens:
        min_x = min(s[0] for s in screens)
        min_y = min(s[1] for s in screens)
        max_x = max(s[0] + s[2] for s in screens)
        max_y = max(s[1] + s[3] for s in screens)
        return (min_x, min_y, max(1, max_x - min_x), max(1, max_y - min_y))
    return (0, 0, 1536, 864)


def _clamp_floating_position(
    x: int | None,
    y: int | None,
    width: int = FLOATING_WIDTH,
    height: int = FLOATING_HEIGHT,
    main_window: Any = None,
) -> tuple[int, int]:
    screens = _logical_screens(main_window)
    vx, vy, vw, vh = _virtual_screen_bounds(main_window)
    if x is None or y is None:
        # Default bottom-right within working area (above taskbar) in logical coordinates
        px, py, pw, ph = screens[0] if screens else (vx, vy, vw, vh)
        default_x = max(px + 16, px + pw - width - 28)
        default_y = max(py + 16, py + ph - height - 20)
        return (default_x, default_y)

    max_x = vx + max(0, vw - width)
    max_y = vy + max(0, vh - height)
    clamped_x = max(vx, min(max_x, int(x)))
    clamped_y = max(vy, min(max_y, int(y)))
    return (clamped_x, clamped_y)


def _invoke_winforms(form: Any, fn: Any) -> None:
    if getattr(form, "InvokeRequired", False):
        from System import Func, Type  # type: ignore

        form.Invoke(Func[Type](fn))
    else:
        fn()


def _apply_win32_floating_chrome(window: Any, *, on_top: bool, apply_region: bool = True) -> None:
    """Apply rounded hit-test region and reliable Win32 HWND_TOPMOST on Windows 10/11."""
    if os.name != "nt":
        return
    try:
        import webview.platforms.winforms as wf

        form = wf.BrowserView.instances.get(window.uid)
        if form is None:
            return

        def _apply() -> None:
            try:
                hwnd = int(form.Handle.ToInt64())
                if apply_region:
                    cw = int(form.ClientSize.Width)
                    ch = int(form.ClientSize.Height)
                    if cw > 40 and ch > 40:
                        pad = 4
                        radius = max(48, min(cw, ch) // 5)
                        hrgn = ctypes.windll.gdi32.CreateRoundRectRgn(
                            pad, pad, max(pad + 1, cw - pad), max(pad + 1, ch - pad), radius, radius
                        )
                        if hrgn:
                            ctypes.windll.user32.SetWindowRgn(hwnd, hrgn, True)

                form.TopMost = bool(on_top)
                HWND_TOPMOST = -1
                HWND_NOTOPMOST = -2
                SWP_NOSIZE = 0x0001
                SWP_NOMOVE = 0x0002
                SWP_NOACTIVATE = 0x0010
                SWP_SHOWWINDOW = 0x0040
                ctypes.windll.user32.SetWindowPos(
                    hwnd,
                    HWND_TOPMOST if on_top else HWND_NOTOPMOST,
                    0,
                    0,
                    0,
                    0,
                    SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE | SWP_SHOWWINDOW,
                )
            except Exception:
                pass

        _invoke_winforms(form, _apply)
    except Exception:
        pass


class DesktopWindowController:
    """Manages the Main Dashboard window and optional Floating BEN companion window."""

    def __init__(
        self,
        *,
        webview_module: Any,
        backend: BenDesktopBackend,
        server: BenDesktopServer,
        main_window: Any,
        cleanup_fn: Any,
        logger: logging.Logger,
    ) -> None:
        self._webview = webview_module
        self._backend = backend
        self._server = server
        self._main_window = main_window
        self._cleanup_fn = cleanup_fn
        self._logger = logger
        self._lock = threading.RLock()
        self._floating_window: Any | None = None
        self._closing_floating_programmatically = False
        self._exiting = False
        self._move_timer: threading.Timer | None = None

    def enable_floating(self) -> None:
        with self._lock:
            if self._exiting:
                return
            if self._floating_window is not None:
                try:
                    self._floating_window.restore()
                    self._floating_window.show()
                except Exception:
                    pass
                return

            settings = self._backend.get_settings()
            x, y = _clamp_floating_position(
                settings.get("floating_x"),
                settings.get("floating_y"),
                main_window=self._main_window,
            )
            on_top = bool(settings.get("floating_on_top", True))

            fw = self._webview.create_window(
                "BEN Floating",
                self._server.floating_url,
                width=FLOATING_WIDTH,
                height=FLOATING_HEIGHT,
                x=x,
                y=y,
                min_size=(220, 240),
                resizable=False,
                frameless=True,
                easy_drag=False,
                shadow=False,
                focus=True,
                on_top=on_top,
                transparent=True,
                background_color="#000000",
            )
            self._floating_window = fw

            def on_shown(*_args: Any) -> None:
                want_top = bool(self._backend.get_settings().get("floating_on_top", True))
                _apply_win32_floating_chrome(fw, on_top=want_top, apply_region=True)

            def on_moved(*_args: Any) -> None:
                self._schedule_position_save(fw)

            def on_closing(*_args: Any) -> None:
                self._cancel_move_timer()
                with self._lock:
                    if self._floating_window is fw:
                        self._floating_window = None
                    programmatic = self._closing_floating_programmatically or self._exiting
                if not programmatic:
                    try:
                        self._save_now(fw)
                    except Exception:
                        pass
                    self._backend.on_floating_window_closed()

            try:
                fw.events.shown += on_shown
                fw.events.moved += on_moved
                fw.events.closing += on_closing
            except Exception as exc:
                self._logger.info("Floating window event wiring skipped: %s", exc)

    def _schedule_position_save(self, fw: Any) -> None:
        with self._lock:
            if self._move_timer is not None:
                self._move_timer.cancel()
            timer = threading.Timer(0.35, self._save_now, args=(fw,))
            timer.daemon = True
            self._move_timer = timer
            timer.start()

    def _cancel_move_timer(self) -> None:
        with self._lock:
            if self._move_timer is not None:
                self._move_timer.cancel()
                self._move_timer = None

    def _save_now(self, fw: Any) -> None:
        try:
            x = int(fw.x)
            y = int(fw.y)
        except Exception:
            return
        try:
            self._backend.save_floating_position(x, y)
        except Exception:
            pass

    def disable_floating(self) -> None:
        self._cancel_move_timer()
        with self._lock:
            fw = self._floating_window
            if fw is None:
                return
            self._save_now(fw)
            self._closing_floating_programmatically = True
            self._floating_window = None
        try:
            fw.destroy()
        except Exception:
            pass
        finally:
            with self._lock:
                self._closing_floating_programmatically = False

    def hide_floating(self) -> None:
        self.disable_floating()

    def set_floating_on_top(self, on_top: bool) -> None:
        with self._lock:
            fw = self._floating_window
        if fw is not None:
            _apply_win32_floating_chrome(fw, on_top=bool(on_top), apply_region=False)

    def start_floating_drag(self) -> bool:
        """Initiate native Win32 caption dragging on the floating window HWND."""
        if os.name != "nt":
            return False
        with self._lock:
            fw = self._floating_window
        if fw is None:
            return False
        try:
            from ctypes import wintypes
            import webview.platforms.winforms as wf

            form = wf.BrowserView.instances.get(fw.uid)
            if form is None:
                return False

            def _begin_native_drag() -> None:
                try:
                    user32 = ctypes.windll.user32
                    vk_lbutton = 0x01
                    if not (user32.GetAsyncKeyState(vk_lbutton) & 0x8000):
                        return
                    hwnd = int(form.Handle.ToInt64())
                    pt = wintypes.POINT()
                    user32.GetCursorPos(ctypes.byref(pt))
                    lparam = ((pt.y & 0xFFFF) << 16) | (pt.x & 0xFFFF)
                    user32.ReleaseCapture()
                    # WM_NCLBUTTONDOWN (0x00A1) + HTCAPTION (2): native OS modal drag loop
                    user32.SendMessageW(hwnd, 0x00A1, 2, lparam)

                    # Re-clamp within virtual screen & preserve topmost z-order after drag ends
                    cur_x, cur_y = int(fw.x), int(fw.y)
                    cx, cy = _clamp_floating_position(cur_x, cur_y, main_window=self._main_window)
                    if (cx, cy) != (cur_x, cur_y):
                        fw.move(cx, cy)
                    want_top = bool(self._backend.get_settings().get("floating_on_top", True))
                    _apply_win32_floating_chrome(fw, on_top=want_top, apply_region=False)
                    self._save_now(fw)
                except Exception as exc:
                    self._logger.info("Native floating drag failed cleanly: %s", exc)

            if getattr(form, "InvokeRequired", False):
                from System import Func, Type  # type: ignore

                form.BeginInvoke(Func[Type](_begin_native_drag))
            else:
                _begin_native_drag()
            return True
        except Exception as exc:
            self._logger.info("Floating drag dispatch unavailable: %s", exc)
            return False

    def open_dashboard(self) -> None:
        try:
            self._main_window.restore()
            self._main_window.show()
            if os.name == "nt":
                import webview.platforms.winforms as wf

                form = wf.BrowserView.instances.get(self._main_window.uid)
                if form is not None:
                    def _raise() -> None:
                        form.WindowState = wf.WinForms.FormWindowState.Normal
                        form.Activate()
                        hwnd = int(form.Handle.ToInt64())
                        ctypes.windll.user32.SetWindowPos(hwnd, -1, 0, 0, 0, 0, 0x0001 | 0x0002 | 0x0040)
                        ctypes.windll.user32.SetWindowPos(hwnd, -2, 0, 0, 0, 0, 0x0001 | 0x0002 | 0x0040)

                    _invoke_winforms(form, _raise)
        except Exception:
            pass

    def exit_app(self) -> None:
        self._cancel_move_timer()
        with self._lock:
            if self._exiting:
                return
            self._exiting = True
            fw = self._floating_window
            self._floating_window = None
        if fw is not None:
            try:
                self._save_now(fw)
                fw.destroy()
            except Exception:
                pass
        self._cleanup_fn()
        try:
            self._main_window.destroy()
        except Exception:
            pass


def launch_desktop_app(
    *,
    brain_backend: str = "none",
    brain_model: str | None = None,
    auto_voice: bool = False,
    demo: bool = False,
    logger: logging.Logger | None = None,
    backend: BenDesktopBackend | None = None,
) -> int:
    """Launch BEN's primary pywebview + React/Three.js desktop interface."""
    log = logger or get_logger()
    try:
        import webview
    except Exception as exc:
        print(
            f"BEN Desktop UI could not start because pywebview is unavailable: {exc}\n"
            "Run with --interactive or --voice for CLI mode, or install voice/desktop extras: pip install pywebview",
            file=sys.stderr,
        )
        return 1

    app_backend = backend or BenDesktopBackend(
        config=BenConfig.from_env(),
        brain_backend=brain_backend,
        brain_model=brain_model,
        logger=log,
    )
    server = BenDesktopServer(app_backend)
    server.start()
    url = server.base_url

    settings = app_backend.get_settings()
    should_start_voice = bool(auto_voice or settings.get("auto_start_voice")) and not demo
    should_start_floating = bool(settings.get("floating_enabled")) and not demo

    shutdown_once = threading.Event()
    demo_stop = threading.Event()
    controller_holder: dict[str, DesktopWindowController] = {}

    def cleanup() -> None:
        if shutdown_once.is_set():
            return
        shutdown_once.set()
        demo_stop.set()
        ctrl = controller_holder.get("ctrl")
        if ctrl is not None:
            ctrl._cancel_move_timer()
        try:
            app_backend.shutdown()
        except Exception as exc:
            log.info("Desktop backend shutdown error: %s", exc)
        try:
            server.stop()
        except Exception as exc:
            log.info("Desktop server stop error: %s", exc)

    window = webview.create_window(
        "BEN",
        url,
        width=1280,
        height=840,
        min_size=(960, 640),
        resizable=True,
        background_color="#0a0c0e",
    )

    controller = DesktopWindowController(
        webview_module=webview,
        backend=app_backend,
        server=server,
        main_window=window,
        cleanup_fn=cleanup,
        logger=log,
    )
    controller_holder["ctrl"] = controller
    app_backend.register_window_controller(controller)

    def on_closing(*_args: Any) -> None:
        ctrl = controller_holder.get("ctrl")
        if ctrl is not None:
            ctrl._exiting = True
            fw = ctrl._floating_window
            ctrl._floating_window = None
            if fw is not None:
                try:
                    ctrl._save_now(fw)
                    fw.destroy()
                except Exception:
                    pass
        cleanup()

    try:
        window.events.closing += on_closing
    except Exception:
        pass

    def on_ready() -> None:
        if demo:
            threading.Thread(
                target=_run_mascot_demo,
                args=(app_backend, demo_stop),
                name="ben-desktop-demo",
                daemon=True,
            ).start()
            return
        if should_start_floating:
            app_backend.set_floating_enabled(True)
        if should_start_voice:
            app_backend.start_voice()

    try:
        webview.start(on_ready, debug=False)
    except KeyboardInterrupt:
        pass
    finally:
        cleanup()
    return 0


def _run_mascot_demo(backend: BenDesktopBackend, stop_event: threading.Event) -> None:
    """Cycle real backend-style status transitions when launched with --hud-demo."""
    sequence = [
        ("idle", "Systems are ready. Waiting for a command.", "BEN"),
        ("listening", "Listening", "Voice"),
        ("processing", "Understanding command", "Router"),
        ("executing", "Executing capability", "Spotify"),
        ("speaking", "Done. Playback started.", "BEN"),
        ("error", "Recovery notice: retrying connection", "System"),
    ]
    idx = 0
    while not stop_event.is_set():
        state, text, module = sequence[idx % len(sequence)]
        backend.handle_voice_hud_event(state, text, module)
        idx += 1
        stop_event.wait(2.2)
