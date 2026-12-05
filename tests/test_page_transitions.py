from pathlib import Path
from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).parent.parent / "app.py")


def _all_markdown_html(at: AppTest) -> str:
    return "\n".join(m.value for m in at.markdown)


def test_transition_labels_and_palette():
    from app import get_page_transition_label, _get_transition_palette

    assert get_page_transition_label("Dashboard") == "INITIALIZING DASHBOARD"
    assert get_page_transition_label("New Inspection", "Image") == "OPENING NEW INSPECTION"
    assert get_page_transition_label("New Inspection", "Video") == "OPENING VIDEO SURVEILLANCE"
    assert get_page_transition_label("Inspection Results", "Image") == "LOADING INSPECTION RESULTS"
    assert get_page_transition_label("Inspection Results", "Video") == "LOADING VIDEO RESULTS"
    assert get_page_transition_label("Worker Audits") == "LOADING WORKER AUDITS"
    assert get_page_transition_label("Inspection History") == "LOADING INSPECTION HISTORY"
    assert get_page_transition_label("Reports & Exports") == "LOADING REPORTS"
    assert get_page_transition_label("Settings") == "OPENING SETTINGS"
    assert get_page_transition_label("Home") == "RETURNING TO SAFETY PORTAL"

    dark = _get_transition_palette("Dark Theme")
    assert dark["bg"] == "#000000"
    assert dark["card"] == "#151515"
    assert dark["accent"] == "#A3E635"

    light = _get_transition_palette("Light Theme")
    assert light["bg"] == "#F4F6F8"
    assert light["card"] == "#FFFFFF"
    assert light["accent"] == "#65A30D"


def test_landing_to_dashboard_uses_boot_curtain_not_nav_overlay():
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()
    assert not at.exception

    enter_btn = [b for b in at.button if b.key == "landing_btn_enter"][0]
    enter_btn.click().run()
    assert not at.exception
    assert at.session_state.in_app is True
    assert at.session_state.current_page == "Dashboard"

    html = _all_markdown_html(at)
    # Initial boot curtain renders, but nav transition overlay does NOT (no duplicate overlays)
    assert "sv-boot-hud-backdrop" in html
    assert "sv-nav-transition-overlay" not in html
    assert at.session_state.get("just_entered_app", False) is False

    # Subsequent non-navigation rerun (theme switch) must NOT show either overlay
    theme_btn = [b for b in at.button if b.key == "top_theme_toggle"][0]
    theme_btn.click().run()
    assert not at.exception
    html_after = _all_markdown_html(at)
    assert "sv-boot-hud-backdrop" not in html_after
    assert "sv-nav-transition-overlay" not in html_after


def test_in_page_shortcut_and_sidebar_navigation_transitions():
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()
    [b for b in at.button if b.key == "landing_btn_enter"][0].click().run()
    assert at.session_state.current_page == "Dashboard"

    # 1. Dashboard -> New Inspection (in-page shortcut button)
    new_insp_btn = [b for b in at.button if b.key in ("dash_new_insp", "dash_start_first")][0]
    new_insp_btn.click().run()
    assert not at.exception
    assert at.session_state.current_page == "New Inspection"
    html = _all_markdown_html(at)
    assert "sv-nav-transition-overlay" in html
    assert "sv-boot-hud-backdrop" not in html
    assert "OPENING NEW INSPECTION" in html
    assert at.session_state.get("pending_page_transition") is None

    # 2. New Inspection -> Dashboard (sidebar radio)
    nav_radio = [r for r in at.radio if r.label == "Navigation Menu"][0]
    nav_radio.set_value("Dashboard").run()
    assert not at.exception
    assert at.session_state.current_page == "Dashboard"
    html = _all_markdown_html(at)
    assert "sv-nav-transition-overlay" in html
    assert "INITIALIZING DASHBOARD" in html

    # 3. Dashboard -> Worker Audits (sidebar radio)
    nav_radio = [r for r in at.radio if r.label == "Navigation Menu"][0]
    nav_radio.set_value("Worker Audits").run()
    assert not at.exception
    assert at.session_state.current_page == "Worker Audits"
    assert "LOADING WORKER AUDITS" in _all_markdown_html(at)

    # 4. Worker Audits -> Reports & Exports (sidebar radio)
    nav_radio = [r for r in at.radio if r.label == "Navigation Menu"][0]
    nav_radio.set_value("Reports & Exports").run()
    assert not at.exception
    assert at.session_state.current_page == "Reports & Exports"
    assert "LOADING REPORTS" in _all_markdown_html(at)

    # 5. Reports & Exports -> Settings (sidebar radio)
    nav_radio = [r for r in at.radio if r.label == "Navigation Menu"][0]
    nav_radio.set_value("Settings").run()
    assert not at.exception
    assert at.session_state.current_page == "Settings"
    assert "OPENING SETTINGS" in _all_markdown_html(at)

    # 6. Settings -> Dashboard (sidebar radio)
    nav_radio = [r for r in at.radio if r.label == "Navigation Menu"][0]
    nav_radio.set_value("Dashboard").run()
    assert not at.exception
    assert at.session_state.current_page == "Dashboard"
    assert "INITIALIZING DASHBOARD" in _all_markdown_html(at)


def test_no_transition_on_theme_or_mode_switch_and_home_return():
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()
    [b for b in at.button if b.key == "landing_btn_enter"][0].click().run()

    # Switch Image -> Video mode in sidebar: MUST NOT trigger page transition overlay
    mode_radio = [r for r in at.radio if r.label == "Mode Selector"][0]
    mode_radio.set_value("Video").run()
    assert not at.exception
    assert at.session_state.inspection_mode == "Video"
    html = _all_markdown_html(at)
    assert "sv-nav-transition-overlay" not in html
    assert "sv-boot-hud-backdrop" not in html

    # Switch Dark -> Light Theme: MUST NOT trigger page transition overlay
    [b for b in at.button if b.key == "top_theme_toggle"][0].click().run()
    assert not at.exception
    assert at.session_state.theme == "Light Theme"
    html = _all_markdown_html(at)
    assert "sv-nav-transition-overlay" not in html
    assert "sv-boot-hud-backdrop" not in html

    # Navigate to New Inspection in Light Mode + Video Mode
    nav_radio = [r for r in at.radio if r.label == "Navigation Menu"][0]
    nav_radio.set_value("New Inspection").run()
    assert not at.exception
    html = _all_markdown_html(at)
    assert "sv-nav-transition-overlay" in html
    assert "OPENING VIDEO SURVEILLANCE" in html
    assert "#65A30D" in html  # Light Mode lime accent

    # Return to Landing Page via top HOME button
    [b for b in at.button if b.key == "top_navbar_home_btn"][0].click().run()
    assert not at.exception
    assert at.session_state.in_app is False
    html = _all_markdown_html(at)
    assert "sv-nav-transition-overlay" in html
    assert "RETURNING TO SAFETY PORTAL" in html
    assert at.session_state.get("pending_home_transition", False) is False
