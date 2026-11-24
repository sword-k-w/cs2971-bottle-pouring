"""Selection gestures at preview scale, independent of a display server."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from perception.volume.calibration_window import CalibrationWindow


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.window = CalibrationWindow.__new__(CalibrationWindow)
        self.window.w, self.window.h = 601, 801
        self.window.width, self.window.height = 3001, 4001
        self.window.viewport = (0, 0, 3001, 4001)
        for name in ("title", "help", "canvas", "action", "root"):
            setattr(self.window, name, Mock())

    def select(self, gestures, box=True):
        def interact(_):
            for method, x, y in gestures:
                getattr(self.window, method)(SimpleNamespace(x=x, y=y))
            self.window.confirm(None)
            self.window.action.set.assert_called_once_with("accept")

        self.window.root.wait_variable.side_effect = interact
        return self.window.select("Test", box=box)

    def test_reverse_drag_clamped_to_photo(self):
        result = self.select([("press", 100, 350), ("drag", 10, 100), ("release", -2, 80)])
        self.assertEqual(result, (0, 400, 501, 1351))

    def test_click_two_corners_and_redraw(self):
        gestures = []
        for x, y in [(2, 3), (25, 30), (20, 60), (50, 90)]:
            gestures.extend([("press", x, y), ("release", x, y)])
        self.assertEqual(self.select(gestures), (100, 300, 151, 151))

    def test_zoom_keeps_pixel_under_cursor_and_selection(self):
        window = self.window
        window.start = window.end = (750, 1000)
        window.box = False
        window.refresh = Mock()
        window.zoom(SimpleNamespace(x=150, y=200, delta=120))
        self.assertEqual(window.position(SimpleNamespace(x=150, y=200)), window.start)
        self.assertEqual(window.screen(window.start), (150, 200))

    def test_tick_needs_only_one_click(self):
        self.assertEqual(self.select([("press", 180, 240), ("release", 180, 240)], box=False), 1200)
