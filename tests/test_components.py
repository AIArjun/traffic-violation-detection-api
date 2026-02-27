"""
Tests for middleware, logging, and configuration modules.
Run: pytest tests/ -v
"""

import time
import pytest
from app.middleware import RateLimiter
from app.logging_config import setup_logging, RequestTimer, JSONFormatter
from app.config import Settings


class TestRequestTimer:
    def test_timer_measures_duration(self):
        with RequestTimer() as timer:
            time.sleep(0.05)
        assert timer.duration_ms >= 40  # At least 40ms
        assert timer.duration_ms < 200  # Less than 200ms

    def test_timer_starts_at_zero(self):
        timer = RequestTimer()
        assert timer.duration_ms == 0


class TestJSONFormatter:
    def test_formatter_produces_json(self):
        import json
        import logging

        formatter = JSONFormatter()
        record = logging.LogRecord(
            name="test",
            level=logging.INFO,
            pathname="test.py",
            lineno=1,
            msg="Test message",
            args=None,
            exc_info=None,
        )
        output = formatter.format(record)
        parsed = json.loads(output)
        assert parsed["level"] == "INFO"
        assert parsed["message"] == "Test message"
        assert "timestamp" in parsed


class TestSettings:
    def test_default_settings(self):
        s = Settings()
        assert s.DEVICE == "cpu"
        assert s.MAX_FILE_SIZE_MB == 10
        assert s.DEFAULT_CONFIDENCE == 0.5
        assert s.PORT == 8000


class TestDetectorUnit:
    def test_classes_defined(self):
        from app.detector import TrafficViolationDetector
        d = TrafficViolationDetector()
        assert "no_helmet" in d.CLASSES
        assert "red_light" in d.CLASSES
        assert "speed_violation" in d.CLASSES
        assert len(d.CLASSES) == 5

    def test_preprocess_rejects_invalid(self):
        from app.detector import TrafficViolationDetector
        d = TrafficViolationDetector()
        with pytest.raises(ValueError):
            d.preprocess_image(b"not an image")

    def test_demo_mode_returns_detections(self):
        import numpy as np
        from app.detector import TrafficViolationDetector
        d = TrafficViolationDetector()
        image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        results = d.detect(image, confidence_threshold=0.1)
        assert isinstance(results, list)
        assert len(results) > 0
        for r in results:
            assert "class" in r
            assert "confidence" in r
            assert "bbox" in r
