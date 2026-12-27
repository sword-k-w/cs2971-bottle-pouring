"""示教录制、轨迹处理、标定和日志分析工具。"""

from pathlib import Path

# 保留既有示范和实验记录目录，工具与测试共用。
RUNS = Path(__file__).resolve().parents[1] / "test" / "runs"
