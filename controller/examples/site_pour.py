"""持瓶臂 J6 现场入口。与 pouring.site_pour 共用同一套策略和交接校验。"""

from pouring.site_pour import bind_pulses, build_pulses

__all__ = ["bind_pulses", "build_pulses"]
