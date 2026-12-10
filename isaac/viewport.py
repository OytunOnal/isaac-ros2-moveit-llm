"""
Pick how much Isaac Sim draws, which sets how fast the simulation runs on this laptop.

Drawing the viewport takes most of each frame: with the arm holding still, the simulation runs
at 0.18 of real time at 1920x1080, 0.34 at 1280x720, 0.56 at 640x360 and 0.85 with the
viewport off. Physics is the same in every mode; only what is drawn changes.

    python isaacsim_send.py --file isaac/viewport.py --arg mode=off     batch runs, fastest
    python isaacsim_send.py --file isaac/viewport.py --arg mode=dev     watching while developing
    python isaacsim_send.py --file isaac/viewport.py --arg mode=video   recording
"""
import time

import isaacsim.core.experimental.utils.app as app_utils
from omni.kit.viewport.utility import get_active_viewport
import omni.timeline

# Viewport resolution in pixels, None for not drawn; each trades speed for detail as above.
MODES = {'off': None, 'dev': (640, 360), 'video': (1920, 1080)}

chosen = str(mode) if 'mode' in dir() else ''         # noqa: F821
if chosen not in MODES:
    raise ValueError(f'pass --arg mode=<{"|".join(MODES)}>')
viewport = get_active_viewport()
viewport.updates_enabled = MODES[chosen] is not None
if MODES[chosen]:
    viewport.resolution = MODES[chosen]
await app_utils.update_app_async(steps=20)                                 # noqa: F704

timeline = omni.timeline.get_timeline_interface()
start, sim_start = time.perf_counter(), timeline.get_current_time()
await app_utils.update_app_async(steps=120)                                # noqa: F704
rate = (timeline.get_current_time() - sim_start) / (time.perf_counter() - start)
print(f'viewport {chosen}: the simulation runs at {rate:.2f} of real time'
      + ('' if timeline.is_playing() else ' (paused: press Play to measure)'))
