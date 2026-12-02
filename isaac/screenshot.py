"""
Save the viewport as a PNG without leaving the simulation paused.

Isaac's capture helper (isaacsim.test.utils, used by the isaac-sim-remote skill's
viewport_screenshot.py) pauses the timeline and leaves it paused; the ROS side then stopped
getting /clock and the true poses, and the next task failed. This resumes it.

    python isaacsim_send.py --file isaac/screenshot.py --arg output_path=C:/path/shot.png
"""
import isaacsim.core.experimental.utils.app as app_utils
import omni.timeline

if 'output_path' not in dir() or not str(output_path).endswith('.png'):    # noqa: F821
    raise ValueError('pass --arg output_path=<file>.png')

timeline = omni.timeline.get_timeline_interface()
was_playing = timeline.is_playing()
if not app_utils.is_extension_enabled('isaacsim.test.utils'):
    app_utils.enable_extension('isaacsim.test.utils')
    await app_utils.update_app_async(steps=5)
from isaacsim.test.utils.image_capture import capture_viewport_screenshot_async  # noqa: E402
await capture_viewport_screenshot_async(output_path)                          # noqa: F821
# The pause lands a few frames after the capture returns: resuming at once was undone.
await app_utils.update_app_async(steps=10)
if was_playing:
    timeline.play()
    await app_utils.update_app_async(steps=10)
print(f'Saved {output_path}; simulation {"playing" if timeline.is_playing() else "paused"}')
