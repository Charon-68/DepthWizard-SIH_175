import numpy as np

from src.flythrough import Camera, orbit, render_frame

SKY = (10, 20, 30)
GREEN, RED = (0, 200, 0), (200, 0, 0)


def scene(size=200):
    rgb = np.zeros((size, size, 3), np.uint8) + np.array(GREEN, np.uint8)
    return rgb, np.zeros((size, size), np.float32)


def look_north(**kwargs):
    """Stand south of the scene and look north (towards row 0)."""
    defaults = dict(x=100, y=199, altitude=20, heading=0, pitch=0)
    return Camera(**(defaults | kwargs))


def render(rgb, height, camera):
    return render_frame(rgb, height, camera, size=(120, 90), metres_per_pixel=1, sky=SKY,
                        shade=False)


def is_red(frame):
    return (frame[..., 0] > 150) & (frame[..., 1] < 50)


def test_flat_ground_fills_the_view_below_the_horizon_only():
    frame = render(*scene(), look_north())
    assert frame.shape == (90, 120, 3)
    assert (frame[0] == SKY).all()
    assert (frame[-1] == GREEN).all()


def test_a_tall_block_rises_above_the_ground_and_hides_what_is_behind():
    rgb, height = scene()
    rgb[60:80, 90:110], height[60:80, 90:110] = RED, 40
    tall = is_red(render(rgb, height, look_north()))
    flat = is_red(render(rgb, height * 0, look_north()))
    assert tall.sum() > 4 * flat.sum()
    # Taller than the camera, so it must reach above the horizon (the middle row).
    assert tall[:45].any() and not flat[:45].any()


def test_left_and_right_are_not_mirrored():
    rgb, height = scene()
    rgb[60:100, 140:180] = RED  # east, so on the right when looking north
    columns = np.nonzero(is_red(render(rgb, height, look_north())))[1]
    assert columns.min() > 60


def test_orbit_circles_the_centre_and_always_faces_it():
    cameras = orbit((200, 200), frames=8, metres_per_pixel=1)
    assert len(cameras) == 8
    for camera in cameras:
        to_centre = np.array([100 - camera.x, 100 - camera.y])
        facing = np.array([np.sin(camera.heading), -np.cos(camera.heading)])
        assert np.dot(to_centre, facing) / np.linalg.norm(to_centre) > 0.999
