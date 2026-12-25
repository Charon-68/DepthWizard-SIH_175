import numpy as np

from src.flythrough import Camera, hillshade, orbit, render_frame, soften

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


def test_nothing_is_drawn_in_front_of_the_photo():
    # The camera is 100 m south of the photo and 20 m up, so the near edge is at row 45 + 20f / 100.
    frame = render(*scene(), look_north(y=300))
    edge = 45 + 20 * (60 / np.tan(0.45)) / 100
    middle = frame[:, 60]
    assert (middle[int(edge) - 2] == GREEN).all()
    assert (middle[int(edge) + 2:] == SKY).all()


def test_a_wall_at_the_near_edge_is_drawn_down_to_the_ground():
    rgb, height = scene()
    rgb[190:], height[190:] = RED, 10
    frame = render(rgb, height, look_north(y=300))
    edge = 45 + 20 * (60 / np.tan(0.45)) / 100
    assert is_red(frame)[int(edge) - 2, 60] and not is_red(frame)[int(edge) + 2:, 60].any()


def test_the_sun_is_in_the_north_west():
    rows, columns = np.mgrid[0:50, 0:50].astype(np.float32)
    facing_north_west, facing_south_east = (rows + columns), -(rows + columns)
    assert hillshade(facing_north_west, 1)[25, 25] > hillshade(facing_south_east, 1)[25, 25]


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
    cameras = orbit(np.zeros((200, 200)), frames=8, metres_per_pixel=1)
    assert len(cameras) == 8
    for camera in cameras:
        to_centre = np.array([100 - camera.x, 100 - camera.y])
        facing = np.array([np.sin(camera.heading), -np.cos(camera.heading)])
        assert np.dot(to_centre, facing) / np.linalg.norm(to_centre) > 0.999


def test_soften_is_a_box_average_and_keeps_the_size():
    image = np.random.default_rng(0).integers(0, 255, (40, 50, 3)).astype(np.uint8)
    blurred = soften(image, radius=4)
    assert blurred.shape == image.shape
    np.testing.assert_allclose(blurred[20, 30], image[16:25, 26:35].mean((0, 1)), atol=0.05)


def test_flat_ground_is_drawn_without_stripes():
    # Up close one photo pixel covers many screen pixels, which must not be taken for a wall.
    rgb, height = scene()
    frame = render_frame(rgb, height, look_north(altitude=8, pitch=0.9), size=(960, 720),
                         metres_per_pixel=1, sky=SKY)
    ground = frame[(frame != SKY).any(-1)]
    assert len(np.unique(ground, axis=0)) == 1


def test_walls_do_not_repeat_the_roof_edge_as_streaks():
    # A photo from above has no walls in it. Copying the edge pixel down draws a barcode.
    rgb, height = scene()
    rgb[60:100, 60:140] = np.random.default_rng(0).integers(0, 255, (40, 80, 1))
    height[60:100, 60:140] = 40
    frame = render_frame(rgb, height, look_north(altitude=30), size=(240, 180),
                         metres_per_pixel=1, sky=SKY)
    wall = frame[92, 90:150, 0].astype(float)
    assert wall.std() < 15
