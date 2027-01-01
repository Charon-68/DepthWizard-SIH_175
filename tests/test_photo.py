import threading
import warnings
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest
import rasterio
from PIL import Image
from rasterio.transform import from_origin

from src.photo import PhotoError, read_photo


def picture(height=60, width=80):
    """Red rises to the right and green rises downwards, so any turn or flip shows."""
    rows, cols = np.mgrid[0:height, 0:width]
    return np.stack([cols * 255 // width, rows * 255 // height, rows * 0 + 90], -1).astype(np.uint8)


def write_tiff(path, bands, crs="EPSG:32643", transform=None, **more):
    bands = np.asarray(bands)
    transform = transform or from_origin(500000, 2000000, 0.6, 0.6)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # rasterio warns when there are no coordinates
        with rasterio.open(path, "w", driver="GTiff", count=len(bands), height=bands.shape[1],
                           width=bands.shape[2], dtype=bands.dtype, crs=crs,
                           transform=transform, **more) as file:
            file.write(bands)
    return path


@pytest.mark.parametrize("name", ["a.png", "a.jpg", "a.tif", "a.webp", "a.bmp"])
def test_ordinary_pictures_have_no_scale(tmp_path, name):
    Image.fromarray(picture()).save(tmp_path / name)
    photo = read_photo(tmp_path / name)
    assert photo.rgb.shape == (60, 80, 3) and photo.rgb.dtype == np.uint8
    assert abs(photo.rgb.astype(int) - picture()).mean() < 6
    assert photo.pixel is None and photo.crs is None and photo.valid.all()


def test_a_scale_can_be_given(tmp_path):
    Image.fromarray(picture()).save(tmp_path / "a.png")
    assert read_photo(tmp_path / "a.png", metres_per_pixel=0.6).pixel == (0.6, 0.6)
    for wrong in (0, -1, float("nan"), 5000):
        with pytest.raises(PhotoError, match="metres per pixel"):
            read_photo(tmp_path / "a.png", metres_per_pixel=wrong)


def test_a_phone_photo_is_turned_the_right_way_up(tmp_path):
    exif = Image.Exif()
    exif[0x0112] = 6  # the camera was held on its side
    Image.fromarray(np.rot90(picture())).save(tmp_path / "a.jpg", exif=exif, quality=95)
    photo = read_photo(tmp_path / "a.jpg")
    assert abs(photo.rgb.astype(int) - picture()).mean() < 6


def test_grey_palette_and_cmyk_pictures_become_colour(tmp_path):
    for mode in ("L", "P", "CMYK", "1", "LA"):
        path = tmp_path / f"{mode}.tif" if mode == "CMYK" else tmp_path / f"{mode}.png"
        Image.fromarray(picture()).convert("RGB").convert(mode).save(path)
        assert read_photo(path).rgb.shape == (60, 80, 3)


def test_transparent_pixels_are_marked_not_black_ground(tmp_path):
    alpha = np.full((60, 80), 255, np.uint8)
    alpha[:, :20] = 0
    Image.fromarray(np.dstack([picture(), alpha])).save(tmp_path / "a.png")
    photo = read_photo(tmp_path / "a.png")
    assert not photo.valid[:, :20].any() and photo.valid[:, 20:].all()


def test_each_deep_colour_is_stretched_by_itself(tmp_path):
    """Cartosat-2S gives its colours in different ranges. One stretch for all made photos green."""
    ranges = np.array([[143, 516], [223, 518], [166, 315]])  # red, green, blue over Bhubaneswar
    shares = np.random.default_rng(0).random((100, 120, 3))
    raw = (ranges[:, 0] + shares * (ranges[:, 1] - ranges[:, 0])).round().astype(np.uint16)
    photo = read_photo(write_tiff(tmp_path / "a.tif", raw.transpose(2, 0, 1)))
    assert np.ptp(photo.rgb.mean((0, 1))) < 6  # no colour rules
    assert (photo.rgb.max((0, 1)) > 240).all() and (photo.rgb.min((0, 1)) < 15).all()
    assert any("16-bit" in note and "itself" in note for note in photo.notes)
    Image.fromarray(raw[..., 0]).save(tmp_path / "grey16.png")
    grey = read_photo(tmp_path / "grey16.png").rgb
    assert grey.max() > 240 and (grey[..., 0] == grey[..., 2]).all()


def test_a_deep_colour_without_any_range_does_not_turn_black(tmp_path):
    """A band that is the same everywhere has no range of its own, so it is read like the others."""
    slope = np.linspace(200, 800, 12000).reshape(100, 120)
    raw = np.stack([slope, slope, np.full((100, 120), 500)])
    photo = read_photo(write_tiff(tmp_path / "a.tif", raw.astype(np.uint16)))
    assert 100 < photo.rgb[..., 2].mean() < 155


def test_geotiff_gives_ground_pixel_size_and_place(tmp_path):
    photo = read_photo(write_tiff(tmp_path / "a.tif", picture().transpose(2, 0, 1)))
    assert photo.pixel == pytest.approx((0.6, 0.6), rel=2e-3)
    assert photo.crs.to_epsg() == 32643 and photo.transform.a == 0.6


def test_pixel_size_is_measured_on_the_ground_in_any_coordinates(tmp_path):
    """Degrees are not metres, and web maps are stretched towards the poles."""
    bands = picture().transpose(2, 0, 1)
    degrees = write_tiff(tmp_path / "deg.tif", bands, "EPSG:4326",
                         from_origin(77.2, 60.0, 1e-5, 1e-5))
    height, width = read_photo(degrees).pixel
    assert height == pytest.approx(1.114, rel=2e-3)  # a hundred-thousandth degree at 60 north
    assert width == pytest.approx(0.558, rel=2e-3)
    web = write_tiff(tmp_path / "web.tif", bands, "EPSG:3857", from_origin(0, 8399738, 1, 1))
    assert read_photo(web).pixel == pytest.approx((0.5, 0.5), rel=1e-2)
    feet = write_tiff(tmp_path / "ft.tif", bands, "EPSG:2263", from_origin(1e6, 2e5, 1, 1))
    assert read_photo(feet).pixel == pytest.approx((0.3048, 0.3048), rel=2e-3)


def test_extra_bands_and_empty_borders_of_a_geotiff(tmp_path):
    bands = np.concatenate([picture().transpose(2, 0, 1), np.full((1, 60, 80), 200, np.uint8)])
    bands[:, :, :10] = 0
    photo = read_photo(write_tiff(tmp_path / "a.tif", bands, nodata=0, photometric="RGB",
                                  alpha="NO"))
    assert photo.rgb.shape == (60, 80, 3)
    assert not photo.valid[:, :10].any() and photo.valid[5:, 12:].all()


def test_a_huge_photo_is_read_smaller_with_a_matching_scale(tmp_path):
    path = write_tiff(tmp_path / "a.tif", picture(600, 800).transpose(2, 0, 1))
    photo = read_photo(path, most_pixels=120_000)
    assert photo.rgb.shape == (300, 400, 3)
    assert photo.pixel == pytest.approx((1.2, 1.2), rel=5e-3)
    assert photo.transform.a == pytest.approx(1.2)
    assert any("smaller" in note for note in photo.notes)
    Image.fromarray(picture(600, 800)).save(tmp_path / "b.png")
    assert read_photo(tmp_path / "b.png", 0.5, most_pixels=120_000).pixel == (1.0, 1.0)


@pytest.mark.parametrize("content, words", [
    (b"", "empty"), (b"hello, I am a text file", "not a picture"),
    (b"\x89PNG\r\n\x1a\n" + b"0" * 40, "damaged"), (None, "No such file"),
])
def test_bad_files_are_explained(tmp_path, content, words):
    path = tmp_path / "photo.png"
    if content is not None:
        path.write_bytes(content)
    with pytest.raises(PhotoError, match=words):
        read_photo(path)


def test_cut_off_small_and_folder_inputs_are_explained(tmp_path):
    Image.fromarray(np.random.default_rng(0).integers(0, 255, (200, 200, 3), np.uint8)).save(
        tmp_path / "whole.jpg")
    data = (tmp_path / "whole.jpg").read_bytes()
    (tmp_path / "cut.jpg").write_bytes(data[: len(data) // 2])
    with pytest.raises(PhotoError, match="cut off or damaged"):
        read_photo(tmp_path / "cut.jpg")
    with pytest.raises(PhotoError, match="folder"):
        read_photo(tmp_path)
    Image.fromarray(picture(10, 300)).save(tmp_path / "thin.png")
    with pytest.raises(PhotoError, match="too small"):
        read_photo(tmp_path / "thin.png")


def test_a_picture_that_claims_to_be_gigantic_is_refused_before_it_is_opened(tmp_path):
    path = tmp_path / "bomb.png"
    Image.new("1", (40_000, 40_000)).save(path)  # 200 kB on disk, 4.8 GB as colours
    with pytest.raises(PhotoError, match="too large"):
        read_photo(path)


def test_a_file_cannot_make_the_reader_fetch_something_else(tmp_path):
    """GDAL can open small text files that point to other files or web addresses."""
    secret = write_tiff(tmp_path / "secret.tif", picture().transpose(2, 0, 1))
    trick = tmp_path / "trick.tif"
    trick.write_text(f"""<VRTDataset rasterXSize="80" rasterYSize="60"><VRTRasterBand
        dataType="Byte" band="1"><SimpleSource><SourceFilename>{secret}</SourceFilename>
        <SourceBand>1</SourceBand></SimpleSource></VRTRasterBand></VRTDataset>""")
    with pytest.raises(PhotoError, match="not a picture"):
        read_photo(trick)


def test_a_program_disguised_as_a_photo_is_not_run(tmp_path):
    """Pillow hands EPS files to Ghostscript, whatever their name is."""
    path = tmp_path / "photo.jpg"
    path.write_bytes(b"%!PS-Adobe-3.0 EPSF-3.0\n%%BoundingBox: 0 0 100 100\nshowpage\n")
    with pytest.raises(PhotoError, match="not a picture"):
        read_photo(path)


def test_a_photo_of_nothing_gets_a_warning(tmp_path):
    Image.new("RGB", (60, 60), (3, 3, 3)).save(tmp_path / "black.png")
    assert any("one colour" in note for note in read_photo(tmp_path / "black.png").notes)
    Image.fromarray(picture()).save(tmp_path / "real.png")
    assert not any("one colour" in note for note in read_photo(tmp_path / "real.png").notes)


def test_four_unnamed_satellite_bands_are_blue_green_red_infrared(tmp_path):
    """Cartosat, Sentinel-2 and others order them by wavelength. Aerial files say what is red."""
    red, green, blue = np.full((3, 60, 80), 100, np.uint16)
    red[:, :60], green[:, :30], blue[:, 60:] = 900, 900, 900  # red at [30, 40]
    infrared = np.full((60, 80), 1000, np.uint16)
    path = write_tiff(tmp_path / "a.tif", [blue, green, red, infrared], photometric="MINISBLACK")
    photo = read_photo(path)
    assert photo.rgb[30, 40].tolist() == [255, 0, 0]
    assert any("infrared" in note and "--bands" in note for note in photo.notes)
    chosen = read_photo(path, bands=(1, 2, 3))
    assert chosen.rgb[30, 40].tolist() == [0, 0, 255] and not any(
        "infrared" in note for note in chosen.notes)
    eight = write_tiff(tmp_path / "b.tif", [b // 4 for b in (red, green, blue, infrared)],
                       photometric="RGB", alpha="NO")
    assert read_photo(eight).rgb[30, 40, 0] > read_photo(eight).rgb[30, 40, 2]


@pytest.mark.parametrize("bands", [(1, 2), (1, 2, 9), (0, 1, 2)])
def test_bands_that_do_not_exist_are_refused(tmp_path, bands):
    path = write_tiff(tmp_path / "a.tif", picture().transpose(2, 0, 1))
    with pytest.raises(PhotoError, match="band"):
        read_photo(path, bands=bands)


def test_a_tag_inside_a_tiff_cannot_name_another_file(tmp_path):
    """GDAL follows OVERVIEW_FILE when it reads a photo smaller, even to web addresses."""
    asked = []

    class Listening(BaseHTTPRequestHandler):
        def do_GET(self):
            asked.append(self.path)
            self.send_error(404)
        do_HEAD = do_GET

        def log_message(self, *_):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Listening)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    path = write_tiff(tmp_path / "a.tif", picture(1200, 1200).transpose(2, 0, 1), tiled=True)
    with rasterio.open(path, "r+") as file:
        file.update_tags(ns="OVERVIEWS",
                         OVERVIEW_FILE=f"/vsicurl/http://127.0.0.1:{server.server_port}/x.tif")
    read_photo(path, most_pixels=100_000)
    server.shutdown()
    server.server_close()
    assert asked == []


def test_a_reduced_tiff_without_a_place_keeps_its_width_on_the_ground(tmp_path):
    path = write_tiff(tmp_path / "a.tif", picture(600, 800).transpose(2, 0, 1), crs=None)
    photo = read_photo(path, 0.5, most_pixels=120_000)
    assert photo.rgb.shape[1] * photo.pixel[1] == pytest.approx(400)


@pytest.mark.parametrize(("kind", "fill"), [(np.uint16, 65535), (np.uint16, 0), (np.uint8, 0),
                                            (np.float32, -9999)])
def test_an_empty_border_that_the_file_does_not_mark_is_found(tmp_path, kind, fill):
    inner = picture(200, 240).transpose(2, 0, 1).astype(kind)
    bands = np.full((3, 260, 300), fill, kind)
    bands[:, 30:230, 30:270] = np.maximum(inner, 1)
    photo = read_photo(write_tiff(tmp_path / "a.tif", bands))
    assert not photo.valid[:29].any() and photo.valid[31:229, 31:269].all()
    assert np.ptp(photo.rgb[31:229, 31:269]) > 150
    assert any("border" in note for note in photo.notes)


def test_dark_places_inside_a_photo_are_not_holes(tmp_path):
    bands = picture(200, 240).transpose(2, 0, 1).copy()
    bands[:, 80:120, 80:140] = 0
    bands[:, 199, 10] = 0
    assert read_photo(write_tiff(tmp_path / "a.tif", bands)).valid.all()


def test_sixteen_bit_colour_png_keeps_its_steps(tmp_path):
    deep = np.linspace(200, 1800, 100 * 120, dtype=np.uint16).reshape(100, 120)
    with rasterio.open(tmp_path / "a.png", "w", driver="PNG", count=3, height=100, width=120,
                       dtype="uint16") as file:
        file.write(np.stack([deep] * 3))
    photo = read_photo(tmp_path / "a.png", 0.5)
    assert len(np.unique(photo.rgb)) > 100 and photo.pixel == (0.5, 0.5)


def test_an_impossible_pixel_size_in_a_file_is_refused(tmp_path):
    """Degrees that were saved as metres: a pixel would be a two hundredth of a millimetre."""
    path = write_tiff(tmp_path / "a.tif", picture().transpose(2, 0, 1),
                      transform=from_origin(500_000, 2_000_000, 4.5e-6, 4.5e-6))
    with pytest.raises(PhotoError, match="pixel size"):
        read_photo(path)


def test_a_photo_across_the_date_line_keeps_its_scale(tmp_path):
    path = write_tiff(tmp_path / "a.tif", picture().transpose(2, 0, 1), crs="EPSG:4326",
                      transform=from_origin(180 - 40 * 5e-6, -17, 5e-6, 5e-6))
    assert read_photo(path).pixel[1] == pytest.approx(0.532, abs=0.01)


def test_the_vertical_part_of_the_coordinates_is_left_out(tmp_path):
    path = write_tiff(tmp_path / "a.tif", picture().transpose(2, 0, 1), crs="EPSG:32643+5773")
    assert read_photo(path).crs == rasterio.CRS.from_epsg(32643)
