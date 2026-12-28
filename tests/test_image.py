import numpy as np
import pytest
from PIL import Image

from pixelfence import ImageFormatError, image_hash, load_image, save_png


@pytest.mark.parametrize("channels", [3, 4])
@pytest.mark.parametrize("seed", range(5))
def test_png_save_and_reload_is_lossless(tmp_path, channels, seed):
    rng = np.random.default_rng(seed)
    array = rng.integers(0, 256, (17, 23, channels), dtype=np.uint8)
    path = save_png(array, tmp_path / "out.png")
    loaded = load_image(path)
    assert loaded.shape == array.shape
    assert np.array_equal(loaded, array)
    assert image_hash(loaded) == image_hash(array)


def test_fully_transparent_pixels_keep_their_colour(tmp_path):
    array = np.zeros((2, 2, 4), dtype=np.uint8)
    array[0, 0] = (12, 34, 56, 0)
    loaded = load_image(save_png(array, tmp_path / "t.png"))
    assert tuple(loaded[0, 0]) == (12, 34, 56, 0)


def test_loaded_images_are_read_only_and_arrays_are_copied():
    array = np.zeros((3, 3, 3), dtype=np.uint8)
    loaded = load_image(array)
    assert loaded is not array and array.flags.writeable
    with pytest.raises(ValueError):
        loaded[0, 0, 0] = 1


def test_hash_depends_on_shape_and_content():
    a = np.zeros((2, 6, 3), dtype=np.uint8)
    b = np.zeros((6, 2, 3), dtype=np.uint8)
    c = a.copy()
    c[0, 0, 0] = 1
    assert len({image_hash(a), image_hash(b), image_hash(c)}) == 3


def test_lossless_modes_are_normalised():
    grey = load_image(Image.new("L", (3, 2), 77))
    assert grey.shape == (2, 3, 3) and np.all(grey == 77)
    palette = Image.new("P", (2, 2))
    palette.putpalette([10, 20, 30] + [0] * 765)
    assert tuple(load_image(palette)[0, 0]) == (10, 20, 30)
    assert load_image(Image.new("LA", (2, 2), (5, 9))).shape == (2, 2, 4)


def test_exif_orientation_is_applied(tmp_path):
    img = Image.new("RGB", (4, 2), (200, 10, 10))
    exif = img.getexif()
    exif[0x0112] = 6  # rotate 90 degrees for display
    path = tmp_path / "rotated.jpg"
    img.save(path, exif=exif)
    assert load_image(path).shape == (4, 2, 3)


@pytest.mark.parametrize("mode", ["CMYK", "I;16", "F"])
def test_lossy_modes_are_rejected(mode):
    with pytest.raises(ImageFormatError):
        load_image(Image.new(mode, (2, 2)))


def test_invalid_arrays_are_rejected():
    with pytest.raises(ImageFormatError):
        load_image(np.zeros((2, 2), dtype=np.uint8))
    with pytest.raises(ImageFormatError):
        load_image(np.zeros((2, 2, 3), dtype=np.uint16))
    with pytest.raises(ImageFormatError):
        load_image(np.zeros((0, 2, 3), dtype=np.uint8))


def test_size_limit_and_bad_files(tmp_path):
    with pytest.raises(ImageFormatError):
        load_image(Image.new("RGB", (100, 100)), max_pixels=9_999)
    junk = tmp_path / "junk.png"
    junk.write_bytes(b"not an image")
    with pytest.raises(ImageFormatError):
        load_image(junk)
    with pytest.raises(FileNotFoundError):
        load_image(tmp_path / "missing.png")


def test_only_png_output_is_allowed(tmp_path):
    with pytest.raises(ImageFormatError):
        save_png(np.zeros((2, 2, 3), dtype=np.uint8), tmp_path / "out.jpg")
