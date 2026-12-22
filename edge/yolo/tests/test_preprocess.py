import numpy as np
import pytest

from preprocess import PAD_VALUE, Letterbox, PreprocessError, clip_boxes, preprocess, restore_boxes

SIZE = (416, 416)


def bgr(h, w, value=200):
    return np.full((h, w, 3), value, dtype=np.uint8)


def test_output_tensor_shape_and_dtype():
    tensor, lb = preprocess(bgr(480, 640), SIZE)
    assert tensor.shape == (1, 3, 416, 416)
    assert tensor.dtype == np.float32
    assert tensor.flags["C_CONTIGUOUS"]
    assert lb == Letterbox(ratio=0.65, image_h=480, image_w=640, input_h=416, input_w=416)


def test_values_are_not_normalized_and_padding_is_114():
    tensor, _ = preprocess(bgr(480, 640, 200), SIZE)
    # 640x480 → 416x312, 위쪽 312행은 원본 값, 나머지는 114
    assert np.all(tensor[0, :, :312, :] == 200)
    assert np.all(tensor[0, :, 312:, :] == PAD_VALUE)


def test_portrait_image_is_placed_top_left():
    tensor, lb = preprocess(bgr(832, 416, 10), SIZE)
    assert lb.ratio == 0.5
    assert np.all(tensor[0, :, :, :208] == 10)
    assert np.all(tensor[0, :, :, 208:] == PAD_VALUE)


def test_channel_order_is_kept_as_bgr():
    image = np.zeros((416, 416, 3), dtype=np.uint8)
    image[..., 0], image[..., 1], image[..., 2] = 1, 2, 3
    tensor, _ = preprocess(image, SIZE)
    assert [tensor[0, c, 0, 0] for c in range(3)] == [1, 2, 3]


def test_small_image_is_upscaled():
    tensor, lb = preprocess(bgr(104, 208), SIZE)
    assert lb.ratio == 2.0
    assert np.all(tensor[0, :, :208, :] == 200)


@pytest.mark.parametrize(
    "image",
    [
        None,
        [[1, 2, 3]],
        np.zeros((10, 10, 3), dtype=np.float32),
        np.zeros((10, 10), dtype=np.uint8),
        np.zeros((10, 10, 4), dtype=np.uint8),
        np.zeros((0, 10, 3), dtype=np.uint8),
    ],
)
def test_invalid_images_are_rejected(image):
    with pytest.raises(PreprocessError):
        preprocess(image, SIZE)


@pytest.mark.parametrize("size", [(416,), (0, 416), (416, 400), (-32, 416)])
def test_invalid_input_size_is_rejected(size):
    with pytest.raises(PreprocessError):
        preprocess(bgr(10, 10), size)


def test_extreme_aspect_ratio_is_rejected():
    with pytest.raises(PreprocessError):
        preprocess(bgr(1, 5000), SIZE)


def test_restore_boxes_round_trip():
    _, lb = preprocess(bgr(480, 640), SIZE)
    original = np.array([[100.0, 50.0, 300.0, 400.0]])
    in_model = original * lb.ratio
    np.testing.assert_allclose(restore_boxes(in_model, lb), original, rtol=1e-5)


def test_restore_boxes_clips_to_image():
    lb = Letterbox(0.5, 100, 200, 416, 416)
    restored = restore_boxes(np.array([[-10.0, -10.0, 150.0, 80.0]]), lb)
    np.testing.assert_allclose(restored, [[0, 0, 200, 100]])
    unclipped = restore_boxes(np.array([[-10.0, -10.0, 150.0, 80.0]]), lb, clip=False)
    np.testing.assert_allclose(unclipped, [[-20, -20, 300, 160]])


def test_clip_boxes_returns_copy():
    lb = Letterbox(1.0, 100, 100, 416, 416)
    boxes = np.array([[-5.0, 0.0, 120.0, 50.0]], dtype=np.float32)
    clipped = clip_boxes(boxes, lb)
    assert boxes[0, 0] == -5.0
    np.testing.assert_allclose(clipped, [[0, 0, 100, 50]])
