import pytest

from dip_algo.color import color_conversion as cc

from ._golden import check_outputs, golden_params, load_inputs

CASES = {
    "COLOR_CONVERSION_1": lambda i: {"Gray_Scale_Video": cc.convert_rgb2gray(i.a)},
    "COLOR_CONVERSION_2": lambda i: dict(zip(["Y_Channel_Video", "U_Channel_Video", "V_Channel_Video"], cc.convert_rgb2yuv(i.a))),
    "COLOR_CONVERSION_4": lambda i: dict(zip(["H_Channel_Video", "S_Channel_Video", "L_Channel_Video"], cc.convert_rgb2hsl(i.a))),
    "COLOR_CONVERSION_5": lambda i: dict(zip(["H_Channel_Video", "S_Channel_Video", "P_Channel_Video"], cc.convert_rgb2hsp(i.a))),
    "COLOR_CONVERSION_6": lambda i: dict(zip(["Saturaed_Red_Channel_Video", "Saturaed_Green_Channel_Video", "Saturaed_Blue_Channel_Video"], cc.change_color_saturation(i.a))),
    "COLOR_CONVERSION_7": lambda i: dict(zip(["Red_Channel_Video", "Green_Channel_Video", "Blue_Channel_Video"], cc.split_rgb(i.a))),
    "COLOR_CONVERSION_8": lambda i: {"Red_Extracted_Video(In RGB)": cc.extract_red_color_in_rgb(i.a)},
    "COLOR_CONVERSION_9": lambda i: dict(zip(["Red_Channel_Video(Using Ruta)", "Blue_Channel_Video(Using Ruta)", "Yellow_Channel_Video(Using Ruta)"], cc.extract_rby_color_using_ruta(i.a))),
    "COLOR_CONVERSION_10": lambda i: dict(zip(["Normalized_Red_Channel_Video", "Normalized_Green_Channel_Video", "Normalized_Blue_Channel_Video", "Normalized_RGB_Video"], cc.convert_rgb2normalized_rgb(i.a))),
    "COLOR_CONVERSION_11": lambda i: dict(zip(["Pure_Red_Channel_Video", "Pure_Green_Channel_Video", "Pure_Blue_Channel_Video", "Pure_Yellow_Channel_Video"], cc.extract_pure_rgby_using_rgby_filtering(i.a))),
    "COLOR_CONVERSION_12": lambda i: dict(zip(["Red_Channel_Video", "Green_Channel_Video", "Blue_Channel_Video", "Yellow_Channel_Video"], cc.extract_rgby_color_using_ruta(i.a))),
    "COLOR_CONVERSION_13": lambda i: dict(zip(["Intensity_Channel_Video", "Red_Channel_Video", "Green_Channel_Video", "Blue_Channel_Video", "Yellow_Channel_Video"], cc.extract_irgby_color_using_itti(i.a))),
    "COLOR_CONVERSION_14": lambda i: dict(zip(["Red_Channel_Video", "Yellow_Channel_Video"], cc.extract_ry_color_using_basu(i.a))),
}


@pytest.mark.parametrize("case,in_dir,layout", golden_params("color_conversion", CASES))
def test_golden(case, in_dir, layout):
    inp, man = load_inputs(in_dir, layout)
    check_outputs(CASES[case](inp), in_dir, man)


@pytest.mark.parametrize("case,in_dir,layout", golden_params("image_processing", {"IMAGE_INTERPOLATION_1": 0}))
def test_extract_y_matches_driver_preprocessing(case, in_dir, layout):
    """The gray plane the original driver derives from a color frame (Y extraction)."""
    inp, _ = load_inputs(in_dir, layout)
    if inp.a.ndim == 3:
        import numpy as np

        np.testing.assert_array_equal(cc.extract_y_channel_in_rgb(inp.a), inp.gray)


def test_rejects_gray_input():
    import numpy as np

    with pytest.raises(ValueError):
        cc.convert_rgb2gray(np.zeros((4, 4), np.uint8))
