# 디지털 이미지 처리 알고리즘 모음

[English](README.en.md)

dip-algo는 영상처리·컴퓨터 비전 알고리즘을 모은 C++ 컬렉션을 Python(NumPy·Numba)으로 옮긴 것입니다. 원본 컬렉션에는 직접 구현한 알고리즘과, 논문 저자나 공개 프로젝트의 구현을 가져와 다듬은 알고리즘이 함께 들어 있습니다. 외부에서 온 코드의 출처와 라이선스는 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)에 있습니다. 이진화, 에지 검출, 잡음 제거, 모폴로지, 색 변환, 영상 개선, 레이블링, 광류, 스테레오 매칭 등 41개 모듈이 있습니다.

## 동기

대학원 시절부터 영상처리와 컴퓨터 비전 알고리즘을 하나의 라이브러리로 모으는 작업을 혼자 취미로 해 왔습니다. 알고리즘 부분은 OpenCV에 의존하지 않고 C/C++로 작성했습니다.

2012년부터 2015년까지 OpenCV 사용자 커뮤니티에 알고리즘 목록을 몇 차례 올리며 언젠가 코드를 공개하겠다고 했지만, 본업에 밀려 오랫동안 그러지 못했습니다. 이 저장소는 그 C++ 컬렉션을 Python으로 옮겨 그때의 약속을 지키려는 것입니다. 포팅한 코드는 원본 C++ 출력과 대조해 검증했고, 라이선스를 확인할 수 없는 코드는 넣지 않았습니다.

기본 동작은 원본 C++ 프로그램과 픽셀 단위로 같은 결과를 냅니다. 실수로 보이는 원본의 동작도 그대로 옮겼고, 그 내용은 각 알고리즘 문서에 적었습니다. 그중 몇 가지는 옵션으로 고친 동작을 고를 수 있습니다([원본 동작과 수정 동작](#원본-동작과-수정-동작) 참고). 교과서대로 구현한 알고리즘이 필요하다면 그 문서를 먼저 읽어 보세요. 알고리즘을 읽고 공부하는 용도로 만들었으며, 실제 제품에는 OpenCV나 scikit-image 같은 검증된 라이브러리를 권합니다.

## 요구 사항과 설치

* Python 3.13
* NumPy 2.5.5, opencv-python 5.1.0.95, Numba 0.68.1 (자동으로 설치됨)

Linux x86-64에서만 테스트했습니다.

```bash
git clone https://github.com/neverabandon80/dip-algo
cd dip-algo
pip install .
```

## 빠른 예제

```python
import cv2
from dip_algo.segmentation.image_binarization import ImageBinarizationConfig, run_integral_sauvola

image = cv2.imread("input.png", cv2.IMREAD_GRAYSCALE)
config = ImageBinarizationConfig(SAUVOLA_WINDOW_SIZE=15, SAUVOLA_K_VAL=0.3)
cv2.imwrite("result.png", run_integral_sauvola(image, config))
```

영상은 NumPy `uint8` 배열입니다. 그레이 영상은 `(H, W)`, 컬러 영상은 BGR 순서의 `(H, W, 3)`입니다. 함수는 새 배열을 돌려주고 입력을 바꾸지 않습니다. 파라미터는 모듈마다 있는 Config 데이터클래스의 필드이고, 기본값은 원본 프로그램의 값입니다.

## 명령줄

대부분의 함수는 명령줄에서도 실행할 수 있습니다. 모든 파라미터를 옵션으로 줄 수 있습니다.

```bash
dip-algo list
dip-algo image_binarization.run_integral_sauvola --help
dip-algo image_binarization.run_integral_sauvola input.png -o result.png --sauvola-window-size 15
dip-algo variational_of.run_variational_optical_flow frame1.png frame2.png -o flow.png
```

결과가 영상이면 영상 파일로 저장합니다. 숫자와 좌표는 JSON으로, 레이블 맵이나 광류 같은 배열은 `.npy`로 저장합니다.

## 원본 동작과 수정 동작

모든 함수는 기본으로 원본 프로그램의 동작을 재현합니다(`compat="original"`). 원본에 분명한 실수가 있는 일부 함수는 키워드 인자 `compat="fixed"`(명령줄에서는 `--compat fixed`)로 고친 결과를 돌려줍니다. 차이와 수정 결과의 검증 방법은 각 알고리즘 문서의 "Original vs fixed" 절에 적었습니다.

| 모듈 | 함수 |
|---|---|
| [`basic.image_processing`](docs/algorithms/image_processing.md#original-vs-fixed) | `resize_image_using_bilinear_cv` |
| [`filtering.image_blurring`](docs/algorithms/image_blurring.md#original-vs-fixed) | `run_convolution_for_blur`, `make_blurring_image`, `run_uniform_filtering`, `run_bartlett_filtering` |
| [`filtering.image_sharpening`](docs/algorithms/image_sharpening.md#original-vs-fixed) | `make_sharpening_image`, `run_high_boost_filtering`, `run_unsharpening_filtering` |
| [`morphology.distance_transform`](docs/algorithms/distance_transform.md#original-vs-fixed) | `run_distance_transform_using_sampled_function` |

```python
import cv2
from dip_algo.filtering.image_blurring import run_uniform_filtering

image = cv2.imread("input.png", cv2.IMREAD_GRAYSCALE)
blurred = run_uniform_filtering(image, compat="fixed")
```

## 갤러리

`examples/make_gallery.py`가 명령줄로 만든 결과입니다. 전체는 [docs/gallery.md](docs/gallery.md)(영어)에, 사진 출처는 [docs/images/ATTRIBUTION.md](docs/images/ATTRIBUTION.md)(영어)에 있습니다.

| 입력(합성 문서) | Otsu(전역 임계값) | Sauvola(국소 임계값) |
|---|---|---|
| ![합성 문서](docs/images/inputs/document.png) | ![Otsu](docs/images/gallery/otsu.png) | ![Sauvola](docs/images/gallery/sauvola.png) |

| 안개 사진 | 안개 제거(어두운 채널 사전 지식) | 색 치우침(합성 입력) | Gray World |
|---|---|---|---|
| ![안개 사진](docs/images/photos/haze.jpg) | ![안개 제거](docs/images/gallery/dehazing.jpg) | ![색 치우침](docs/images/inputs/color_cast.jpg) | ![Gray World](docs/images/gallery/gray_world.jpg) |

## 알고리즘

### 기본 영상 처리 (`dip_algo.basic`)

| 알고리즘 | 설명 | 출처 | 구현 | 일치한 case | 속도 비율 |
|---|---|---|---|---|---|
| [image_effect](docs/algorithms/image_effect.md) | 엠보싱, 디더링, 모자이크, 반전, 지터 등의 효과 | [일부 외부](THIRD_PARTY_NOTICES.md) | Numba | 10/10 (b) | 0.39 (0.20-1.05) |
| [image_processing](docs/algorithms/image_processing.md) | ROI 추출, 절반 축소, 크기 변경 2종 | 원 작성자 | NumPy, Numba | 4/4 | 0.35 (0.11-1.28) |
| [image_pyramid_generation](docs/algorithms/image_pyramid_generation.md) | 2x2 평균으로 만드는 4단계 피라미드 | 원 작성자 | Numba | 1/1 | 0.23 |

### 색 변환과 색 항상성 (`dip_algo.color`)

| 알고리즘 | 설명 | 출처 | 구현 | 일치한 case | 속도 비율 |
|---|---|---|---|---|---|
| [color_constancy](docs/algorithms/color_constancy.md) | Gray World, Shades of Gray, Max RGB 화이트 밸런스 | [외부](THIRD_PARTY_NOTICES.md) | Numba | 3/3 | 0.88 (0.48-0.89) |
| [color_conversion](docs/algorithms/color_conversion.md) | Gray, YUV, HSL, HSP, 정규화 RGB 변환과 색 채널 추출 | [일부 외부](THIRD_PARTY_NOTICES.md) | NumPy, Numba | 13/13 | 0.86 (0.54-1.44) |
| [color_split_and_merge](docs/algorithms/color_split_and_merge.md) | 20가지 색 공간을 8비트 평면으로 변환(HSI, CMYK, YIQ, Lab 등) | [일부 외부](THIRD_PARTY_NOTICES.md) | NumPy, Numba | 20/20 | 0.72 (0.41-1.02) |

### 에지, 코너, 특징, 템플릿 매칭 (`dip_algo.edges_features`)

| 알고리즘 | 설명 | 출처 | 구현 | 일치한 case | 속도 비율 |
|---|---|---|---|---|---|
| [corner_detection](docs/algorithms/corner_detection.md) | FAST-9, OAST 9-16 코너 검출과 비최대 억제 | [외부](THIRD_PARTY_NOTICES.md) | Numba | 2/2 | 1.39 (1.22-1.55) |
| [edge_detection](docs/algorithms/edge_detection.md) | 에지 검출 31종(Sobel 계열, Nevatia-Babu, Frei-Chen, DoG 등) | [일부 외부](THIRD_PARTY_NOTICES.md) | Numba | 30/31 (b, c, d) | 0.41 (0.06-1.31) |
| [hog_feature](docs/algorithms/hog_feature.md) | 64x128 영상의 HOG 특징 벡터 | 원 작성자 | NumPy | 1/1 | 0.06 |
| [local_binary_pattern](docs/algorithms/local_binary_pattern.md) | 국소 이진 패턴 영상 4종 | [외부](THIRD_PARTY_NOTICES.md) | Numba | 1/1 | 0.19 |
| [maximally_stable_extremal_regions](docs/algorithms/maximally_stable_extremal_regions.md) | 최대 안정 극값 영역(MSER) 검출 | [외부](THIRD_PARTY_NOTICES.md) | Numba | 1/1 | 0.60 |
| [saliency_detection](docs/algorithms/saliency_detection.md) | 주목 영역 검출 3종 | [일부 외부](THIRD_PARTY_NOTICES.md) | Numba, cv2 | 3/3 | 0.44 (0.42-0.55) |
| [template_matching](docs/algorithms/template_matching.md) | NCC, NGC를 이용한 템플릿 전체 탐색 | 원 작성자 | Numba, cv2 | 2/2 | 0.94-0.95 (a) |

### 대비·조명 개선 (`dip_algo.enhancement`)

| 알고리즘 | 설명 | 출처 | 구현 | 일치한 case | 속도 비율 |
|---|---|---|---|---|---|
| [clahe](docs/algorithms/clahe.md) | 대비 제한 적응 히스토그램 평활화(CLAHE) | [외부](THIRD_PARTY_NOTICES.md) | Numba | 1/1 | 1.31 |
| [dehazing](docs/algorithms/dehazing.md) | 어두운 채널 사전 지식을 이용한 안개 제거 | [일부 외부](THIRD_PARTY_NOTICES.md) | Numba | 1/1 | 0.02 |
| [image_enhancement](docs/algorithms/image_enhancement.md) | 히스토그램 기법, 감마, 로그, 선명화, 조명 보정(18종) | [일부 외부](THIRD_PARTY_NOTICES.md) | Numba | 18/18 | 0.57 (0.03-1.48) |
| [image_enhancement_ipol](docs/algorithms/image_enhancement_ipol.md) | 색 균형, 레티넥스, 포아송, 곡률 운동 기반 개선(11종) | [외부](THIRD_PARTY_NOTICES.md) | Numba, numpy.fft | 10/11 (d) | 0.39 (0.00-1.41) |
| [localized_contrast](docs/algorithms/localized_contrast.md) | 국소 최소·최대 맵을 이용한 대비 개선 | 원 작성자 | Numba | 1/1 | 0.62 |
| [multi_scale_retinex](docs/algorithms/multi_scale_retinex.md) | 색 복원을 포함한 다중 스케일 레티넥스 | [외부](THIRD_PARTY_NOTICES.md) | Numba | 1/1 | 0.57 |

### 평활화, 선명화, 잡음 필터 (`dip_algo.filtering`)

| 알고리즘 | 설명 | 출처 | 구현 | 일치한 case | 속도 비율 |
|---|---|---|---|---|---|
| [de_noising](docs/algorithms/de_noising.md) | 겹치는 패치의 DCT 계수를 임계 처리하는 잡음 제거 | [외부](THIRD_PARTY_NOTICES.md) | Numba | 1/1 | 0.20 |
| [edge_preserving_smoothing](docs/algorithms/edge_preserving_smoothing.md) | Kuwahara, Nagao-Matsuyama, 양방향 필터 | [일부 외부](THIRD_PARTY_NOTICES.md) | Numba | 4/4 | 0.82 (0.24-1.42) |
| [exact_gaussian](docs/algorithms/exact_gaussian.md) | 가우시안 합성곱 4종(표본 커널, Lindeberg, DFT, DCT) | [외부](THIRD_PARTY_NOTICES.md) | Numba, numpy.fft | 1/1 (c) | 0.22 |
| [gaussian_convolution](docs/algorithms/gaussian_convolution.md) | 가우시안 합성곱 8종(FIR, 박스, 재귀, DCT) | [외부](THIRD_PARTY_NOTICES.md) | Numba, numpy.fft | 1/1 | 0.84 |
| [image_blurring](docs/algorithms/image_blurring.md) | 박스, 균등, Bartlett 흐림 필터 | 원 작성자 | Numba | 4/4 | 0.78 (0.16-0.89) |
| [image_sharpening](docs/algorithms/image_sharpening.md) | 선명화 마스크, 하이부스트, 언샤프 필터 | 원 작성자 | NumPy, Numba | 3/3 | 0.70 (0.61-0.76) |
| [noise_removal](docs/algorithms/noise_removal.md) | 그레이·컬러 잡음 제거 필터와 잡음 생성(55종) | [일부 외부](THIRD_PARTY_NOTICES.md) | Numba | 55/55 (b) | 1.07 (0.01-1.32) |

### 화질, 유사도, 통계 (`dip_algo.metrics`)

| 알고리즘 | 설명 | 출처 | 구현 | 일치한 case | 속도 비율 |
|---|---|---|---|---|---|
| [histogram_distance](docs/algorithms/histogram_distance.md) | 두 영상의 히스토그램 사이 거리 7종 | [외부](THIRD_PARTY_NOTICES.md) | Numba | 1/1 | 0.82 |
| [image_quality_assessment](docs/algorithms/image_quality_assessment.md) | 두 영상의 PSNR, MSE, RMSE, NCC, ZNCC, MAD, SAD, SSD | 원 작성자 | Numba | 7/7 (b) | 0.65 (0.56-0.76) |
| [image_representation](docs/algorithms/image_representation.md) | 영상 전체의 평균, 표준편차, 최소·최대, 픽셀 비율 | 원 작성자 | NumPy, Numba | 4/4 | 0.18 (0.11-0.78) |
| [ssim](docs/algorithms/ssim.md) | 두 영상의 SSIM과 다중 스케일 SSIM | [외부](THIRD_PARTY_NOTICES.md) | Numba | 2/2 | 0.31 (0.30-0.32) |

### 형태학 연산과 거리 변환 (`dip_algo.morphology`)

| 알고리즘 | 설명 | 출처 | 구현 | 일치한 case | 속도 비율 |
|---|---|---|---|---|---|
| [distance_transform](docs/algorithms/distance_transform.md) | 표본 함수의 거리 변환 | [외부](THIRD_PARTY_NOTICES.md) | Numba | 1/1 | 0.87 |
| [morphology_processing](docs/algorithms/morphology_processing.md) | 그레이·이진 팽창, 침식, 열기, 닫기, 탑햇(58종) | 원 작성자 | NumPy, Numba | 58/58 | 0.65 (0.03-0.98) |

### 광류, 추적, 스테레오 정합 (`dip_algo.motion_stereo`)

| 알고리즘 | 설명 | 출처 | 구현 | 일치한 case | 속도 비율 |
|---|---|---|---|---|---|
| [blob_center_prediction](docs/algorithms/blob_center_prediction.md) | 프레임에서 밝은 덩어리를 찾고 칼만 필터로 중심을 예측 | [일부 외부](THIRD_PARTY_NOTICES.md) | Numba, cv2 | 1/1 | 0.31 (a) |
| [combined_local_global_of](docs/algorithms/combined_local_global_of.md) | 두 프레임 사이의 조밀 광류(CLG) | [외부](THIRD_PARTY_NOTICES.md) | Numba | 1/1 | 0.76 |
| [kanade_lucas_tomasi_tracker](docs/algorithms/kanade_lucas_tomasi_tracker.md) | 한 프레임에서 특징점을 골라 다음 프레임까지 추적 | [외부](THIRD_PARTY_NOTICES.md) | Numba, cv2 | 1/1 | 0.33 |
| [stereo_adaptive_weight](docs/algorithms/stereo_adaptive_weight.md) | 양방향 가중 패치를 이용한 시차 지도 | [외부](THIRD_PARTY_NOTICES.md) | Numba | 1/1 | 0.13 |
| [stereo_matching](docs/algorithms/stereo_matching.md) | 국소 탐색, NCC, MAD, SAD, SSD, NSSD 시차 지도 | 원 작성자 | Numba | 6/6 (b) | 0.13 (0.10-0.24) |
| [variational_of](docs/algorithms/variational_of.md) | 다중 격자 해법을 이용한 조밀 광류 | [외부](THIRD_PARTY_NOTICES.md) | Numba, cv2 | 1/1 | 0.77 |

### 이진화, 분할, 연결 성분 (`dip_algo.segmentation`)

| 알고리즘 | 설명 | 출처 | 구현 | 일치한 case | 속도 비율 |
|---|---|---|---|---|---|
| [image_binarization](docs/algorithms/image_binarization.md) | 이진화 24종(Otsu, Sauvola, Niblack, Kapur 등) | [일부 외부](THIRD_PARTY_NOTICES.md) | Numba | 22/24 (d) | 0.70 (0.19-1.28) |
| [image_labeling](docs/algorithms/image_labeling.md) | 연결 성분 레이블링, 형태 특징, 모멘트 | [일부 외부](THIRD_PARTY_NOTICES.md) | Numba, cv2 | 5/5 | 1.02 (0.90-1.13) (a) |
| [image_segmentation](docs/algorithms/image_segmentation.md) | RGB 값의 K-평균 분할 | 원 작성자 | Numba | 1/1 | 0.73 |

* **출처**: 원 작성자는 확인된 외부 코드가 없는 모듈, 외부는 모듈 전체가 외부 코드에서 온 모듈, 일부 외부는 일부 함수만 외부 코드에서 온 모듈입니다. 구분은 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)의 Part 열을 따릅니다.
* **구현**: Python 외에 쓴 것입니다. cv2는 원본이 OpenCV를 호출하는 곳에만 썼습니다.
* **일치한 case**: case는 원본 프로그램의 메뉴 항목 하나입니다. 비교한 출력이 모두 C++ 출력과 같은 case의 수를 적었습니다.
* **속도 비율**: Python 시간 / C++ 시간이며, 모듈에 속한 case의 중앙값(최소-최대)입니다. 1보다 작으면 C++ 프로그램보다 빠릅니다.
* (a) 일부 또는 전체 case를 별도 입력으로 쟀습니다(v0.1에서 측정). (b) 원본이 초기화하지 않은 메모리를 읽어서, 수정해 실행한 원본과 비교했습니다. (c) 같은 이유로 출력 일부를 비교하지 않았습니다. (d) 작은 입력 하나에서 결과가 다릅니다.

자세한 내용과 case별 수치는 [docs/verification.md](docs/verification.md)(영어)에 있습니다.

## 검증

원본 C++ 프로그램을 같은 OpenCV 버전(5.1.0)으로 빌드하고, 그 출력을 기준 데이터로 `tests/golden`에 저장했습니다. 테스트는 같은 입력으로 Python 코드를 실행해 결과를 비교합니다. 정수와 실수 모두 값이 정확히 같아야 하며, 허용 오차는 쓰지 않습니다.

| | 전체 | 일치 |
|---|---:|---:|
| case | 308 | 304 |
| 입력 세트 | 1432 | 1428 |
| 비교한 출력 | 2246 | 2243 |

나머지 네 case 가운데 셋은 출력이 하나씩 다르고(각각 1, 1, 6픽셀), 하나는 8x6 입력을 `ValueError`로 거부합니다. 이 중 세 case는 8x6 입력에서 원본이 영상 밖을 읽습니다. 기본값이 아닌 설정은 대부분 원본 프로그램이 아니라, 원본의 반복문을 그대로 옮긴 테스트 코드와 비교했습니다.

## 벤치마크

공통 입력으로 잰 306개 case 중 248개는 비율(Python 시간 / C++ 시간)이 1 이하이고, 305개는 1.5 이하입니다. 비율의 중앙값은 0.66, 최댓값은 1.55입니다. Python 시간은 0.2에서 0.1과 같은 조건으로 다시 쟀고, C++ 시간은 0.1에서 잰 값을 그대로 썼습니다.

| | |
|---|---|
| CPU | AMD Ryzen 9 3900X |
| OS | Ubuntu 22.04.5, Linux 6.8 |
| Python | 3.13.5, NumPy 2.5.5, opencv-python 5.1.0.95, Numba 0.68.1 |
| C++ 원본 알고리즘 코드 | GCC 11.4, `-O2 -ffp-contract=off`, assert 켬, 64비트 |
| OpenCV 5.1.0 | GCC 14.2로 빌드, 기본 설정 |
| 방법 | 720x480 합성 영상(HOG는 64x128), 1스레드, 예비 실행 2회 뒤 40회의 중앙값 |

C++ 컴파일 옵션을 바꾸면 비율도 달라집니다.

## 제약 사항

* **첫 호출**: Numba는 함수를 처음 호출할 때 컴파일합니다. 벤치마크에서는 최대 약 5초가 걸렸습니다. 컴파일한 코드는 캐시에 남아 다음 실행부터 쓰입니다.
* **포함하지 않은 것**: 라이선스 사유로 원본의 일부 알고리즘은 포함하지 않았습니다. 마우스로 영역을 고르는 대화형 기능도 포함하지 않았습니다.
* **영상 크기**: 원본은 고정된 720x480 작업 버퍼 때문에 일부 알고리즘(`dehazing`, `image_pyramid_generation` 등)이 720x480 또는 최대 720x480픽셀에서만 동작합니다. Python 코드는 이 제한이 없습니다. 원본이 동작하지 않는 크기의 결과는 원본과 비교하지 않았습니다.
* **축소한 입력**: 원본 프로그램은 일부 알고리즘을 실행하기 전에 영상을 절반으로 줄입니다. Python 코드는 줄이지 않으므로, 같은 결과를 얻으려면 이미 줄인 영상을 넣어야 합니다. `de_noising`, `gaussian_convolution`, `exact_gaussian`, `image_quality_assessment`, `ssim`, `histogram_distance`, 그리고 `image_enhancement_ipol`의 미드웨이 평활화가 여기에 해당합니다.
* **오류**: 원본의 디버그 빌드가 assert로 멈추는 조건에서는 `ValueError`를 냅니다.
* **난수**: 잡음이나 지터를 더하는 함수는 Linux(glibc)의 `rand()`를 재현하며 기본 시드는 1입니다. Windows에서 빌드한 원본과는 값이 다릅니다.
* **HOG**: `extract_hog_feature`는 특징 벡터만 돌려줍니다. 원본은 특징을 그린 영상도 만듭니다.

## 테스트

```bash
pip install -e ".[test]"
pytest
```

4116 passed, 8 xfailed가 나와야 합니다. 예상된 실패 8개는 위의 네 case를 메모리 배치 두 가지로 각각 실행한 것입니다.

## 라이선스

Copyright (C) 2026 neverabandon80

GPL-3.0-only입니다. [LICENSE](LICENSE)를 참고하세요. 일부 모듈에는 다른 프로젝트에서 가져온 코드가 들어 있습니다. [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)를 참고하세요.
