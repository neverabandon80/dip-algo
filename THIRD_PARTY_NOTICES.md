# Third-party notices

dip-algo is licensed under GPL-3.0-only (see [LICENSE](LICENSE)). Some modules are Python ports of code derived from the projects below. All of it was modified: it was translated to Python, and only the parts this package uses were ported. Modules not listed here have no known third-party code. Modules are named without their subpackage; the full import path is `dip_algo.<subpackage>.<module>` (the [algorithm tables](README.en.md#algorithms) are grouped by subpackage).

## GPL and LGPL code

Distributed here under version 3 of the GNU General Public License.

| Module | Part | Origin | Copyright | Original license | Source |
|---|---|---|---|---|---|
| `blob_center_prediction` | blob detection through `image_labeling.run_8way_labeling` | cvBlob | Copyright (C) 2007 by Cristóbal Carnero Liñán | LGPL-3.0-or-later | https://github.com/Steelskin/cvblob |
| `color_constancy` | all | m19404 ColorConstancy | Copyright (C) 2012 by pi19404 | GPL-3.0-or-later | https://github.com/pi19404/m19404/tree/master/ColorConstancy |
| `color_split_and_merge` | Kender HSI, l1l2l3, normalized RGB, I1I2I3, SCT | Fourier 0.8 | Copyright (C) 2008, M. Emre Celebi | GPL-2.0-or-later | https://sourceforge.net/projects/fourier-ipal/ |
| `corner_detection` | all (this row: OAST 9-16; `oast9_16_detect_corner_nms` is a wrapper of detect → NMS, same call order as agastDemo demo.cc) | agastDemo | Copyright (C) 2010 Elmar Mair | GPL-3.0-or-later | https://sourceforge.net/projects/agast/ |
| `de_noising` | all | IPOL ys-dct | Copyright (c) 2010, Guoshen Yu, Guillermo Sapiro | GPL-3.0-or-later | https://www.ipol.im/pub/art/2011/ys-dct/ |
| `dehazing` | atmospheric light through `color_constancy._k_channel_max` (per-channel maximum from `maxRGB::process`; the dark channel prior steps are not from this source) | m19404 ColorConstancy | Copyright (C) 2012 by pi19404 | GPL-3.0-or-later | https://github.com/pi19404/m19404/tree/master/ColorConstancy |
| `distance_transform` | all | dt | Copyright (C) 2006 Pedro Felzenszwalb | GPL-2.0-or-later | https://cs.brown.edu/people/pfelzens/dt/ |
| `edge_detection` | `run_classic_edge_detectors` | IPOL 2015/35 | Copyright (c) 2011-2013, Haldo Sponton; Copyright (c) 2011-2013, Juan Cardelino | GPL-3.0-or-later | https://www.ipol.im/pub/art/2015/35/ |
| `edge_detection` | `run_adaptive_edge_detection` | parnham/plugins | Dan Parnham | GPL-3.0 | https://github.com/parnham/plugins |
| `edge_preserving_smoothing` | Kuwahara, bilateral | Fourier 0.8 | Copyright (C) 2008, M. Emre Celebi | GPL-2.0-or-later | https://sourceforge.net/projects/fourier-ipal/ |
| `exact_gaussian` | all | IPOL 2016/117 | Copyright (C) 2014, 2015, Ives Rey-Otero, CMLA ENS Cachan | GPL-3.0-or-later | https://www.ipol.im/pub/art/2016/117/ |
| `gaussian_convolution` | all | IPOL 2013/87 | Copyright (c) 2010-2013, Pascal Getreuer | GPL-3.0-or-later or simplified BSD; used here under the GPL | https://www.ipol.im/pub/art/2013/87/ |
| `image_binarization` | Renyi entropy (`run_kapur`), `run_prewitt`, `run_zack`, `run_shanbhag` | Fiji Auto_Threshold | Copyright (C) 2009 - 2023 Fiji developers | GPL-3.0-or-later | https://github.com/fiji/Auto_Threshold |
| `image_binarization` | `run_prewitt` (through Auto_Threshold) | HistThresh | Antti Niemistö, 2004 | GPL-2.0-or-later | http://www.cs.tut.fi/~ant/histthresh/ (archived) |
| `image_binarization` | Kapur, Renyi, Shanbhag | Fourier 0.8 | Copyright (C) 2008, M. Emre Celebi | GPL-2.0-or-later | https://sourceforge.net/projects/fourier-ipal/ |
| `image_binarization` | `run_thresholding_using_local_mean` | zbar | Copyright (C) 2008-2009 Timothy B. Terriberry | LGPL-2.1-or-later | https://github.com/mmalecki/zbar/blob/master/zbar/qrcode/binarize.c |
| `image_enhancement` | histogram expansion and smoothing | Fourier 0.8 | Copyright (C) 2008, M. Emre Celebi | GPL-2.0-or-later | https://sourceforge.net/projects/fourier-ipal/ |
| `image_enhancement_ipol` | all (this row: `run_contrast_enhancement_using_pae`) | IPOL lps-pae | Copyright (c) 2011 Catalina Sbert | GPL-3.0-or-later | https://www.ipol.im/pub/art/2012/lps-pae/ |
| `image_enhancement_ipol` | all (this row: gray and color balance) | IPOL llmps-scb | Copyright 2009-2011 IPOL Image Processing On Line | GPL-3.0-or-later | https://www.ipol.im/pub/art/2011/llmps-scb/ |
| `image_enhancement_ipol` | all (this row: midway equalization) | IPOL glmt-mire | Copyright 2012 IPOL Image Processing On Line | GPL-3.0-or-later | https://www.ipol.im/pub/art/2012/glmt-mire/ |
| `image_enhancement_ipol` | all (this row: `run_gray_scale_retinex_pde`) | IPOL lmps_rpe | Copyright 2009-2011 IPOL Image Processing On Line | GPL-3.0-or-later | https://www.ipol.im/pub/art/2011/lmps_rpe/ |
| `image_enhancement_ipol` | all (this row: screened Poisson (SPE)) | IPOL 2014/84 | Copyright 2013 IPOL Image Processing On Line; Copyright 2012 Universitat de les Illes Balears | GPL-3.0-or-later | https://www.ipol.im/pub/art/2014/84/ |
| `image_enhancement_ipol` | all (this row: mean curvature motion, AMSS) | IPOL cm_fds | Copyright 2009, 2010 IPOL Image Processing On Line; Copyright (c) 2010 Adina Ciomaga | GPL-3.0-or-later (source headers; the README says LGPL) | https://www.ipol.im/pub/art/2011/cm_fds/ |
| `image_enhancement_ipol` | all (this row: `improve_quality_using_stack_filtering`) | IPOL 2013/53 | Copyright (C) 2010-2012, Marco Mondelli | LGPL-3.0-or-later | https://www.ipol.im/pub/art/2013/53/ |
| `image_enhancement_ipol` | all (this row: selective contrast adjustment) | IPOL 2013/41 | Copyright 2012 IPOL Image Processing On Line | GPL-3.0-or-later | https://www.ipol.im/pub/art/2013/41/ |
| `image_labeling` | `run_8way_labeling`, `run_labeling` | cvBlob | Copyright (C) 2007 by Cristóbal Carnero Liñán | LGPL-3.0-or-later | https://github.com/Steelskin/cvblob |
| `image_labeling` | union-find labeling, shape descriptors, moments | Fourier 0.8 | Copyright (C) 2008, M. Emre Celebi | GPL-2.0-or-later | https://sourceforge.net/projects/fourier-ipal/ |
| `maximally_stable_extremal_regions` | all | idiap/mser | Copyright (c) 2011 Idiap Research Institute, written by Charles Dubout | GPL-3.0-only | https://github.com/idiap/mser |
| `multi_scale_retinex` | all | retinex.cpp, based on the GIMP GRetinex plug-in | Copyright (C) 2009 MAO Y.B; 2003 Fabien Pelisson | GPL-2.0-or-later | http://read.pudn.com/downloads152/sourcecode/graph/texture_mapping/660686/Retinex/retinex.cpp__.htm (archived) |
| `noise_removal` | `run_constant_time_median_filtering` | ctmf | Copyright (C) 2006 Simon Perreault | GPL-3.0-or-later | http://nomis80.org/ctmf.html (archived) |
| `noise_removal` | 3x3 and 5x5 Wiener | zbar | Copyright (C) 2008-2009 Timothy B. Terriberry | LGPL-2.1-or-later | https://github.com/mmalecki/zbar/blob/master/zbar/qrcode/binarize.c |
| `noise_removal` | most other gray filters and all vector filters (listed in the module docstring) | Fourier 0.8 | Copyright (C) 2008, M. Emre Celebi | GPL-2.0-or-later | https://sourceforge.net/projects/fourier-ipal/ |
| `stereo_adaptive_weight` | all | IPOL 2015/123 | Copyright (c) 2014-2015, Laura F. Julia, Pascal Monasse; Copyright (c) 2012-2015, Pauline Tan, Pascal Monasse; Copyright (c) 2012-2014, Pascal Monasse | GPL-3.0-or-later | https://www.ipol.im/pub/art/2015/123/ |

The version of Auto_Threshold that `run_prewitt` corresponds to has no license header in the file. The license is taken from the present Fiji repository (GPL-3.0-or-later) and from HistThresh (GPL-2.0-or-later).

## Public domain code

| Module | Part | Origin | Source |
|---|---|---|---|
| `color_conversion` | `convert_rgb2hsp`, `change_color_saturation` | Darel Rex Finley, 2006 | http://alienryderflex.com/hsp.html, http://alienryderflex.com/saturation.html |
| `kanade_lucas_tomasi_tracker` | all | KLT, Stan Birchfield | https://cecas.clemson.edu/~stb/klt/ |
| `noise_removal` | selection step of `run_classical_median_filtering` | `wirth.c`, N. Devillard | http://ndevilla.free.fr/median/median/src/wirth.c |

## Code under permissive licenses

### Graphics Gems IV `clahe.c`, Karel Zuiderveld

* Module: `clahe` (whole module)
* License: Graphics Gems EULA
* Source: https://github.com/erich666/GraphicsGems

This license is not a standard open-source license. The code is distributed here together with GPL-3.0 code. The text of the original code is not claimed as our own.

```text
This code repository predates the concept of Open Source, and predates most licenses along such lines. As such, the official license truly is:

EULA: The Graphics Gems code is copyright-protected. In other words, you cannot claim the text of the code as your own and resell it. Using the code is permitted in any program, product, or library, non-commercial or commercial. Giving credit is not required, though is a nice gesture. The code comes as-is, and if there are any flaws or problems with any Gems code, nobody involved with Gems - authors, editors, publishers, or webmasters - are to be held responsible. Basically, don't be a jerk, and remember that anything free comes with no guarantee.
```

### rgbhsv, Petr Kobalicek

* Module: `color_conversion` (`convert_rgb2hsl`)
* License: zlib License
* Source: https://github.com/wqren/rgbhsv (mirror; the original repository is gone)

This is an altered version.

```text
RgbHsv - Optimized Conversion Between RGB and HSV (SSE/SSE2)
Copyright (c) 2013-2014, Petr Kobalicek <kobalicek.petr@gmail.com>

This software is provided 'as-is', without any express or implied
warranty. In no event will the authors be held liable for any damages
arising from the use of this software.

Permission is granted to anyone to use this software for any purpose,
including commercial applications, and to alter it and redistribute it
freely, subject to the following restrictions:

1. The origin of this software must not be misrepresented; you must not
   claim that you wrote the original software. If you use this software
   in a product, an acknowledgment in the product documentation would be
   appreciated but is not required.
2. Altered source versions must be plainly marked as such, and must not be
   misrepresented as being the original software.
3. This notice may not be removed or altered from any source distribution.
```

### IPOL 2015/44 (CLG optical flow)

* Module: `combined_local_global_of` (whole module)
* License: BSD 2-Clause
* Source: https://www.ipol.im/pub/art/2015/44/

The zoom and bicubic interpolation code carries the notice "Copyright (C) 2012, Javier Sánchez Pérez".

```text
Copyright (c) 2012, Jorge Jara, José Delpiano, Mauricio Cerda and Steffen Härtel
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.

* Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
POSSIBILITY OF SUCH DAMAGE.
```

### fast-C-src 2.1, Edward Rosten

* Module: `corner_detection` (all; this section: FAST-9)
* License: BSD 3-Clause
* Source: https://www.edwardrosten.com/work/fast.html

```text
Copyright (c) 2006, 2008 Edward Rosten
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions
are met:


    *Redistributions of source code must retain the above copyright
     notice, this list of conditions and the following disclaimer.

    *Redistributions in binary form must reproduce the above copyright
     notice, this list of conditions and the following disclaimer in the
     documentation and/or other materials provided with the distribution.

    *Neither the name of the University of Cambridge nor the names of 
     its contributors may be used to endorse or promote products derived 
     from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
A PARTICULAR PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR
CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF
LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

### m19404 OpenVisionLibrary `Histogram.cpp`, Prashant Iyengar

* Module: `histogram_distance` (whole module)
* License: Apache-2.0
* Source: https://github.com/pi19404/m19404/tree/master/OpenVisionLibrary/ImgProc

The full license text is in [licenses/Apache-2.0.txt](licenses/Apache-2.0.txt). The code was changed: it was ported to Python.

```text
Copyright [2013][prashant iyengar] The Apache Software Foundation

Licensed under the Apache License, Version 2.0.
```

### OpenCV 2.4.5 `histogram.cpp`

* Module: `histogram_distance` (histogram comparison formulas)
* License: BSD 3-Clause
* Source: https://opencv.org

```text
IMPORTANT: READ BEFORE DOWNLOADING, COPYING, INSTALLING OR USING.

 By downloading, copying, installing or using the software you agree to this license.
 If you do not agree to this license, do not download, install,
 copy or use the software.


           Intel License Agreement
       For Open Source Computer Vision Library

Copyright (C) 2000, Intel Corporation, all rights reserved.
Third party copyrights are property of their respective owners.

Redistribution and use in source and binary forms, with or without modification,
are permitted provided that the following conditions are met:

  * Redistribution's of source code must retain the above copyright notice,
    this list of conditions and the following disclaimer.

  * Redistribution's in binary form must reproduce the above copyright notice,
    this list of conditions and the following disclaimer in the documentation
    and/or other materials provided with the distribution.

  * The name of Intel Corporation may not be used to endorse or promote products
    derived from this software without specific prior written permission.

This software is provided by the copyright holders and contributors "as is" and
any express or implied warranties, including, but not limited to, the implied
warranties of merchantability and fitness for a particular purpose are disclaimed.
In no event shall the Intel Corporation or contributors be liable for any direct,
indirect, incidental, special, exemplary, or consequential damages
(including, but not limited to, procurement of substitute goods or services;
loss of use, data, or profits; or business interruption) however caused
and on any theory of liability, whether in contract, strict liability,
or tort (including negligence or otherwise) arising in any way out of
the use of this software, even if advised of the possibility of such damage.
```

### CxImage, Davide Pizzolato

* Module: `image_effect` (`make_simple_jittered_image_using_gray`)
* License: CxImage License
* Source: https://sourceforge.net/projects/cximage/

This is an altered version. `image_enhancement` (`run_histogram_normalization_ver1`) is derived from CxImage too, under the same terms.

```text
COPYRIGHT NOTICE, DISCLAIMER, and LICENSE:

CxImage version 6.0.0 02/Feb/2008

CxImage : Copyright (C) 2001 - 2008, Davide Pizzolato

Original CImage and CImageIterator implementation are:
Copyright (C) 1995, Alejandro Aguilar Sierra (asierra(at)servidor(dot)unam(dot)mx)

Covered code is provided under this license on an "as is" basis, without warranty
of any kind, either expressed or implied, including, without limitation, warranties
that the covered code is free of defects, merchantable, fit for a particular purpose
or non-infringing. The entire risk as to the quality and performance of the covered
code is with you. Should any covered code prove defective in any respect, you (not
the initial developer or any other contributor) assume the cost of any necessary
servicing, repair or correction. This disclaimer of warranty constitutes an essential
part of this license. No use of any covered code is authorized hereunder except under
this disclaimer.

Permission is hereby granted to use, copy, modify, and distribute this
source code, or portions hereof, for any purpose, including commercial applications,
freely and without fee, subject to the following restrictions: 

1. The origin of this software must not be misrepresented; you must not
claim that you wrote the original software. If you use this software
in a product, an acknowledgment in the product documentation would be
appreciated but is not required.

2. Altered source versions must be plainly marked as such, and must not be
misrepresented as being the original software.

3. This notice may not be removed or altered from any source distribution.
```

### lbp-library, Caroline Pacheco do Espirito Silva

* Module: `local_binary_pattern` (whole module)
* License: MIT
* Source: https://github.com/carolinepacheco/lbp-library

```text
MIT License

Copyright (c) 2018 Caroline Pacheco do Espirito Silva

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### saliency, Sebastian Montabone

* Module: `saliency_detection` (`run_salient_region_detection_using_vsfs`)
* License: BSD 3-Clause
* Source: http://www.samontab.com/web/saliency/

```text
Copyright (c) 2008, Sebastian Montabone
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice,
this list of conditions and the following disclaimer.
* Redistributions in binary form must reproduce the above copyright notice,
this list of conditions and the following disclaimer in the documentation
and/or other materials provided with the distribution.
* Neither the name of the owner nor the names of its contributors may be
used to endorse or promote products derived from this software without
specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
POSSIBILITY OF SUCH DAMAGE.
```

### IQA 1.1.2, Tom Distler

* Module: `ssim` (whole module)
* License: BSD 3-Clause
* Source: https://sourceforge.net/projects/iqa/

```text
Copyright (c) 2011, Tom Distler (http://tdistler.com)
All rights reserved.

The BSD License

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

- Redistributions of source code must retain the above copyright notice,
  this list of conditions and the following disclaimer.

- Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.

- Neither the name of the tdistler.com nor the names of its contributors may
  be used to endorse or promote products derived from this software without
  specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
POSSIBILITY OF SUCH DAMAGE.
```

### VarFlow

* Module: `variational_of` (whole module)
* License: BSD License
* Source: https://sourceforge.net/projects/varflow/

This is the complete notice in the distributed source ("BDS" is its spelling). It names no copyright holder and includes no license text; the project page states "BSD License".

```text
Released under the BDS License

Located at http://sourceforge.net/projects/varflow
```
