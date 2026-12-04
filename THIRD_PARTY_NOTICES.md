# 第三方组件与许可

本仓库同时分发两类内容：本项目的 Go 源码，以及运行所需的二进制资产。
**二进制资产不适用本项目的 Apache-2.0 许可**，各自遵循下表所列的许可。

| 组件 | 仓库内路径 | 许可 | 版权 |
| --- | --- | --- | --- |
| lumen 源码 | 除下列文件外的全部 | Apache-2.0 | Copyright 2026 liy36z |
| PP-OCRv4 检测模型 | `models/det.onnx` | Apache-2.0 | Copyright (c) PaddlePaddle Authors |
| PP-OCRv4 识别模型 | `models/rec.onnx` | Apache-2.0 | Copyright (c) PaddlePaddle Authors |
| ONNX Runtime 1.29.0 | `third_party/onnxruntime/**` | MIT | Copyright (c) Microsoft Corporation |
| onnxruntime_go | 仅 Go 模块依赖，不随仓库分发 | MIT | Copyright (c) 2023 Nathan Otterness |

模型来源：PaddleOCR 的 `PP-OCRv4_mobile_det` 与 `PP-OCRv4_mobile_rec`，经 ONNX 导出。

## Apache License 2.0

本项目与 PP-OCRv4 模型均使用 Apache-2.0，全文见 [LICENSE](LICENSE)。

## MIT License — ONNX Runtime

```text
MIT License

Copyright (c) Microsoft Corporation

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

## MIT License — onnxruntime_go

```text
MIT License

Copyright (c) 2023 Nathan Otterness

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
