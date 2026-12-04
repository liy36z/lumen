# lumen

PP-OCRv4 的纯 Go 复刻。输入一张图片，输出逐行文本、四点框与置信度。

不依赖 OpenCV、Paddle、Python；图像解码、DB 后处理、轮廓查找、透视裁剪、CTC 解码全部自实现，
只把神经网络的前向计算交给 ONNX Runtime。

```
图片 → 解码 → 检测(det) → DB 后处理 → 文本框
     → 透视裁剪 → 识别(rec) → CTC 解码 → 文本 + 四点框 + 置信度
```

## 特点

- **两层结构**：`lumen` 是纯 Go，没有 cgo；只有 `lumen/ort` 需要 C 编译器与 onnxruntime 动态库。
  想换推理后端（TensorRT、远程推理、NPU）时，只实现 `Inferencer` 接口即可，纯 Go 那层不用动。
- **逐参数对齐 PaddleOCR**：检测的 `DetResizeForTest`、`NormalizeImage`、`DBPostProcess(box_type=quad)`，
  识别的 `OCRReisizeNormImg`、6 张一批、CTC 贪心解码，都与官方实现一一对应。
- **JPEG 解码对齐 libjpeg**：Go 标准库对 4:2:0 走最近邻色度上采样，与 PIL/cv2 差到 R/B 通道 40。
  `jpeg.go` 保留 Go 的 DCT 平面，只把上采样与 YCbCr→RGB 换成 libjpeg 的定点算法。
- **仓库自带运行时资产**：动态库与两个模型已入库，clone 下来即可运行，不需要另外下载。

## 快速开始

```bash
git clone https://github.com/liy36z/lumen.git
cd lumen
go build ./...
```

```go
package main

import (
	"fmt"

	"github.com/liy36z/lumen/ort"
)

func main() {
	eng, err := ort.New(ort.Config{
		DetModel: "models/det.onnx",
		RecModel: "models/rec.onnx",
		// RuntimeLib 留空时自动查找 third_party/onnxruntime/windows/onnxruntime.dll
	})
	if err != nil {
		panic(err)
	}
	defer eng.Close()

	lines, err := eng.RecognizeFile("photo.jpg")
	if err != nil {
		panic(err)
	}
	for _, l := range lines {
		fmt.Printf("%.3f  %s\n", l.Score, l.Text)
	}
}
```

只想要纯文本：

```go
text, err := eng.TextFile("photo.jpg")
```

## 环境要求

| 依赖 | 版本 / 说明 | 何时需要 |
| --- | --- | --- |
| Go | 1.23 及以上 | 总是 |
| C 编译器 | 支持 cgo | 编译 `lumen/ort` 时 |
| onnxruntime 动态库 | 1.29.0（已入库） | 运行 `lumen/ort` 时 |
| `det.onnx` / `rec.onnx` | PP-OCRv4 mobile（已入库） | 运行 `lumen/ort` 时 |

`onnxruntime_go v1.36.0` 按 ORT C API 1.31 的头文件编译，实测与 1.29.0 动态库配合正常。
换 ORT 大版本后建议重跑一次识别，确认输出未变。

### Windows

cgo 在 Windows 上要求 **posix 线程模型**的 mingw-w64，不能用 mcf 版本。

从 [winlibs.com](https://winlibs.com/) 下载免安装包，选 `x86_64-posix-seh` + `ucrt`：

```
winlibs-x86_64-posix-seh-gcc-16.2.0-mingw-w64ucrt-14.0.0-r3.zip
```

解压到 `C:\Users\<你>\mingw64`，使 `...\mingw64\bin\gcc.exe` 存在，然后把该 `bin` 目录加进用户 PATH：

```powershell
$bin = "$env:USERPROFILE\mingw64\bin"
$p = [Environment]::GetEnvironmentVariable('Path','User')
if (($p -split ';') -notcontains $bin) {
    [Environment]::SetEnvironmentVariable('Path', $p.TrimEnd(';') + ';' + $bin, 'User')
}
```

**重开终端**后验证：

```powershell
gcc --version          # 应输出 MinGW-W64 x86_64-ucrt-posix-seh
go env CGO_ENABLED     # 应为 1
```

不需要管理员权限，不需要 MSYS2，也不需要 Visual Studio。

### Linux

```bash
sudo apt install build-essential
```

仓库里的 `libonnxruntime.so` 已经是实体文件，直接用即可。
若要自己下官方 release，注意取**带完整版本号**的那个（如 `libonnxruntime.so.1.29.0`）：
`libonnxruntime.so` 往往只是软链接，`onnxruntime_go` 需要真实文件，软链接会加载失败。

### macOS

```bash
xcode-select --install
```

动态库用 `libonnxruntime.dylib`。

## 仓库自带资产

| 文件 | 体积 | 说明 |
| --- | --- | --- |
| `third_party/onnxruntime/windows/onnxruntime.dll` | 15.4 MB | ONNX Runtime 1.29.0（Windows） |
| `third_party/onnxruntime/linux/libonnxruntime.so` | 27.2 MB | ONNX Runtime 1.29.0（Linux） |
| `third_party/onnxruntime/linux/libonnxruntime_providers_shared.so` | 14 KB | Linux 提供者共享库 |
| `models/det.onnx` | 4.6 MB | PP-OCRv4 mobile 检测模型 |
| `models/rec.onnx` | 10.4 MB | PP-OCRv4 mobile 识别模型 |

合计约 57.6 MB。放在这两个位置不是随意的：`third_party/onnxruntime/<os>/` 正是
`DefaultSharedLibDir` 的自动查找路径之一，所以在仓库根目录下运行任何程序都能直接找到动态库。

Linux 的 `.so` 在官方 release 里是软链接链（`.so` → `.so.1` → `.so.1.29.0`），而软链接在
Windows 上检出会变成几十字节的文本文件。这里直接存成实体文件 `libonnxruntime.so`，内容即 1.29.0，
正好是 `SharedLibPath` 期望的文件名。

在其他项目里使用时，把 `third_party/` 与 `models/` 两个目录整体复制过去即可。

## 用法

### 整图识别

```go
eng, _ := ort.New(ort.Config{DetModel: det, RecModel: rec})
defer eng.Close()

lines, _ := eng.RecognizeFile("photo.jpg")
```

`Options` 的零值就是整图识别，不需要额外配置。

### 只识别画面某个区域

`Crop` 的语义与 PIL 的 `img[int(h*Upper):, :int(w*Right)]` 一致：

```go
opts := &lumen.Options{
	Crop: &lumen.Crop{Upper: 0.55, Right: 0.60}, // 只看左下角
}
eng, _ := ort.New(ort.Config{DetModel: det, RecModel: rec, Options: opts})
```

### 调试：导出实际裁剪区域

调 `Crop` 比例时，看导出的图比反复猜快得多：

```go
lumen.CropFile("photo.jpg", "crop.png", &lumen.Crop{Upper: 0.55, Right: 0.60})
```

导出的就是**送进检测模型的画面**——`CropImage` 与推理共用同一个 `cropByRatios`，
连 JPEG 的 libjpeg 对齐上采样都走同一条路径，所以看到的和模型看到的完全一致。

已经有 `image.Image` 时用 `CropImage`：

```go
cropped := lumen.CropImage(img, opts.Crop)
lumen.SavePNG("crop.png", cropped)
```

核对方法：导出的图上没有的文本，识别结果里也不该出现；反之如果目标文字被切掉了一半，
说明 `Upper` 或 `Right` 给小了。

### 自定义裁剪规则

`Options.Crop` 收的是 `Cropper` 接口，除了按比例的 `Crop`，也可以直接给一个函数，
换规则不用改库代码：

```go
opts := &lumen.Options{
	Crop: lumen.CropFunc(func(w, h int) image.Rectangle {
		return image.Rect(w/4, h/4, w*3/4, h*3/4) // 只看画面中间
	}),
}
```

`Rect` 返回空矩形表示整图；超出图片范围的部分会被自动夹住，不会 panic。

### 把检测框画回原图

```go
lines, _ := eng.RecognizeFile("photo.jpg")
lumen.DrawLinesFile("photo.jpg", "boxes.png", lines, opts.Crop)
```

**第三个参数必须传识别时用的同一个 `Crop`**：`Line.Box` 是裁剪图坐标，
`DrawLines` 会按它把框平移回原图。传错或漏传，框会整体错位。

已经有 `image.Image` 时用 `DrawLines`：

```go
marked := lumen.DrawLines(img, lines, opts.Crop)
lumen.SavePNG("boxes.png", marked)
```

### 处理内存里的图片

```go
f, _ := os.Open("photo.jpg")
defer f.Close()
img, _, _ := image.Decode(f)

lines, err := eng.Recognize(img) // 接受任意 image.Image
```

### 只要原始结果，不要任何业务逻辑

`lumen` 本体不含业务解析，返回的就是文本与坐标，怎么用由你决定：

```go
for _, l := range lines {
	fmt.Println(l.Text)
	fmt.Println(l.Box[0], l.Box[2]) // 左上、右下
}
```

### 换掉 ONNX Runtime

实现 `Inferencer` 两个方法即可，前后处理全部复用：

```go
type Inferencer interface {
	Det(x []float32, h, w int) ([]float32, error)
	Rec(x []float32, n, w int) ([]float32, int, error)
}

rec := lumen.NewRecognizer(myBackend, lumen.Options{})
lines, err := rec.RecognizeFile("photo.jpg")
```

### 需要中间产物

`Pipeline().Run()` 返回未包装的 `Result`，包含每张裁剪图的文本、框与置信度：

```go
res, err := rec.Pipeline().Run(lumen.FromImage(img))
fmt.Println(res.Texts, res.Boxes, res.Scores)
```

## API 参考

### `lumen`

| 名称 | 说明 |
| --- | --- |
| `Line` | `Text` 文本、`Box` 四点框、`Score` CTC 平均置信度 |
| `Box` | `[4][2]float64` 的别名，顺序为左上、右上、右下、左下 |
| `Cropper` | 裁剪规则接口，`Rect(w, h) image.Rectangle` |
| `Crop` | 按 `Upper` / `Right` 比例裁剪，实现 `Cropper` |
| `CropFunc` | 任意裁剪规则，实现 `Cropper` |
| `Options` | `Crop`、`DetLimitSideLen`、`DetLimitType`；零值即整图识别 |
| `NewRecognizer(inf, opts)` | 用自定义后端构造识别器 |
| `(*Recognizer).Recognize(img)` | 识别 `image.Image`，返回 `[]Line` |
| `(*Recognizer).RecognizeFile(path)` | 识别文件，支持 JPEG / PNG / GIF / BMP |
| `(*Recognizer).Text(img)` | 识别并拼接为纯文本 |
| `(*Recognizer).TextFile(path)` | 同上，输入为文件路径 |
| `(*Recognizer).Pipeline()` | 取底层 `Pipeline` |
| `Inferencer` | 推理后端接口，`Det` + `Rec` 两个方法 |
| `Pipeline` | `Det`、`Rec`、`CropUpper`、`CropRight`、`DetLimitSideLen`、`DetLimitType` |
| `Result` | `Texts`、`Boxes`、`Scores` |
| `Image` / `FromImage` / `DecodeImage` | RGB 位图与解码入口 |
| `(*Image).ToImage()` | RGB 位图转回 `image.Image` |
| `CropImage(img, c)` | 按比例裁剪并返回 `image.Image`，与推理同一路径 |
| `CropFile(src, dst, c)` | 读文件 → 裁剪 → 写 PNG，调参用 |
| `DrawLines(img, lines, c)` | 把检测框画回原图，按 `c` 平移坐标 |
| `DrawLinesFile(src, dst, lines, c)` | 读文件 → 画框 → 写 PNG |
| `SavePNG(path, img)` | 无损写出图片 |
| `DefaultDetLimitSideLen` / `DefaultDetLimitType` | 检测缩放默认值（64 / `min`） |

`Recognize` 返回的行与检测到的文本框**一一对应**，置信度过低而解不出文字的框会得到空文本。
需要干净文本时用 `Text`，它会跳过空行。

### `lumen/ort`

| 名称 | 说明 |
| --- | --- |
| `Config` | `DetModel`、`RecModel`、`RuntimeLib`、`Options` |
| `New(cfg)` | 一站式入口，返回 `*Engine` |
| `Engine` | 内嵌 `*lumen.Recognizer`，`Close()` 释放会话 |
| `NewSession(det, rec)` | 只要会话时用，需先 `InitRuntime` |
| `Session` | 实现 `lumen.Inferencer` |
| `InitRuntime(libPath)` | 加载动态库，**进程内只生效一次** |
| `SharedLibPath(dir)` / `DefaultSharedLibDir()` | 动态库路径与自动查找 |

## 动态库查找规则

`Config.RuntimeLib` 留空时，按以下顺序找目录：

1. 环境变量 `LUMEN_ORT_DIR`
2. 可执行文件同级目录
3. 可执行文件同级、以及工作目录逐级向上的 `third_party/onnxruntime/<os>`

`<os>` 取 `windows` / `linux` / `darwin`，目录内文件名固定：

| 平台 | 文件名 |
| --- | --- |
| Windows | `onnxruntime.dll` |
| Linux | `libonnxruntime.so` |
| macOS | `libonnxruntime.dylib` |

模型路径没有自动查找，必须显式传给 `Config.DetModel` / `Config.RecModel`。

## 精度

在 419 张真实照片上，端到端解析结果与 PaddleOCR 基线一致 **416 张（99.28%）**。

3 个不一致样本的原因：

- 1 例 Python 参考实现同样错，属基线本身的问题；
- 2 例由 Go 标准库 JPEG 的 IDCT 与 libjpeg-turbo 的 ±1 残差（0.65% 采样点）引起，
  在识别边界上翻转了个别字符。

色度上采样与 YCbCr→RGB 已按 libjpeg 逐位复刻，剩余差异只在 IDCT。

## 架构

```
lumen.go          对外 API：Line / Crop / Options / Recognizer
pipeline.go       推理管线：裁剪 → det → DB 后处理 → 透视裁剪 → rec → CTC
image.go          RGB 位图、解码、裁剪、双线性缩放、归一化
jpeg.go           与 libjpeg 对齐的色度上采样与色彩转换
rec.go            识别预处理（6 张一批）与 CTC 贪心解码
db.go             DB 后处理：阈值、候选框、box score、unclip
geom.go           轮廓、凸包、最小外接矩形、多边形填充、四边形排序
contours.go       Suzuki 轮廓查找
crop.go           透视变换与双三次插值
offset.go         Clipper 偏移（DB unclip 用）
dict.go           PP-OCRv4 字符表（6623 字，由 inference.yml 生成）
ort/session.go    ONNX Runtime 会话，唯一出现 cgo 的地方
```

几个容易踩的实现细节都写在对应文件顶部：OpenCV 双线性的分步截断、DB 的银行家舍入、
pyclipper 的向零截断、`FixupOutPolygon` 的共线点删除。改这些代码前建议先读注释。

## 开发

```bash
go build ./...          # 含 cgo 部分
go vet ./...
go test ./...           # 目前覆盖 JPEG 解码对齐
```

不需要 cgo 时只测纯 Go 部分：

```bash
CGO_ENABLED=0 go test .
```

## 分发

打包成可执行文件时，动态库要放在 exe 同级目录，或放在 exe 同级的
`third_party/onnxruntime/<os>/` 下；模型路径按实际部署位置传入。
单平台分发大约多出 30 MB（Windows）或 42 MB（Linux），这是 ONNX Runtime 与 PP-OCRv4 模型的固有体积。

## 常见问题

**`cgo: C compiler "gcc" not found`**
PATH 里没有 gcc，或装完没重开终端。用 `gcc --version` 确认。

**`build constraints exclude all Go files in .../onnxruntime_go`**
`CGO_ENABLED=0`。检查 `go env CGO_ENABLED`；为 0 说明 Go 找不到 `CC`。
注意 `go env -w CC=<绝对路径>` 不会改变这个判断，Go 只认 PATH 里的 `gcc`。

**编译时报 pthread 相关错误**
用了 mcf 线程模型的 mingw，换成 posix-seh。

**运行时 `onnxruntime 动态库不存在`**
路径写错，或（Linux）指向了软链接而不是真实文件。

**加载 DLL 失败 / 找不到模块**
确认 exe 与 DLL 都是 amd64；UCRT 版 mingw 依赖系统自带的 `ucrtbase.dll`（Win10 及以上）。

**识别结果是空的**
先看 `Score` 与文本框数量：框都没有说明检测阈值不适用（图片过小、对比度过低）；
有框但文本为空说明识别置信度太低。可以用 `Pipeline().Run()` 看中间产物。

## 许可

本项目代码采用 [Apache License 2.0](LICENSE)，Copyright 2026 liy36z。

仓库里随包分发的二进制资产**不适用**该许可，各自遵循：

| 组件 | 许可 | 版权 |
| --- | --- | --- |
| `models/det.onnx`、`models/rec.onnx`（PP-OCRv4） | Apache-2.0 | PaddlePaddle Authors |
| `third_party/onnxruntime/**`（ONNX Runtime 1.29.0） | MIT | Microsoft Corporation |

完整声明见 [NOTICE](NOTICE) 与 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
再分发时请保留这些文件。
