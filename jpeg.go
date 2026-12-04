// JPEG 解码对齐：复刻 libjpeg(-turbo) 的色度上采样与 YCbCr→RGB 转换。
//
// 为什么需要这一步：Go 标准库 image/jpeg 对 4:2:0 图像返回**子采样**的
// *image.YCbCr，其 At()/RGBA() 走最近邻色度 + 自己的定点转换；而 PaddleOCR
// 基线（PIL/cv2，内部是 libjpeg-turbo）走的是 h2v2 三角滤波上采样 + jdcolor
// 定点转换。两者在同一张图上 R/B 通道最多差 40，足以改变检测框数量与识别文本，
// 实测会让 419 张验收样本里 6 张结果翻转。
//
// 这里保留 Go 解码得到的 DCT 平面，只把「上采样 + 色彩转换」换成 libjpeg 的算法。
// 实测残差从 abs>1 的 8.7% 降到 0.13%（最大 3）。
package lumen

import (
	"image"
)

// jdcolor 定点常量，见 libjpeg jdcolor.c。
const (
	jdScaleBits = 16
	jdOneHalf   = 1 << 15
	jdCenter    = 128
)

// jdFix 复刻 jdcolor.c 的 FIX(x) = (JLONG)(x * (1<<16) + 0.5)。
func jdFix(x float64) int32 { return int32(x*(1<<jdScaleBits) + 0.5) }

var (
	jdCrR [256]int32 // 红通道：Cr 贡献
	jdCbB [256]int32 // 蓝通道：Cb 贡献
	jdCrG [256]int32 // 绿通道：Cr 贡献（已含 -FIX 与 ONE_HALF）
	jdCbG [256]int32 // 绿通道：Cb 贡献（不含 ONE_HALF，与 Cr 相加后一起右移）
)

func init() {
	for i := 0; i < 256; i++ {
		x := int32(i - jdCenter)
		jdCrR[i] = (jdFix(1.40200)*x + jdOneHalf) >> jdScaleBits
		jdCbB[i] = (jdFix(1.77200)*x + jdOneHalf) >> jdScaleBits
		jdCrG[i] = -jdFix(0.71414) * x
		jdCbG[i] = -jdFix(0.34414)*x + jdOneHalf
	}
}

// jpegPlanar 表示一帧子采样色度平面（行主序，含 stride）。
type jpegPlanar struct {
	pix    []uint8
	stride int
	w, h   int
}

// at 返回 (x, y) 处的采样值，越界按复制处理（libjpeg 边缘语义）。
func (p jpegPlanar) at(x, y int) int32 {
	if x < 0 {
		x = 0
	} else if x >= p.w {
		x = p.w - 1
	}
	if y < 0 {
		y = 0
	} else if y >= p.h {
		y = p.h - 1
	}
	return int32(p.pix[y*p.stride+x])
}

// upsampleH2V2 复刻 libjpeg jdsample.c h2v2_fancy_upsample。
//
// 每个输入列 j 生成输出列对 (2j, 2j+1)；cs 是垂直方向先合并的三倍加权和：
//
//	cs = 3*row[i] + row[i±1]
//	out[2j]   = (cs[j]*3 + cs[j-1] + 8) >> 4
//	out[2j+1] = (cs[j]*3 + cs[j+1] + 7) >> 4
func upsampleH2V2(p jpegPlanar) jpegPlanar {
	out := jpegPlanar{pix: make([]uint8, 2*p.w*2*p.h), stride: 2 * p.w, w: 2 * p.w, h: 2 * p.h}
	for i := 0; i < p.h; i++ {
		for _, v := range [2]int{0, 1} {
			// v=0 取上一行，v=1 取下一行
			nb := i - 1
			if v == 1 {
				nb = i + 1
			}
			row := out.pix[(i*2+v)*out.stride:]
			for j := 0; j < p.w; j++ {
				cs := 3*p.at(j, i) + p.at(j, nb)
				csL := 3*p.at(j-1, i) + p.at(j-1, nb)
				csR := 3*p.at(j+1, i) + p.at(j+1, nb)
				row[2*j] = uint8((cs*3 + csL + 8) >> 4)
				row[2*j+1] = uint8((cs*3 + csR + 7) >> 4)
			}
		}
	}
	return out
}

// upsampleH2V1 复刻 libjpeg h2v1_fancy_upsample（4:2:2）。
//
//	out[2j]   = (cs[j]*3 + cs[j-1] + 1) >> 2
//	out[2j+1] = (cs[j]*3 + cs[j+1] + 2) >> 2
func upsampleH2V1(p jpegPlanar) jpegPlanar {
	out := jpegPlanar{pix: make([]uint8, 2*p.w*p.h), stride: 2 * p.w, w: 2 * p.w, h: p.h}
	for i := 0; i < p.h; i++ {
		row := out.pix[i*out.stride:]
		for j := 0; j < p.w; j++ {
			cs := p.at(j, i)
			row[2*j] = uint8((cs*3 + p.at(j-1, i) + 1) >> 2)
			row[2*j+1] = uint8((cs*3 + p.at(j+1, i) + 2) >> 2)
		}
	}
	return out
}

// upsampleH1V2 复刻 libjpeg h1v2_fancy_upsample（4:4:0，仅垂直上采样）。
func upsampleH1V2(p jpegPlanar) jpegPlanar {
	out := jpegPlanar{pix: make([]uint8, p.w*2*p.h), stride: p.w, w: p.w, h: 2 * p.h}
	for i := 0; i < p.h; i++ {
		for _, v := range [2]int{0, 1} {
			nb := i - 1
			pad := int32(1)
			if v == 1 {
				nb, pad = i+1, 2
			}
			row := out.pix[(i*2+v)*out.stride:]
			for j := 0; j < p.w; j++ {
				cs := 3*p.at(j, i) + p.at(j, nb)
				row[j] = uint8((cs + pad) >> 2)
			}
		}
	}
	return out
}

// jpegRGB 把 Go 解码出的 *image.YCbCr 转成 libjpeg 语义的 RGB 位图。
// 返回 nil 表示当前子采样模式未覆盖，调用方应回退到标准路径。
func jpegRGB(yc *image.YCbCr) *Image {
	b := yc.Bounds()
	w, h := b.Dx(), b.Dy()
	if w == 0 || h == 0 {
		return nil
	}
	// Go 的色度平面尺寸与 libjpeg 的 downsampled_width/height 一致：
	// 4:2:0/4:2:2 水平减半，4:2:0/4:4:0 垂直减半，均向上取整。
	cw, ch := w, h
	var upC func(jpegPlanar) jpegPlanar
	switch yc.SubsampleRatio {
	case image.YCbCrSubsampleRatio420:
		cw, ch, upC = (w+1)/2, (h+1)/2, upsampleH2V2
	case image.YCbCrSubsampleRatio422:
		cw, upC = (w+1)/2, upsampleH2V1
	case image.YCbCrSubsampleRatio440:
		ch, upC = (h+1)/2, upsampleH1V2
	case image.YCbCrSubsampleRatio444:
		upC = nil
	default:
		return nil
	}

	cb := jpegPlanar{pix: yc.Cb, stride: yc.CStride, w: cw, h: ch}
	cr := jpegPlanar{pix: yc.Cr, stride: yc.CStride, w: cw, h: ch}
	var cbf, crf jpegPlanar
	if upC != nil {
		cbf, crf = upC(cb), upC(cr)
	} else {
		cbf, crf = cb, cr
	}

	out := &Image{W: w, H: h, Pix: make([]uint8, w*h*3)}
	for y := 0; y < h; y++ {
		yRow := yc.YOffset(b.Min.X, b.Min.Y+y)
		cRow := cbf.stride * y
		d := y * w * 3
		for x := 0; x < w; x++ {
			yy := int32(yc.Y[yRow+x])
			cbb := int32(cbf.pix[cRow+x])
			crr := int32(crf.pix[cRow+x])
			g := yy + ((jdCbG[cbb&0xff] + jdCrG[crr&0xff]) >> jdScaleBits)
			out.Pix[d] = clipU8(yy + jdCrR[crr&0xff])
			out.Pix[d+1] = clipU8(g)
			out.Pix[d+2] = clipU8(yy + jdCbB[cbb&0xff])
			d += 3
		}
	}
	return out
}

func clipU8(v int32) uint8 {
	if v < 0 {
		return 0
	}
	if v > 255 {
		return 255
	}
	return uint8(v)
}
