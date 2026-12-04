// 图像解码与重采样：只依赖标准库，行为对齐 PIL / OpenCV。
package lumen

import (
	"fmt"
	"image"
	_ "image/gif"
	_ "image/jpeg"
	_ "image/png"
	"math"
	"os"
)

// Image 是 RGB 三通道位图（每像素 3 字节），与 Python 侧 PIL 的通道序一致。
type Image struct {
	W, H int
	Pix  []uint8 // 长度 W*H*3
}

// NewImage 分配一张黑图。
func NewImage(w, h int) *Image {
	return &Image{W: w, H: h, Pix: make([]uint8, w*h*3)}
}

// At 返回 (x, y) 处的 RGB 分量；越界时按边界复制取值（与 cv2.BORDER_REPLICATE 一致）。
func (im *Image) At(x, y int) (uint8, uint8, uint8) {
	if x < 0 {
		x = 0
	} else if x >= im.W {
		x = im.W - 1
	}
	if y < 0 {
		y = 0
	} else if y >= im.H {
		y = im.H - 1
	}
	i := (y*im.W + x) * 3
	return im.Pix[i], im.Pix[i+1], im.Pix[i+2]
}

// SetPixel 写入一个像素。
func (im *Image) SetPixel(x, y int, r, g, b uint8) {
	i := (y*im.W + x) * 3
	im.Pix[i], im.Pix[i+1], im.Pix[i+2] = r, g, b
}

// PixelAt 返回越界时返回 false 的原始像素。
func (im *Image) PixelAt(x, y int) (uint8, uint8, uint8, bool) {
	if x < 0 || y < 0 || x >= im.W || y >= im.H {
		return 0, 0, 0, false
	}
	i := (y*im.W + x) * 3
	return im.Pix[i], im.Pix[i+1], im.Pix[i+2], true
}

// DecodeImage 读取常见格式图片并转成 RGB 位图。
func DecodeImage(path string) (*Image, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	src, _, err := image.Decode(f)
	if err != nil {
		return nil, fmt.Errorf("解码图片失败: %w", err)
	}
	return FromImage(src), nil
}

// FromImage 把标准库图片转成 RGB 位图。
//
// JPEG（YCbCr）走 libjpeg 对齐路径：Go 的 DCT 平面 + libjpeg 的色度上采样与色彩转换。
// 直接用 src.At() 会走最近邻色度，与 PaddleOCR 基线（PIL/cv2）差到 R/B 通道 40，
// 这条路径直接决定逐字一致性，不要替换。
func FromImage(src image.Image) *Image {
	if yc, ok := src.(*image.YCbCr); ok {
		if im := jpegRGB(yc); im != nil {
			return im
		}
	}
	b := src.Bounds()
	im := &Image{W: b.Dx(), H: b.Dy(), Pix: make([]uint8, b.Dx()*b.Dy()*3)}
	for y := 0; y < im.H; y++ {
		for x := 0; x < im.W; x++ {
			r, g, bb, _ := src.At(b.Min.X+x, b.Min.Y+y).RGBA()
			i := (y*im.W + x) * 3
			im.Pix[i] = uint8(r >> 8)
			im.Pix[i+1] = uint8(g >> 8)
			im.Pix[i+2] = uint8(bb >> 8)
		}
	}
	return im
}

// cropBy 按 Cropper 裁剪，nil、空矩形或整图都返回原图。
//
// 单独抽出来是为了让调试导出（CropImage / CropFile / DrawLines）与真实推理
// 走同一条路径，避免两边规则漂移。
func (im *Image) cropBy(c Cropper) *Image {
	if c == nil {
		return im
	}
	r := c.Rect(im.W, im.H).Intersect(image.Rect(0, 0, im.W, im.H))
	if r.Empty() || r == image.Rect(0, 0, im.W, im.H) {
		return im
	}
	return im.CropRect(r.Min.X, r.Min.Y, r.Max.X, r.Max.Y)
}

// ToImage 把 RGB 位图转回标准库图片，便于编码保存或交给其他库。
func (im *Image) ToImage() image.Image { return im.toRGBA() }

// toRGBA 转成 *image.RGBA，画框等需要直接写像素的场景用它。
func (im *Image) toRGBA() *image.RGBA {
	out := image.NewRGBA(image.Rect(0, 0, im.W, im.H))
	for y := 0; y < im.H; y++ {
		for x := 0; x < im.W; x++ {
			i := (y*im.W + x) * 3
			j := y*out.Stride + x*4
			out.Pix[j] = im.Pix[i]
			out.Pix[j+1] = im.Pix[i+1]
			out.Pix[j+2] = im.Pix[i+2]
			out.Pix[j+3] = 0xFF
		}
	}
	return out
}

// CropRect 按半开区间裁剪，语义与 PIL 的 img.crop((left, upper, right, lower)) 一致。
// 超出边界的部分用黑色填充（PIL 行为）。
func (im *Image) CropRect(left, upper, right, lower int) *Image {
	w, h := right-left, lower-upper
	if w <= 0 || h <= 0 {
		return NewImage(0, 0)
	}
	out := NewImage(w, h)
	for y := 0; y < h; y++ {
		sy := upper + y
		if sy < 0 || sy >= im.H {
			continue
		}
		for x := 0; x < w; x++ {
			sx := left + x
			if sx < 0 || sx >= im.W {
				continue
			}
			si := (sy*im.W + sx) * 3
			di := (y*w + x) * 3
			out.Pix[di] = im.Pix[si]
			out.Pix[di+1] = im.Pix[si+1]
			out.Pix[di+2] = im.Pix[si+2]
		}
	}
	return out
}

// INTER_RESIZE_COEF_BITS / INTER_RESIZE_COEF_SCALE，见 OpenCV resize.cpp。
const (
	resizeCoefBits  = 11
	resizeCoefScale = 1 << resizeCoefBits
)

// cvRoundShort 复刻 OpenCV 的 saturate_cast<short>(float)：
// cvRound（四舍五入到偶数）后截断到 int16。
func cvRoundShort(v float64) int16 {
	r := math.RoundToEven(v)
	if r > math.MaxInt16 {
		return math.MaxInt16
	}
	if r < math.MinInt16 {
		return math.MinInt16
	}
	return int16(r)
}

// resizeTab 是 OpenCV hal::resize 为 INTER_LINEAR 构造的一维系数表。
//
// ofs 是源索引；a0/a1 是该轴的两个定点权重（short，和恒为 2048 量级）。
// [lo, hi) 之外的输出列/行退化为最近邻（源码里 xmin/xmax 的逻辑）。
type resizeTab struct {
	ofs    []int
	a0, a1 []int16
	lo, hi int
}

// newResizeTab 逐句复刻 OpenCV hal::resize 里构造 xofs/ialpha 的两个循环。
//
// clamped 对应源码里只有**水平**方向才有的 xmin/xmax 边界重置
// （sx<0 或 sx+1>=srcSize 时把 fx 归零、sx 夹到边界，并把该列交给最近邻分支）。
// 垂直方向的循环没有这段逻辑：yofs[dy] 允许是 -1（或等于 srcSize-1），
// 由 resizeGeneric_Invoker 里的 clip() 在取行时兜住，权重仍用未归零的 fy。
// 这一点很重要——y=0/y=H-1 两行只有这样才能与 OpenCV 对齐。
func newResizeTab(srcSize, dstSize int, clamped bool) resizeTab {
	t := resizeTab{
		ofs: make([]int, dstSize),
		a0:  make([]int16, dstSize),
		a1:  make([]int16, dstSize),
		hi:  dstSize,
	}
	// hal::resize: inv_scale = (double)dst/src；scale_x = 1./inv_scale_x
	inv := float64(dstSize) / float64(srcSize)
	scale := 1.0 / inv
	for dx := 0; dx < dstSize; dx++ {
		// float fx = (float)((dx+0.5)*scale_x - 0.5)  —— 双精度算完再收窄
		fx := float32((float64(dx)+0.5)*scale - 0.5)
		sx := int(math.Floor(float64(fx)))
		fx -= float32(sx) // float 减法
		if clamped {
			if sx < 0 { // ksize2-1 == 0
				t.lo = dx + 1
				fx = 0
				sx = 0
			}
			if sx+1 >= srcSize { // ksize2 == 1
				if dx < t.hi {
					t.hi = dx
				}
				if sx >= srcSize-1 {
					fx = 0
					sx = srcSize - 1
				}
			}
		}
		t.ofs[dx] = sx
		t.a0[dx] = cvRoundShort(float64(float32(1)-fx) * resizeCoefScale)
		t.a1[dx] = cvRoundShort(float64(fx) * resizeCoefScale)
	}
	return t
}

// ResizeBilinear 是 cv2.resize(..., INTER_LINEAR) 对 8UC3 的逐位复刻。
//
// 对应 hal::resize 里 depth==CV_8U 的 linear_tab[0] 实例：
//
//	HResizeLinear<uchar,int,short,2048,HResizeLinearVec_8u32s>
//	VResizeLinear<uchar,int,short,FixedPtCast<int,uchar,22>,...>
//
// 三处不能"优化"的地方：
//   - 水平方向的中间结果是 int，**全程不取整**；
//   - 垂直方向是 OpenCV 特有的分步截断：
//     out = saturate_uchar( ((b0*(S0>>4))>>16) + ((b1*(S1>>4))>>16) + 2 ) >> 2
//   - [lo,hi) 之外的列用最近邻 S[sx]*2048（源码里 xmin/xmax 分支）。
//
// 历史上这份代码曾用 "(v + 1<<21) >> 22" 一步取整，与 OpenCV 差 ~12.8% 的像素
// （最大差 1），因此必须按上式分步。
func ResizeBilinear(src *Image, dstW, dstH int) *Image {
	if src.W == 0 || src.H == 0 || dstW <= 0 || dstH <= 0 {
		return NewImage(0, 0)
	}
	xt := newResizeTab(src.W, dstW, true)
	yt := newResizeTab(src.H, dstH, false)

	// 水平方向：中间缓冲区类型是 WT=int，故意不取整。
	tmp := make([]int32, dstW*src.H*3)
	for y := 0; y < src.H; y++ {
		row := y * src.W * 3
		for x := 0; x < dstW; x++ {
			sx := xt.ofs[x]
			i0 := row + sx*3
			i1 := i0 + 3
			if sx >= src.W-1 {
				i1 = i0
			}
			d := (y*dstW + x) * 3
			if x < xt.lo || x >= xt.hi {
				for c := 0; c < 3; c++ {
					tmp[d+c] = int32(src.Pix[i0+c]) * resizeCoefScale
				}
				continue
			}
			a0, a1 := int32(xt.a0[x]), int32(xt.a1[x])
			for c := 0; c < 3; c++ {
				tmp[d+c] = int32(src.Pix[i0+c])*a0 + int32(src.Pix[i1+c])*a1
			}
		}
	}

	out := NewImage(dstW, dstH)
	for y := 0; y < dstH; y++ {
		r0 := clipInt(yt.ofs[y], 0, src.H-1)
		r1 := clipInt(yt.ofs[y]+1, 0, src.H-1)
		b0, b1 := int(yt.a0[y]), int(yt.a1[y])
		s0 := tmp[r0*dstW*3 : (r0+1)*dstW*3]
		s1 := tmp[r1*dstW*3 : (r1+1)*dstW*3]
		d := out.Pix[y*dstW*3 : (y+1)*dstW*3]
		for i := range d {
			v := ((b0 * (int(s0[i]) >> 4)) >> 16) + ((b1 * (int(s1[i]) >> 4)) >> 16)
			v = (v + 2) >> 2
			d[i] = uint8(clipInt(v, 0, 255))
		}
	}
	return out
}

func clipInt(v, lo, hi int) int {
	if v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
}

// ToCHW 归一化为 NCHW 张量，复刻 paddlex NormalizeImage(order="hwc") +
// ToCHWImage 的数值过程。
//
// numpy 里是 float32 数组逐通道 `*=` 再 `+=`，而标量按弱类型转成 float32；
// 因此 alpha/beta 必须在 float64 下算好后收窄成 float32，再逐步做 float32 运算。
func (im *Image) ToCHW(scale float64, mean, std [3]float64) []float32 {
	var alpha, beta [3]float32
	for c := 0; c < 3; c++ {
		alpha[c] = float32(scale / std[c])
		beta[c] = float32(-mean[c] / std[c])
	}
	out := make([]float32, 3*im.W*im.H)
	n := im.W * im.H
	for c := 0; c < 3; c++ {
		a, b := alpha[c], beta[c]
		for p := 0; p < n; p++ {
			v := float32(im.Pix[p*3+c]) * a
			out[c*n+p] = v + b
		}
	}
	return out
}

// ToCHWNeg1p1 归一化为 NCHW 张量：(pixel/255 - 0.5)/0.5，识别模型用。
func (im *Image) ToCHWNeg1p1() []float32 {
	out := make([]float32, 3*im.W*im.H)
	n := im.W * im.H
	for c := 0; c < 3; c++ {
		for p := 0; p < n; p++ {
			v := float32(im.Pix[p*3+c]) / 255.0
			out[c*n+p] = (v - 0.5) / 0.5
		}
	}
	return out
}

// Rot90 逆时针旋转 90 度，等价 np.rot90（用于竖排文本框）。
func (im *Image) Rot90() *Image {
	out := NewImage(im.H, im.W)
	for y := 0; y < im.H; y++ {
		for x := 0; x < im.W; x++ {
			// np.rot90: out[j, H-1-i] = in[i, j]，即 out(x'=y, y'=W-1-x)
			r, g, b, _ := im.PixelAt(x, y)
			out.SetPixel(y, im.W-1-x, r, g, b)
		}
	}
	return out
}
