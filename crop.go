// 透视裁剪：复刻 PaddleX / PaddleOCR 的 CropByPolys.get_rotate_crop_image
// （cv2.getPerspectiveTransform + cv2.warpPerspective(INTER_CUBIC, BORDER_REPLICATE)）。
//
// 三个函数分别对应 OpenCV 4.x 的三块实现，参考 /tmp/imgwarp.cpp：
//   - getPerspectiveTransform  → cv::getPerspectiveTransform(Point2f*,Point2f*,DECOMP_LU)
//   - warpPerspectiveCubic     → cv::warpPerspective(..., INTER_CUBIC, BORDER_REPLICATE)
//   - RotateCropImage          → crop_image_regions.py:165-208
//
// ── 精度笔记（都是实测/逐句核对得到的结论，不要"顺手优化"）────────────────
//
//  1. 归一化用 float32。paddlex 里 points 是 `np.array(box)`，box 来自
//     cv2.boxPoints(minAreaRect(...)) 即 float32。实测 numpy 2.4.1：
//     `(a[0]-a[1]).dtype == float32`、`np.linalg.norm(...).dtype == float32`，
//     即减法、平方和、开方全在 float32 下完成（列如 norm([1e-4,2.7e-4]) →
//     0.00028792358 float32，而 float64 开方为 0.0002879235912958139）。
//     所以 w/h 必须用 float32 运算后再 int() 向零截断，否则会出现 ±1 的尺寸差。
//
//  2. getPerspectiveTransform 的输入是 float32（cv2 的 InputArray 重载要求
//     CV_32F）。C++ 里 `a[i][6] = -src[i].x*dst[i].x` 的乘法发生在 **float**
//     上（两个操作数都是 float），结果才提升为 double；而 `a[i][0]=src[i].x`
//     是 float→double 的精确提升。两者都要照抄。
//
//  3. warpPerspective 未传 WARP_INVERSE_MAP，所以内部先 `invert(M)`（CV_64F），
//     再用逆矩阵对每个输出像素做逆映射采样。
//
//  4. INTER_CUBIC + 8UC3 走的是定点路径（imgwarp.cpp:1739）：
//     remapBicubic<FixedPtCast<int,uchar,15>, short, 32768>
//     每个输出像素：
//     W  = M[6]x + M[7]y + M[8];  s = 32/W (W==0 时 s=0)
//     fX = (M[0]x + M[1]y + M[2])*s;  fY = 同理（clamp 到 int32 范围）
//     X  = cvRound(fX)  （saturate_cast<int>(double) == cvRound，四舍五入到偶数）
//     sx = (short)(X>>5) - 1;  sy = (short)(Y>>5) - 1;   XY 存的是 short，会饱和
//     权重表下标 FXY = (Y&31)*32 + (X&31)
//     sum = Σ_{i,j} S[clamp(sy+i)][clamp(sx+j)] * BicubicTab_i[FXY][i*4+j]
//     out = saturate_cast<uchar>((sum + 16384) >> 15)
//     BORDER_REPLICATE 的两个分支（图内快路径 / borderInterpolate 慢路径）
//     在 cval=0、ONE=32768 下数值完全一致，因此统一用"边界复制"取样即可。
//
//  5. 权重表 BicubicTab_i 由 interpolateCubic(x)（A=-0.75，**全程 float32**）
//     先做一维表，再做 32×32 的二维外积，`saturate_cast<short>(v*32768)`
//     （cvRound + 饱和到 int16），最后按 OpenCV 的规则修正总和到 32768。
//
// 残余不确定点：WarpPerspectiveInvoker 以 64×16 的 block 逐块计算
// X0 = M[0]*x0 + M[1]*y + M[2]、随后再加 M[0]*x1，浮点结合顺序与本文件的
// "绝对坐标一步算"略有不同（差 ~1ulp），只有当 fX 恰好落在 x.5 的 1ulp 内
// 才可能造成 ±1 的像素差；实测真实数据无差异。另外 cv2 若走 SIMD/HAL 实现
// 也是同一公式，仅可能有 FMA 造成的舍入差。
package lumen

import "math"

const (
	interTabSize        = 32
	interBits           = 5
	interTabSize2       = interTabSize * interTabSize
	interRemapCoefBits  = 15
	interRemapCoefScale = 1 << interRemapCoefBits
	interRemapDelta     = 1 << (interRemapCoefBits - 1)
)

// bicubicTabI 等价 OpenCV 的 BicubicTab_i[INTER_TAB_SIZE2][4][4]（定点权重）。
var bicubicTabI [interTabSize2][16]int16

func init() {
	buildBicubicTab()
}

// interpolateCubic 逐句复刻 imgwarp.cpp:95，全部在 float32 下运算。
func interpolateCubic(x float32) [4]float32 {
	const A float32 = -0.75
	var c [4]float32
	c[0] = ((A*(x+1)-5*A)*(x+1)+8*A)*(x+1) - 4*A
	c[1] = ((A+2)*x-(A+3))*x*x + 1
	c[2] = ((A+2)*(1-x)-(A+3))*(1-x)*(1-x) + 1
	c[3] = 1 - c[0] - c[1] - c[2]
	return c
}

// buildBicubicTab 复刻 initInterTab1D + initInterTab2D（method == INTER_CUBIC）。
func buildBicubicTab() {
	var tab1 [interTabSize * 4]float32
	scale := float32(1) / float32(interTabSize)
	for i := 0; i < interTabSize; i++ {
		c := interpolateCubic(float32(i) * scale)
		copy(tab1[i*4:i*4+4], c[:])
	}
	for i := 0; i < interTabSize; i++ {
		for j := 0; j < interTabSize; j++ {
			var it [16]int16
			isum := 0
			for k1 := 0; k1 < 4; k1++ {
				vy := tab1[i*4+k1]
				for k2 := 0; k2 < 4; k2++ {
					v := vy * tab1[j*4+k2]
					it[k1*4+k2] = cvRoundShort(float64(v * interRemapCoefScale))
					isum += int(it[k1*4+k2])
				}
			}
			if isum != interRemapCoefScale {
				// 修正系数和，使其恒等于 INTER_REMAP_COEF_SCALE。
				diff := isum - interRemapCoefScale
				mk1, mk2, Mk1, Mk2 := 2, 2, 2, 2
				for k1 := 2; k1 < 4; k1++ {
					for k2 := 2; k2 < 4; k2++ {
						if it[k1*4+k2] < it[mk1*4+mk2] {
							mk1, mk2 = k1, k2
						} else if it[k1*4+k2] > it[Mk1*4+Mk2] {
							Mk1, Mk2 = k1, k2
						}
					}
				}
				if diff < 0 {
					it[Mk1*4+Mk2] = int16(int(it[Mk1*4+Mk2]) - diff)
				} else {
					it[mk1*4+mk2] = int16(int(it[mk1*4+mk2]) - diff)
				}
			}
			bicubicTabI[i*interTabSize+j] = it
		}
	}
}

// getPerspectiveTransform 复刻 cv2.getPerspectiveTransform(src, dst)（DECOMP_LU）。
// src/dst 各 4 点，对应 OpenCV 里由 float32 输入提升成的 double；
// 返回 3x3 行主序单应矩阵。
func getPerspectiveTransform(src, dst [4]Pt) [9]float64 {
	var a [8][8]float64
	var b [8]float64
	for i := 0; i < 4; i++ {
		// float32 → double 的精确提升（Point2f 的成员被赋给 double）。
		sx := float64(float32(src[i].X))
		sy := float64(float32(src[i].Y))
		dx := float64(float32(dst[i].X))
		dy := float64(float32(dst[i].Y))
		// 注意：-src.x*dst.x 是在 float 上相乘后再提升为 double。
		a[i][6] = float64(-float32(src[i].X) * float32(dst[i].X))
		a[i][7] = float64(-float32(src[i].Y) * float32(dst[i].X))
		a[i+4][6] = float64(-float32(src[i].X) * float32(dst[i].Y))
		a[i+4][7] = float64(-float32(src[i].Y) * float32(dst[i].Y))

		a[i][0], a[i+4][3] = sx, sx
		a[i][1], a[i+4][4] = sy, sy
		a[i][2], a[i+4][5] = 1, 1
		a[i][3], a[i][4], a[i][5] = 0, 0, 0
		a[i+4][0], a[i+4][1], a[i+4][2] = 0, 0, 0
		b[i], b[i+4] = dx, dy
	}

	// 先按 c22 = 1 的 8x8 线性方程组求解（solve(..., DECOMP_LU)）。
	if x, ok := solveLU8(a, b); ok && normResidual8(a, x, b) < 1e-8 {
		return [9]float64{x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7], 1}
	}
	// 退化时回退到齐次最小二乘（计算机视觉里的 DLT，等价 OpenCV 的 SVDecomp 分支）。
	return homographyDLT(a, b)
}

// solveLU8 用列主元高斯消去解 8x8 线性方程组（对应 cv::solve 的 DECOMP_LU）。
func solveLU8(a [8][8]float64, b [8]float64) ([8]float64, bool) {
	m := a
	x := b
	for col := 0; col < 8; col++ {
		p := col
		best := math.Abs(m[col][col])
		for r := col + 1; r < 8; r++ {
			if v := math.Abs(m[r][col]); v > best {
				best, p = v, r
			}
		}
		if best == 0 {
			return x, false
		}
		if p != col {
			m[col], m[p] = m[p], m[col]
			x[col], x[p] = x[p], x[col]
		}
		pv := m[col][col]
		for r := col + 1; r < 8; r++ {
			f := m[r][col] / pv
			if f == 0 {
				continue
			}
			for c := col; c < 8; c++ {
				m[r][c] -= f * m[col][c]
			}
			x[r] -= f * x[col]
		}
	}
	for i := 7; i >= 0; i-- {
		s := x[i]
		for j := i + 1; j < 8; j++ {
			s -= m[i][j] * x[j]
		}
		x[i] = s / m[i][i]
	}
	return x, true
}

// normResidual8 对应 `norm(A * X8, B)`（NORM_L2）。
func normResidual8(a [8][8]float64, x [8]float64, b [8]float64) float64 {
	var s float64
	for i := 0; i < 8; i++ {
		v := 0.0
		for j := 0; j < 8; j++ {
			v += a[i][j] * x[j]
		}
		d := v - b[i]
		s += d * d
	}
	return math.Sqrt(s)
}

// homographyDLT 解齐次方程 [A | -B] h = 0 的最小奇异向量（对应 OpenCV 里
// hconcat(A,-B) → mulTransposed → SVDecomp → U.col(8)）。
func homographyDLT(a [8][8]float64, b [8]float64) [9]float64 {
	var a9 [8][9]float64
	for i := 0; i < 8; i++ {
		for j := 0; j < 8; j++ {
			a9[i][j] = a[i][j]
		}
		a9[i][8] = -b[i]
	}
	var ata [9][9]float64
	for i := 0; i < 9; i++ {
		for j := 0; j < 9; j++ {
			s := 0.0
			for k := 0; k < 8; k++ {
				s += a9[k][i] * a9[k][j]
			}
			ata[i][j] = s
		}
	}
	d, v := jacobiEigenSym9(ata)
	idx := 0
	for i := 1; i < 9; i++ {
		if d[i] < d[idx] {
			idx = i
		}
	}
	var h [9]float64
	for i := 0; i < 9; i++ {
		h[i] = v[i][idx]
	}
	return h
}

// jacobiEigenSym9 返回对称 9x9 矩阵的特征值与（按列存放的）特征向量。
func jacobiEigenSym9(a [9][9]float64) ([9]float64, [9][9]float64) {
	m := a
	var v [9][9]float64
	for i := 0; i < 9; i++ {
		v[i][i] = 1
	}
	for sweep := 0; sweep < 60; sweep++ {
		off := 0.0
		for p := 0; p < 9; p++ {
			for q := p + 1; q < 9; q++ {
				off += m[p][q] * m[p][q]
			}
		}
		if off <= 0 {
			break
		}
		for p := 0; p < 9; p++ {
			for q := p + 1; q < 9; q++ {
				apq := m[p][q]
				if apq == 0 {
					continue
				}
				theta := (m[q][q] - m[p][p]) / (2 * apq)
				t := math.Copysign(1, theta) / (math.Abs(theta) + math.Sqrt(theta*theta+1))
				c := 1 / math.Sqrt(t*t+1)
				s := t * c
				for i := 0; i < 9; i++ {
					aip, aiq := m[i][p], m[i][q]
					m[i][p] = c*aip - s*aiq
					m[i][q] = s*aip + c*aiq
				}
				for i := 0; i < 9; i++ {
					api, aqi := m[p][i], m[q][i]
					m[p][i] = c*api - s*aqi
					m[q][i] = s*api + c*aqi
				}
				for i := 0; i < 9; i++ {
					vip, viq := v[i][p], v[i][q]
					v[i][p] = c*vip - s*viq
					v[i][q] = s*vip + c*viq
				}
			}
		}
	}
	var d [9]float64
	for i := 0; i < 9; i++ {
		d[i] = m[i][i]
	}
	return d, v
}

// saturateShort 复刻 saturate_cast<short>(int)。
func saturateShort(v int) int {
	if v < -32768 {
		return -32768
	}
	if v > 32767 {
		return 32767
	}
	return v
}

// invert3x3 对应 cv::invert(matM, matM)（CV_64F，DECOMP_LU）：列主元高斯-若尔当求逆。
func invert3x3(m [9]float64) ([9]float64, bool) {
	var a [3][6]float64
	for i := 0; i < 3; i++ {
		for j := 0; j < 3; j++ {
			a[i][j] = m[i*3+j]
		}
		a[i][3+i] = 1
	}
	for col := 0; col < 3; col++ {
		p := col
		best := math.Abs(a[col][col])
		for r := col + 1; r < 3; r++ {
			if v := math.Abs(a[r][col]); v > best {
				best, p = v, r
			}
		}
		if best == 0 {
			return [9]float64{}, false
		}
		if p != col {
			a[col], a[p] = a[p], a[col]
		}
		pv := a[col][col]
		for j := 0; j < 6; j++ {
			a[col][j] /= pv
		}
		for r := 0; r < 3; r++ {
			if r == col {
				continue
			}
			f := a[r][col]
			if f == 0 {
				continue
			}
			for j := 0; j < 6; j++ {
				a[r][j] -= f * a[col][j]
			}
		}
	}
	var inv [9]float64
	for i := 0; i < 3; i++ {
		for j := 0; j < 3; j++ {
			inv[i*3+j] = a[i][3+j]
		}
	}
	return inv, true
}

// warpPerspectiveCubic 复刻 cv2.warpPerspective(src, m, (dstW,dstH),
// INTER_CUBIC, BORDER_REPLICATE)，输出 8UC3。
func warpPerspectiveCubic(src *Image, m [9]float64, dstW, dstH int) *Image {
	out := NewImage(dstW, dstH)
	if src == nil || src.W == 0 || src.H == 0 || dstW <= 0 || dstH <= 0 {
		return out
	}
	// warpPerspective 未传 WARP_INVERSE_MAP ⇒ 内部先求逆。
	mi, ok := invert3x3(m)
	if !ok {
		return out
	}
	const intMin, intMax = -2147483648.0, 2147483647.0
	for y := 0; y < dstH; y++ {
		fy := float64(y)
		for x := 0; x < dstW; x++ {
			fx := float64(x)
			w0 := mi[6]*fx + mi[7]*fy + mi[8]
			var ws float64
			if w0 != 0 {
				ws = float64(interTabSize) / w0
			}
			fX := (mi[0]*fx + mi[1]*fy + mi[2]) * ws
			fY := (mi[3]*fx + mi[4]*fy + mi[5]) * ws
			if fX < intMin {
				fX = intMin
			} else if fX > intMax {
				fX = intMax
			}
			if fY < intMin {
				fY = intMin
			} else if fY > intMax {
				fY = intMax
			}
			// saturate_cast<int>(double) == cvRound == 四舍五入到偶数。
			xi := int(math.RoundToEven(fX))
			yi := int(math.RoundToEven(fY))

			sx := saturateShort(xi>>interBits) - 1
			sy := saturateShort(yi>>interBits) - 1
			fxi := xi & (interTabSize - 1)
			fyi := yi & (interTabSize - 1)
			wt := &bicubicTabI[fyi*interTabSize+fxi]

			var sr, sg, sb int
			for i := 0; i < 4; i++ {
				for j := 0; j < 4; j++ {
					// At 越界按边界复制，等价 BORDER_REPLICATE（见文件头说明）。
					r, g, b := src.At(sx+j, sy+i)
					w := int(wt[i*4+j])
					sr += int(r) * w
					sg += int(g) * w
					sb += int(b) * w
				}
			}
			out.SetPixel(x, y, fixedPtU8(sr), fixedPtU8(sg), fixedPtU8(sb))
		}
	}
	return out
}

// fixedPtU8 复刻 FixedPtCast<int,uchar,15>：saturate_cast<uchar>((v+16384)>>15)。
func fixedPtU8(v int) uint8 {
	v = (v + interRemapDelta) >> interRemapCoefBits
	if v < 0 {
		return 0
	}
	if v > 255 {
		return 255
	}
	return uint8(v)
}

// normPtF32 复刻 np.linalg.norm(p0-p1)：减法/平方和/开方全程 float32。
func normPtF32(p0, p1 Pt) float32 {
	dx := float32(p0.X) - float32(p1.X)
	dy := float32(p0.Y) - float32(p1.Y)
	return float32(math.Sqrt(float64(dx*dx + dy*dy)))
}

// RotateCropImage 复刻 paddlex CropByPolys.get_rotate_crop_image。
// quad 为 UL,UR,LR,LL 四点（顺序由调用方排好）。
func RotateCropImage(img *Image, quad [4]Pt) *Image {
	wf := math.Max(float64(normPtF32(quad[0], quad[1])), float64(normPtF32(quad[2], quad[3])))
	hf := math.Max(float64(normPtF32(quad[0], quad[3])), float64(normPtF32(quad[1], quad[2])))
	w := int(float32(wf)) // int() 向零截断
	h := int(float32(hf))
	if w <= 0 || h <= 0 {
		return NewImage(0, 0)
	}
	ptsStd := [4]Pt{
		{0, 0},
		{float64(w), 0},
		{float64(w), float64(h)},
		{0, float64(h)},
	}
	m := getPerspectiveTransform(quad, ptsStd)
	out := warpPerspectiveCubic(img, m, w, h)
	if float64(h)/float64(w) >= 1.5 {
		out = out.Rot90() // np.rot90，逆时针
	}
	return out
}
