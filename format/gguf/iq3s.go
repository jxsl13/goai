package gguf

import (
	"encoding/binary"
	"fmt"
	"math"

	"github.com/jxsl13/goai/internal/half"
	"github.com/jxsl13/goai/tensor"
)

// IQ3_S importance-quant READ path (§T554 part 5): the 3.44-bit i-quant — a
// 512×4 grid over the odd-value codebook 1..15, 9-bit grid indices (qs byte +
// qh high bit), DIRECT sign bytes (no ksigns table), 4-bit sub-scales with
// db = d·(1+2s). Ported verbatim from gguf-py.
//
// Block layout (110 bytes for 256 elements): f16 d, 64 qs, 8 qh, 32 signs,
// 4 scale bytes (8 nibbles, one per 32 elements).

const (
	tIQ3_S        = 21 // ggml type id
	iq3sBlockSize = 110
)

// iq3sGridHex packs the 512×4 grid, one 3-bit element per nibble; injected
// programmatically from gguf-py.
const iq3sGridHex = "0000010002000500070010001100120014001600200021002500330040004200" +
	"4500470051005300600062007100740077000001010102010401100111011501" +
	"2001230127013101350144016101650172010002010205020702100213021602" +
	"2102250230023402420245024702510253027002730203031103150320032203" +
	"3103330336034403500352036703710375030004130417042104240432044004" +
	"4304510470040205040520052205260533054105450547056605730506061106" +
	"1306310652067106000702070407200722072607330750075407001001100210" +
	"0410101011101310151017102010221031103410361054105610611072100011" +
	"0111031106111011141121113011331141115011521170117611001212121512" +
	"1712201224123212401243125512601272120113041307131013131321132713" +
	"3013341341136213701303140514121414143114331442144614501454140115" +
	"1015131521153015321551152016241627164416461601170317101712172117" +
	"3517411762177017002001200320052007201020122014201620212023202720" +
	"3020322041204320452050205220672070207320752000210221102113211721" +
	"2221252131213421422151210122042207222122232230223722412253225722" +
	"7122742200230223052311232223242331233323422350236623012407242024" +
	"2324322435244124722475240425112522253725402553257025002602260726" +
	"2126552661260527112726273027432750270230113013301530173022303130" +
	"3330353042304430473051306330713001310331053114312131233140316031" +
	"7231763100321232203232323432503201331033143321332333273330334133" +
	"4333473355337333033411341634223431345234603464340135103512352535" +
	"3235443556357335163641360137033720372237353700400440124020402440" +
	"2740324041405040704002410741114113412241304135414341514155410142" +
	"0342104215422142334240425742624270420443114313432043224331433543" +
	"0044024424443744404471440545074521456245134634466046104715473047" +
	"4347514702501050145022504050445047505250665074500151035105511251" +
	"2151325172510052115223523052365253520253075310532753445351536553" +
	"7353015404542054325446541255265551555355425602570457225711601360" +
	"1560316033606060006120612761646112623462426255626262706200631463" +
	"2163406325644364626400650365346560650566406611671367007004700770" +
	"2070227036704070547062700271117124714371457101720472107216722172" +
	"3072517202733273357353730174057413742074507422754275027631760077"

var iq3sGridMap = [8]float32{1, 3, 5, 7, 9, 11, 13, 15}

// iq3sGrid is the decoded [512][4]float32 codebook, built once at init.
var iq3sGrid [512][4]float32

func init() {
	if len(iq3sGridHex) != 2048 {
		panic("gguf: iq3s grid hex length")
	}
	unhex := func(c byte) byte {
		if c > 0x40 {
			c += 9
		}
		return c & 0x0F
	}
	for e := range 512 {
		//perfscan:ignore PS3040 IQ3_S grid decode in init, one-time
		for b := range 2 {
			hi := unhex(iq3sGridHex[e*4+b*2])
			lo := unhex(iq3sGridHex[e*4+b*2+1])
			packed := hi<<4 | lo
			for k := range 2 {
				iq3sGrid[e][b*2+k] = iq3sGridMap[(packed>>(4*k))&0x7]
			}
		}
	}
}

// dequantIQ3_S decodes IQ3_S blocks into an F32 tensor of the given shape.
func dequantIQ3_S(shape tensor.Shape, data []byte) (*tensor.Tensor, error) {
	n := shape.Numel()
	if n%qkK != 0 {
		return nil, fmt.Errorf("gguf: IQ3_S numel %d not multiple of %d", n, qkK)
	}
	nb := n / qkK
	if len(data) != nb*iq3sBlockSize {
		return nil, fmt.Errorf("gguf: IQ3_S data %dB, want %d", len(data), nb*iq3sBlockSize)
	}
	out := tensor.New(tensor.F32, shape)
	dequantIQ3_SInto(out.Storage().F32(), data)
	return out, nil
}

// dequantIQ3_SInto decodes IQ3_S into caller-owned storage so QMatMul can
// reuse a fixed scratch set instead of allocating one tensor per weight row.
func dequantIQ3_SInto(dst []float32, data []byte) {
	for b := 0; b*qkK < len(dst); b++ {
		blk := data[b*iq3sBlockSize : (b+1)*iq3sBlockSize]
		//perfscan:ignore PS4001 one strided f16 scale per 110-byte quant block cannot use a same-layout bulk copy
		d := half.WidenF16(binary.LittleEndian.Uint16(blk[0:]))
		qs, qh, signs, scales := blk[2:66], blk[66:74], blk[74:106], blk[106:110]
		for g := range 8 { // 32 elements per scale nibble
			sc := scales[g/2] >> (4 * (g % 2)) & 0x0F
			db := d * (1 + 2*float32(sc))
			for j := range 4 { // 8 elements: two 4-wide grid rows
				i1, i2 := g*8+j*2, g*8+j*2+1
				u1 := uint16(qs[i1]) | uint16(qh[g]>>(j*2)&1)<<8
				u2 := uint16(qs[i2]) | uint16(qh[g]>>(j*2+1)&1)<<8
				r1, r2 := &iq3sGrid[u1], &iq3sGrid[u2]
				sg := signs[g*4+j]
				base := b*qkK + g*32 + j*8
				y := dst[base : base+8]
				for k := range 4 {
					// branchless negate — see iq2xxs.go (docs/perf-notes-lowlevel.md)
					sb1 := (uint32(sg>>k) & 1) << 31
					sb2 := (uint32(sg>>(k+4)) & 1) << 31
					y[k] = math.Float32frombits(math.Float32bits(db*r1[k]) ^ sb1)
					y[k+4] = math.Float32frombits(math.Float32bits(db*r2[k]) ^ sb2)
				}
			}
		}
	}
}
