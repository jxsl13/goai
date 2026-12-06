//go:build goexperiment.simd && amxhalf

package gguf

import (
	"encoding/binary"

	"github.com/jxsl13/goai/internal/bf16amx"
)

//go:noescape
func packQ4KBlockF16(dst *uint16, q0, q1, q2, q3 *byte, coeff *float32, indexes *byte)

func packQ4KPanelF16(panel []uint16, weight []byte, k, rowBytes, col int) {
	var coeff [16][4]float32
	var from [4]*byte
	for column := 0; column < 32; column += 4 {
		for feature := 0; feature < k; feature += qkK {
			for r := 0; r < 4; r++ {
				start := (col+column+r)*rowBytes + (feature/qkK)*q4kBlockSize
				blk := weight[start:][:q4kBlockSize]
				from[r] = &blk[16]
				d := f16ToF32(binary.LittleEndian.Uint16(blk[0:]))
				dmin := f16ToF32(binary.LittleEndian.Uint16(blk[2:]))
				for pair := range 4 {
					sc0, m0 := getScaleMinK4(2*pair, blk[4:16])
					sc1, m1 := getScaleMinK4(2*pair+1, blk[4:16])
					coeff[4*pair+0][r] = d * float32(sc0)
					coeff[4*pair+1][r] = dmin * float32(m0)
					coeff[4*pair+2][r] = d * float32(sc1)
					coeff[4*pair+3][r] = dmin * float32(m1)
				}
			}
			packQ4KBlockF16(&panel[feature*32+column], from[0], from[1], from[2], from[3], &coeff[0][0], &qKByteToF32Indexes[0])
		}
	}
}

//go:noescape
func packQ6KBlockF16(dst *uint16, q0, q1, q2, q3 *byte, coeff *float32, indexes *byte)

func packQ6KPanelF16(panel []uint16, weight []byte, k, rowBytes, col int) {
	var coeff [16][4]float32
	var from [4]*byte
	for column := 0; column < 32; column += 4 {
		for feature := 0; feature < k; feature += qkK {
			for r := range 4 {
				start := (col+column+r)*rowBytes + (feature/qkK)*q6kBlockSize
				blk := weight[start:][:q6kBlockSize]
				from[r] = &blk[0]
				d := f16ToF32(binary.LittleEndian.Uint16(blk[208:]))
				for h := range 16 {
					coeff[h][r] = d * float32(int8(blk[192+h]))
				}
			}
			packQ6KBlockF16(&panel[feature*32+column], from[0], from[1], from[2], from[3], &coeff[0][0], &qKByteToF32Indexes[0])
		}
	}
}

func quantDecodeAMXHalf(input []float32, weight []byte, output []float32, qt QuantType, m, n, k, rowBytes int) bool {
	pack := packQ6KPanelF16
	if qt == Q4_K {
		pack = packQ4KPanelF16
	}
	return bf16amx.PackedF16(input, output, m, n, k, qmatmulParallelChunks, func(panel []uint16, col int) {
		pack(panel, weight, k, rowBytes, col)
	})
}
