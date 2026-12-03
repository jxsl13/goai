//go:build !darwin && !linux

package cputime

import "errors"

func Read() (user, system int64, err error) {
	return 0, 0, errors.New("concurrent CPU time measurement requires macOS or Linux")
}
