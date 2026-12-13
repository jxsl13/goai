package sampling

// PenalizeLogit applies sign-aware repetition and additive history penalties.
func PenalizeLogit(logit float64, count int32, repetition, frequency, presence float64) float64 {
	if count == 0 {
		return logit
	}
	if repetition > 0 && repetition != 1 {
		if logit > 0 {
			logit /= repetition
		} else {
			logit *= repetition
		}
	}
	return logit - (frequency*float64(count) + presence)
}
