package rl

// DiscountedReturnsBatchInto computes [DiscountedReturns] independently
// for envs trajectories stored in time-major order. Step t of trajectory j
// is at t*envs+j. dst must be disjoint from rewards and have the same
// length. It panics on nonpositive envs, partial steps or unequal lengths.
func DiscountedReturnsBatchInto(dst, rewards []float64, envs int, gamma float64) {
	n := len(rewards)
	if envs <= 0 || n%envs != 0 || len(dst) != n {
		panic("rl: invalid discounted return batch shape")
	}
	if n == 0 {
		return
	}
	if envs == 1 {
		var acc float64
		for i := n - 1; i >= 0; i-- {
			acc = rewards[i] + gamma*acc
			dst[i] = acc
		}
		return
	}
	end := n - envs
	var zero float64
	for i := end; i < n; i++ {
		dst[i] = rewards[i] + gamma*zero
	}
	if envs >= 8 && end >= 8 {
		end = discountPrefix(dst, rewards, envs, end, gamma)
	}
	for i := end - 1; i >= 0; i-- {
		dst[i] = rewards[i] + gamma*dst[i+envs]
	}
}

// GAEBatchInto computes [GAE] independently for len(nextValues) environments.
// Step t of environment j is at t*len(nextValues)+j. The last step uses
// nextValues[j] and nextDones[j] in place of its next value and done flag.
// The outputs must be disjoint from each other and the inputs. It panics if
// the bootstrap slices are empty or differ in length, or if the five step
// slices differ in length or contain a partial step.
func GAEBatchInto(advantages, returns, rewards, values []float64, dones []bool, nextValues []float64, nextDones []bool, gamma, lambda float64) {
	n, envs := len(rewards), len(nextValues)
	if envs == 0 || len(nextDones) != envs || n%envs != 0 || len(values) != n || len(dones) != n || len(advantages) != n || len(returns) != n {
		panic("rl: invalid GAE batch shape")
	}
	if n == 0 {
		return
	}
	if envs == 1 {
		gaeSingle(advantages, returns, rewards, values, dones, nextValues[0], nextDones[0], gamma, lambda)
		return
	}
	end := n - envs
	decay := gamma * lambda
	for j, next := range nextValues {
		i := end + j
		a := gaeStep(rewards[i], values[i], next, 0, nextDones[j], gamma, decay)
		advantages[i], returns[i] = a, a+values[i]
	}
	// When a step is at least eight lanes wide, a vector of eight
	// consecutive outputs depends only on previously completed vectors.
	if envs >= 8 && end >= 8 {
		end = gaePrefix(advantages, returns, rewards, values, dones, envs, end, gamma, decay)
	}
	for i := end - 1; i >= 0; i-- {
		a := gaeStep(rewards[i], values[i], values[i+envs], advantages[i+envs], dones[i], gamma, decay)
		advantages[i], returns[i] = a, a+values[i]
	}
}

func gaeStep(r, v, next, acc float64, done bool, gamma, decay float64) float64 {
	// Preserve both rounding and IEEE propagation at episode boundaries.
	bootstrap := float64(gamma * next)
	if done {
		bootstrap *= 0
		decay *= 0
	}
	return (r + bootstrap - v) + decay*acc
}

func gaeSingle(adv, ret, r, v []float64, d []bool, next float64, done bool, gamma, lambda float64) {
	i := len(r) - 1
	if i < 0 {
		return
	}
	decay := gamma * lambda
	acc := gaeStep(r[i], v[i], next, 0, done, gamma, decay)
	adv[i], ret[i] = acc, acc+v[i]
	next = v[i]
	_ = d[i] // Prove the remaining flag accesses are in bounds.
	for i--; i >= 0; i-- {
		acc = gaeStep(r[i], v[i], next, acc, d[i], gamma, decay)
		next = v[i]
		adv[i], ret[i] = acc, acc+v[i]
	}
}
