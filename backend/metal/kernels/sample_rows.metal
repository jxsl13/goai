#include <metal_stdlib>
using namespace metal;

constant uint lanes = 256;
constant uint groups = 8;

struct Row {
    float inv_temperature;
    float top_p;
    float uniform;
    uint row, top_k;
    float min_p, radius;
    uint adjusted;
    float draw_inv_temperature;
};

struct Result {
    int token;
    float logit;
    float peak;
    uint padding;
    ulong weight_total, cutoff_before, cutoff_through, draw_before, draw_through, kept;
    float min_p_discarded, min_p_kept;
    float k_boundary, p_boundary;
    uint near_k, near_p;
};

struct Split {
    uint lower_min, lower_max, upper_min, upper_max;
    ulong upper_mass;
};

static uint key(float v) {
    uint bits = as_type<uint>(v == 0.0f ? 0.0f : v);
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

static float unkey(uint ordered) {
    return as_type<float>((ordered & 0x80000000u) ? ordered ^ 0x80000000u : ~ordered);
}

static bool eligible(device const uint *mask, uint i) {
    return (mask[i >> 5] & (1u << (i & 31))) != 0;
}

static float row_max(float lane_value, uint lane, uint group, threadgroup float *scratch) {
    float v = simd_max(lane_value);
    if (lane == 0) scratch[group] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float out = simd_max(lane < groups ? scratch[lane] : -INFINITY);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return out;
}

// Accumulate fixed-point weights using 24-bit limbs so simd_sum stays
// within its native uint range, including the carry between limbs.
static ulong simd_mass(ulong x) {
    ulong a = simd_sum(uint(x & 0xffffffu));
    ulong b = simd_sum(uint((x >> 24) & 0xffffffu));
    ulong c = simd_sum(uint(x >> 48));
    return a + (b << 24) + (c << 48);
}

static ulong row_sum(ulong lane_value, uint lane, uint group, threadgroup ulong *scratch) {
    ulong v = simd_mass(lane_value);
    if (lane == 0) scratch[group] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ulong out = simd_mass(lane < groups ? scratch[lane] : 0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return out;
}

// Ceil an integer mass times a Float32 probability without losing its low
// bits to a Float32 conversion. The significand is at most 24 bits.
static ulong probability_mass(ulong mass, float probability) {
    if (probability <= 0.0f) return 0;
    uint bits = as_type<uint>(probability);
    uint exponent = (bits >> 23) & 255;
    uint significand = bits & 0x7fffffu;
    if (exponent != 0) significand |= 0x800000u;
    uint shift = exponent == 0 ? 149 : 150 - exponent;
    ulong lo_product = ulong(uint(mass)) * significand;
    ulong high = (mass >> 32) * significand + (lo_product >> 32);
    uint low = uint(lo_product);
    if (shift < 32) {
        ulong quotient = (high << (32 - shift)) | (low >> shift);
        return quotient + ((low & ((1u << shift) - 1)) != 0);
    }
    uint upper_shift = shift - 32;
    if (upper_shift >= 64) return (high != 0 || low != 0) ? 1 : 0;
    ulong quotient = high >> upper_shift;
    return quotient + ((high & ((1ul << upper_shift) - 1)) != 0 || low != 0);
}

// Error-free subtraction and fused multiply-add recover the exponent's
// low bits before approximating exp in binary32.
static ulong fixed_weight(float value, float maximum, float temperature_inv) {
    float diff = value - maximum;
    float recovered = diff - value;
    float residual = (value - (diff - recovered)) + (-maximum - recovered);
    float exponent = diff * temperature_inv;
    // Below this depth the true weight is smaller than one fixed-point unit.
    if (exponent < -42.0f) return 0;
    float correction = fma(diff, temperature_inv, -exponent) + residual * temperature_inv;
    float w = exp(exponent) * exp(correction);
    return ulong(w * 0x1p40f + 0.5f);
}

static Split split_reduce(Split local, uint lane, uint group, threadgroup Split *scratch) {
    Split merged = {
        simd_min(local.lower_min), simd_max(local.lower_max),
        simd_min(local.upper_min), simd_max(local.upper_max),
        simd_mass(local.upper_mass),
    };
    if (lane == 0) scratch[group] = merged;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    Split v = lane < groups ? scratch[lane] : Split{UINT_MAX, 0, UINT_MAX, 0, 0};
    Split out = {
        simd_min(v.lower_min), simd_max(v.lower_max),
        simd_min(v.upper_min), simd_max(v.upper_max),
        simd_mass(v.upper_mass),
    };
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return out;
}

static uint find_cutoff(device const float *values, device const ulong *weights, uint width,
                        uint lower, uint upper, ulong remaining, bool by_count,
                        uint tid, uint lane, uint group, threadgroup Split *splits) {
    while (lower < upper) {
        uint middle = lower + ((upper - lower) >> 1) + 1;
        Split local = {UINT_MAX, 0, UINT_MAX, 0, 0};
        for (uint i = tid; i < width; i += lanes) {
            uint k = key(values[i]);
            if (k < lower || k > upper || weights[i] == 0) continue;
            if (k >= middle) {
                local.upper_min = min(local.upper_min, k);
                local.upper_max = max(local.upper_max, k);
                local.upper_mass += by_count ? 1 : weights[i];
            } else {
                local.lower_min = min(local.lower_min, k);
                local.lower_max = max(local.lower_max, k);
            }
        }
        Split split = split_reduce(local, lane, group, splits);
        if (split.lower_min == UINT_MAX ||
                (split.upper_min != UINT_MAX && remaining <= split.upper_mass)) {
            lower = split.upper_min;
            upper = split.upper_max;
        } else {
            remaining -= split.upper_mass;
            lower = split.lower_min;
            upper = split.lower_max;
        }
    }

    return lower;
}

kernel void sample_masked_rows(
    device const float *logits [[buffer(0)]],
    device const uint *masks [[buffer(1)]],
    device const Row *rows [[buffer(2)]],
    device ulong *mass_buffer [[buffer(3)]],
    device Result *results [[buffer(4)]],
    constant uint &width [[buffer(5)]],
    device const float *adjusted [[buffer(6)]],
    uint draw [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint group [[simdgroup_index_in_threadgroup]]) {
    Row params = rows[draw];
    uint row = params.row;
    device const float *raw = logits + row * width;
    device const float *values = params.adjusted != 0 ? adjusted + (params.adjusted - 1) * width : raw;
    device ulong *weights = mass_buffer + draw * width;
    device const uint *mask = masks + row * ((width + 31) / 32);
    threadgroup float peaks[groups];
    threadgroup ulong reductions[lanes];
    threadgroup Split splits[groups];

    float local_peak = -INFINITY, raw_peak = -INFINITY;
    for (uint i = tid; i < width; i += lanes) {
        float v = values[i];
        if (eligible(mask, i)) {
            if (isnan(v) || (isfinite(v) && abs(v) > 0x1p120f)) v = INFINITY;
            local_peak = max(local_peak, v);
            if (params.adjusted != 0) raw_peak = max(raw_peak, raw[i]);
        }
    }
    float peak = row_max(local_peak, lane, group, peaks);
    raw_peak = params.adjusted != 0 ? row_max(raw_peak, lane, group, peaks) : peak;
    if (!isfinite(peak)) {
        if (tid == 0) results[draw] = Result{-1, 0, peak, 0, 0, 0, 0, 0, 0, 0, 0, 0};
        return;
    }

    if (params.inv_temperature == 0.0f) {
        Split candidates = {UINT_MAX, 0, UINT_MAX, 0, 0};
        for (uint i = tid; i < width; i += lanes) {
            if (!eligible(mask, i)) continue;
            float v = values[i];
            if (v == peak) candidates.lower_min = min(candidates.lower_min, i);
            if (abs(v - peak) <= params.radius) candidates.upper_mass++;
        }
        Split best = split_reduce(candidates, lane, group, splits);
        if (tid == 0) {
            int id = best.lower_min < width ? int(best.lower_min) : -1;
            results[draw] = Result{id, id < 0 ? -INFINITY : raw[id], raw_peak, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                                   peak, 0, uint(best.upper_mass), 0};
        }
        return;
    }

    // Temperature-last draws reweight the survivors; the filters below use
    // inv_temperature, which is then 1.
    bool reweight = params.draw_inv_temperature != params.inv_temperature;
    Split limits = {UINT_MAX, 0, UINT_MAX, 0, 0};
    for (uint i = tid; i < width; i += lanes) {
        float v = values[i];
        bool candidate = eligible(mask, i) && isfinite(v);
        ulong w = candidate ? fixed_weight(v, peak, params.inv_temperature) : 0;
        // A token too unlikely for one fixed-point unit at temperature 1 can
        // matter once heated, so it stays a candidate with one unit, within
        // the one-unit rounding error each weight already carries.
        if (reweight && candidate && w == 0) w = 1;
        weights[i] = w;
        if (w == 0) continue;
        uint k = key(v);
        limits.lower_min = min(limits.lower_min, k);
        limits.lower_max = max(limits.lower_max, k);
        limits.upper_mass += w;
    }
    threadgroup_barrier(mem_flags::mem_device);
    Split domain = split_reduce(limits, lane, group, splits);
    uint lower = domain.lower_min, upper = domain.lower_max;
    ulong domain_mass = domain.upper_mass;
    if (params.top_k != 0 && params.top_k < width) {
        lower = find_cutoff(values, weights, width, lower, upper, params.top_k, true, tid, lane, group, splits);
        ulong row_mass = 0;
        for (uint i = tid; i < width; i += lanes) {
            if (key(values[i]) >= lower) row_mass += weights[i];
        }
        domain_mass = row_sum(row_mass, lane, group, reductions);
    }
    uint k_cutoff = lower;
    bool has_top_p = params.top_p > 0.0f && params.top_p < 1.0f;
    if (has_top_p) {
        lower = find_cutoff(values, weights, width, lower, upper, probability_mass(domain_mass, params.top_p),
                            false, tid, lane, group, splits);
    }
    ulong min_weight = probability_mass(1ul << 40, params.min_p);

    // Contiguous chunks preserve token-ID order in the categorical draw.
    uint span = (width + lanes - 1) / lanes;
    uint start = min(tid * span, width), end = min(start + span, width);
    ulong chunk = 0, above_cutoff = 0, at_cutoff = 0;
    uint near_k = 0, near_p = 0;
    float discarded = 0, least_kept = INFINITY;
    for (uint i = start; i < end; i++) {
        uint k = key(values[i]);
        ulong weight = weights[i];
        if (params.radius > 0.0f && weight > 0) {
            if (params.top_k != 0 && params.top_k < width &&
                    abs(values[i] - unkey(k_cutoff)) <= params.radius) near_k++;
            if (has_top_p && k >= k_cutoff &&
                    abs(values[i] - unkey(lower)) <= params.radius) near_p++;
        }
        if (k < lower) continue;
        if (has_top_p) {
            at_cutoff += weight;
            if (k > lower) above_cutoff += weight;
        }
        if (weight >= min_weight) {
            chunk += reweight ? fixed_weight(values[i], peak, params.draw_inv_temperature) : weight;
            if (min_weight > 0 && weight > 0) least_kept = min(least_kept, float(weight));
        } else {
            discarded = max(discarded, float(weight));
        }
    }
    if (params.radius > 0.0f) {
        near_k = uint(row_sum(near_k, lane, group, reductions));
        near_p = uint(row_sum(near_p, lane, group, reductions));
    }
    ulong before_cutoff = 0, through_cutoff = 0;
    if (has_top_p) {
        before_cutoff = row_sum(above_cutoff, lane, group, reductions);
        through_cutoff = row_sum(at_cutoff, lane, group, reductions);
    }
    ulong total = row_sum(chunk, lane, group, reductions);
    if (params.min_p > 0.0f) {
        discarded = row_max(discarded, lane, group, peaks);
        least_kept = -row_max(-least_kept, lane, group, peaks);
    }
    reductions[tid] = chunk;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup uint selected;
    threadgroup ulong within, before_lane;
    if (tid == 0) {
        ulong target = probability_mass(total, params.uniform);
        selected = 0;
        within = 0;
        before_lane = 0;
        ulong prefix = 0;
        for (uint t = 0; t < lanes; t++) {
            ulong count = reductions[t];
            if (count > 0) {
                selected = t;
                before_lane = prefix;
                within = target - prefix;
                if (within <= count) break;
            }
            prefix += count;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid != selected) return;
    int which = -1;
    ulong prefix = 0, before = 0;
    for (uint i = start; i < end; i++) {
        if (key(values[i]) < lower || weights[i] == 0 || weights[i] < min_weight) continue;
        ulong w = reweight ? fixed_weight(values[i], peak, params.draw_inv_temperature) : weights[i];
        if (w == 0) continue; // heated below one unit: never drawn
        which = int(i);
        before = prefix;
        prefix += w;
        if (prefix >= within) break;
    }
    results[draw] = Result{which, which < 0 ? -INFINITY : raw[which], raw_peak, 0,
                          domain_mass, before_cutoff, through_cutoff, before_lane + before, before_lane + prefix, total,
                          discarded, least_kept, unkey(k_cutoff), unkey(lower), near_k, near_p};
}

kernel void gather_sample_logits(device const float *logits [[buffer(0)]],
                                 device const uint *positions [[buffer(1)]],
                                 device float *scores [[buffer(2)]],
                                 uint i [[thread_position_in_grid]]) {
    scores[i] = logits[positions[i]];
}

kernel void patch_sample_logits(device float *logits [[buffer(0)]],
                                device const uint *positions [[buffer(1)]],
                                device const float *scores [[buffer(2)]],
                                uint i [[thread_position_in_grid]]) {
    logits[positions[i]] = scores[i];
}
