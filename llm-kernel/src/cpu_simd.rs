//! Plain Rust loops compiled for the vector width of the CPU that runs them.

/// Defines a function whose body is compiled once as is and, on x86, again
/// for AVX2 and AVX-512; each call takes the best one the CPU has. The body
/// must be simple loops the compiler can vectorize. ARM builds already target
/// NEON, so the plain version is vectorized there.
macro_rules! per_cpu {
    ($(#[$m:meta])* $vis:vis fn $name:ident($($a:ident: $t:ty),* $(,)?) $body:block) => {
        $(#[$m])*
        #[allow(clippy::too_many_arguments)]
        $vis fn $name($($a: $t),*) {
            #[inline(always)]
            #[allow(clippy::too_many_arguments)]
            fn plain($($a: $t),*) $body
            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx2,fma")]
                #[allow(clippy::too_many_arguments)]
                fn avx512($($a: $t),*) {
                    plain($($a),*)
                }
                #[target_feature(enable = "avx2,fma")]
                #[allow(clippy::too_many_arguments)]
                fn avx2($($a: $t),*) {
                    plain($($a),*)
                }
                if std::is_x86_feature_detected!("avx512f")
                    && std::is_x86_feature_detected!("avx512bw")
                    && std::is_x86_feature_detected!("avx512vl")
                    && std::is_x86_feature_detected!("avx512dq")
                    && std::is_x86_feature_detected!("fma")
                {
                    // SAFETY: the CPU has every feature the function enables.
                    return unsafe { avx512($($a),*) };
                }
                if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
                    // SAFETY: as above.
                    return unsafe { avx2($($a),*) };
                }
            }
            plain($($a),*)
        }
    };
}
pub(crate) use per_cpu;

/// `e^x` within two units in the last place, branch-free. Results below the
/// smallest normal number become it.
#[inline(always)]
pub(crate) fn exp(x: f32) -> f32 {
    // Clamped to where 2^n stays a normal number.
    let x = if x < -87.0 { -87.0 } else { x };
    let x = if x > 88.0 { 88.0 } else { x };
    const TO_INT: f32 = 12_582_912.0; // 1.5 * 2^23: adding it rounds to an integer
    let shifted = x * std::f32::consts::LOG2_E + TO_INT;
    let n = shifted - TO_INT;
    let r = x - n * 0.693_359_4 - n * -2.121_944_4e-4;
    let p = 1.987_569_1e-4;
    let p = p * r + 1.398_199_9e-3;
    let p = p * r + 8.333_452e-3;
    let p = p * r + 4.166_579_6e-2;
    let p = p * r + 1.666_666_5e-1;
    let p = p * r + 5e-1;
    let y = p * r * r + r + 1.0;
    let bits = shifted.to_bits().wrapping_sub(TO_INT.to_bits()).wrapping_add(127) << 23;
    y * f32::from_bits(bits)
}

per_cpu! {
    /// `x / (1 + e^-x)` in place.
    pub(crate) fn silu(xs: &mut [f32]) {
        for x in xs {
            *x /= 1.0 + exp(-*x);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exp_and_silu_match_the_library() {
        let xs: Vec<f32> = (-8600..8800).map(|i| i as f32 * 0.01).chain([0.0, -0.0, 1e-7]).collect();
        for &x in &xs {
            let (got, want) = (exp(x), x.exp());
            assert!((got - want).abs() <= want * 3e-7, "exp({x}) = {got}, not {want}");
        }
        assert!(exp(-1e9) < 2e-38 && exp(1e9) > 1e38 && exp(f32::NAN).is_nan());
        let mut ys = xs.clone();
        silu(&mut ys);
        for (x, y) in xs.iter().zip(ys) {
            let want = x / (1.0 + (-x).exp());
            assert!((y - want).abs() <= want.abs() * 5e-7 + 1e-36, "silu({x}) = {y}, not {want}");
        }
    }
}
