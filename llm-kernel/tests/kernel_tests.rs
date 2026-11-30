use llm_kernel::VulkanContext;

#[test]
fn vulkan_detect_does_not_panic() {
    let info = VulkanContext::detect_adapter();
    if let Some(d) = info {
        assert!(!d.name.is_empty());
    }
}

#[cfg(feature = "vulkan")]
#[test]
fn vulkan_matmul_rmsnorm_silu_softmax_match_cpu() {
    let Ok(vk) = VulkanContext::try_new() else {
        // Headless CI without a Vulkan ICD skips GPU execution cleanly.
        return;
    };

    // 1. MatMul: [2, 3] @ [3, 2]
    let a = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let b = [7.0f32, 8.0, 9.0, 10.0, 11.0, 12.0];
    let c = vk.matmul(&a, &b, 2, 3, 2).unwrap();
    let expected_c = [58.0f32, 64.0, 139.0, 154.0];
    for (got, exp) in c.iter().zip(expected_c.iter()) {
        assert!((got - exp).abs() < 1e-3, "matmul got={got} exp={exp}");
    }

    // 2. SiLU
    let x = [-2.0f32, -0.5, 0.0, 0.5, 2.0];
    let s = vk.silu(&x).unwrap();
    for (&xi, &si) in x.iter().zip(s.iter()) {
        let exp = xi / (1.0 + (-xi).exp());
        assert!((si - exp).abs() < 1e-4, "silu({xi}) got={si} exp={exp}");
    }

    // 3. RMSNorm
    let rx = [1.0f32, 2.0, 3.0, 4.0];
    let rw = [1.0f32, 0.5, 2.0, 1.5];
    let ry = vk.rmsnorm(&rx, &rw, 1, 4, 1e-6).unwrap();
    let rms = ((1.0 + 4.0 + 9.0 + 16.0) / 4.0f32 + 1e-6).sqrt();
    for i in 0..4 {
        let exp = (rx[i] / rms) * rw[i];
        assert!((ry[i] - exp).abs() < 1e-4, "rmsnorm[{i}] got={} exp={exp}", ry[i]);
    }

    // 4. Softmax
    let sx = [1.0f32, 2.0, 3.0];
    let sy = vk.softmax(&sx, 1, 3).unwrap();
    let sum: f32 = sy.iter().sum();
    assert!((sum - 1.0).abs() < 1e-4, "softmax sum={sum}");
    assert!(sy[2] > sy[1] && sy[1] > sy[0]);
}
