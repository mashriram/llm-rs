//! `LLM_USE_ATEN_IR` decides between a native and a traced graph. One test in
//! its own program, as it sets the variable.

mod common;
#[path = "common/tolerance.rs"]
mod tolerance;

use anyhow::{Context, Result};
use common::reference;
use std::path::Path;

#[test]
fn zero_means_the_native_graph() -> Result<()> {
    let own = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/reference/llama_linear");
    let dir = std::env::temp_dir().join(format!("llm_graph_choice_{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    for e in std::fs::read_dir(&own)? {
        let from = e?.path();
        std::fs::copy(&from, dir.join(from.file_name().context("file name")?))?;
    }
    // A traced graph that nobody can load.
    std::fs::write(dir.join("graph.ir.json"), "{}")?;

    std::env::remove_var("LLM_USE_ATEN_IR");
    let used = reference::worst_difference(&dir);
    std::env::set_var("LLM_USE_ATEN_IR", "0");
    let native = reference::worst_difference(&dir);
    // A family without a native graph.
    let config = std::fs::read_to_string(dir.join("config.json"))?;
    let kind = serde_json::from_str::<serde_json::Value>(&config)?["model_type"].as_str().context("model_type")?.to_string();
    std::fs::write(dir.join("config.json"), config.replace(&format!("\"{kind}\""), "\"nobody_knows_it\"").replace("LlamaForCausalLM", "NobodyForCausalLM"))?;
    let unknown = reference::load(&dir).map(|_| ());
    std::env::set_var("LLM_USE_ATEN_IR", "maybe");
    let typo = reference::load(&dir).map(|_| ());
    std::fs::remove_dir_all(&dir)?;

    assert!(used.is_err(), "the traced graph in the folder was not used");
    assert!(native? <= tolerance::tolerance());
    let said = |r: Result<()>| format!("{:#}", r.expect_err("must not load"));
    let e = said(unknown);
    assert!(e.contains("LLM_USE_ATEN_IR=0"), "{e}");
    let e = said(typo);
    assert!(e.contains("maybe"), "{e}");
    Ok(())
}
