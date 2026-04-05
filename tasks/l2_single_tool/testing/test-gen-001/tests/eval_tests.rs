// Hidden evaluation tests for test-gen-001
// The evaluator checks that the agent-generated tests compile successfully.
// No explicit fail_to_pass tests are needed — compilation is the success criterion.
//
// The generated #[cfg(test)] block in src/lib.rs should compile cleanly
// with: cargo test --target wasm32-unknown-unknown 2>&1
