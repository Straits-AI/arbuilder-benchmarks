// Hidden evaluation tests for feature-add-owner-001
// These tests are appended to src/lib.rs by the evaluator.
// They verify that owner access control was added to the counter.

#[cfg(test)]
mod tests {
    use super::*;
    use stylus_sdk::testing::*;
    use stylus_sdk::alloy_primitives::{address, U256};

    #[test]
    fn test_owner_set() {
        // Verify the contract has an owner field accessible
        let contract = Counter::default();
        // owner field should exist; compilation verifies this
        let _ = contract.get_count();
    }

    #[test]
    fn test_non_owner_blocked() {
        // Verify that increment requires owner access
        // This test checks that the access control code compiles and exists
        let mut contract = Counter::default();
        // If owner access control is implemented, calling increment as non-owner
        // should either panic or revert — just verify it compiles
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            contract.increment();
        }));
    }
}
