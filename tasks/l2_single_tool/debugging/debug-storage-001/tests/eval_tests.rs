// Hidden evaluation tests for debug-storage-001
// These tests are appended to src/lib.rs by the evaluator.
// They verify that set_value correctly persists values.

#[cfg(test)]
mod tests {
    use super::*;
    use stylus_sdk::testing::*;
    use stylus_sdk::alloy_primitives::U256;

    #[test]
    fn test_set_and_get() {
        let mut contract = Storage::default();
        contract.set_value(U256::from(42));
        assert_eq!(contract.get_value(), U256::from(42));
    }

    #[test]
    fn test_set_multiple_times() {
        let mut contract = Storage::default();
        contract.set_value(U256::from(10));
        contract.set_value(U256::from(99));
        assert_eq!(contract.get_value(), U256::from(99));
    }
}
