// Hidden evaluation tests for create-counter-001
// These tests are appended to src/lib.rs by the evaluator.
// They verify that a working counter contract was generated.

#[cfg(test)]
mod tests {
    use super::*;
    use stylus_sdk::testing::*;

    #[test]
    fn test_initial_count_zero() {
        let contract = Counter::default();
        assert_eq!(contract.get_count(), U256::ZERO);
    }

    #[test]
    fn test_increment() {
        let mut contract = Counter::default();
        contract.increment();
        assert_eq!(contract.get_count(), U256::from(1));
    }

    #[test]
    fn test_decrement() {
        let mut contract = Counter::default();
        contract.increment();
        contract.increment();
        contract.decrement();
        assert_eq!(contract.get_count(), U256::from(1));
    }
}
