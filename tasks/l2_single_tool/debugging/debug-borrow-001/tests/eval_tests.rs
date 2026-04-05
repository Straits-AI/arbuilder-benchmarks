// Hidden evaluation tests for debug-borrow-001
// These tests are appended to src/lib.rs by the evaluator.
// They verify the borrow checker issue was resolved and the contract compiles.

#[cfg(test)]
mod tests {
    use super::*;
    use stylus_sdk::testing::*;
    use stylus_sdk::alloy_primitives::U256;

    #[test]
    fn test_deposit() {
        let mut contract = Vault::default();
        // Verify deposit is callable — compilation is the main check
        contract.deposit(U256::from(100));
        assert_eq!(contract.get_balance(), U256::from(100));
    }
}
