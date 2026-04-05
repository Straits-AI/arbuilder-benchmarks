// Hidden evaluation tests for create-erc20-001
// These tests are appended to src/lib.rs by the evaluator.
// They verify that a working ERC20 contract was generated.

#[cfg(test)]
mod tests {
    use super::*;
    use stylus_sdk::testing::*;
    use stylus_sdk::alloy_primitives::{address, U256};

    #[test]
    fn test_name() {
        let contract = Erc20::default();
        let name = contract.name();
        assert!(!name.is_empty(), "Token name should not be empty");
    }

    #[test]
    fn test_balance_of_zero() {
        let contract = Erc20::default();
        let zero_addr = address!("0000000000000000000000000000000000000001");
        assert_eq!(contract.balance_of(zero_addr), U256::ZERO);
    }

    #[test]
    fn test_transfer() {
        let mut contract = Erc20::default();
        let recipient = address!("0000000000000000000000000000000000000002");
        // A basic transfer from zero supply should either succeed or revert gracefully
        // We just verify the function exists and is callable
        let _ = contract.transfer(recipient, U256::ZERO);
    }
}
