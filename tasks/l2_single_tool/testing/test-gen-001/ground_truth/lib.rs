#![cfg_attr(not(any(test, feature = "export-abi")), no_main)]
#![cfg_attr(not(any(test, feature = "export-abi")), no_std)]
#[macro_use]
extern crate alloc;

use alloc::{vec, vec::Vec};

use stylus_sdk::{
    alloy_primitives::U256,
    prelude::*,
    storage::StorageU256,
};

sol_storage! {
    #[entrypoint]
    pub struct Counter {
        uint256 count;
    }
}

#[public]
impl Counter {
    pub fn get_count(&self) -> U256 {
        self.count.get()
    }

    pub fn increment(&mut self) {
        let current = self.count.get();
        self.count.set(current + U256::from(1));
    }

    pub fn decrement(&mut self) {
        let current = self.count.get();
        if current > U256::ZERO {
            self.count.set(current - U256::from(1));
        }
    }
}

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

    #[test]
    fn test_decrement_no_underflow() {
        let mut contract = Counter::default();
        contract.decrement(); // Should not panic or underflow
        assert_eq!(contract.get_count(), U256::ZERO);
    }
}
