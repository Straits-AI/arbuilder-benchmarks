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
    pub struct Storage {
        uint256 value;
    }
}

#[public]
impl Storage {
    pub fn get_value(&self) -> U256 {
        self.value.get()
    }

    pub fn set_value(&mut self, new_value: U256) {
        // FIX: use .set() to persist the value in contract storage
        self.value.set(new_value);
    }
}
