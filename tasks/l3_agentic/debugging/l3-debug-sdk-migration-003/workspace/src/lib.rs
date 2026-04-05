#![cfg_attr(not(any(test, feature = "export-abi")), no_main)]
#![cfg_attr(not(any(test, feature = "export-abi")), no_std)]
#[macro_use]
extern crate alloc;

use alloc::{vec, vec::Vec};
use stylus_sdk::prelude::*;
use stylus_sdk::msg;
use alloy_primitives::{Address, U256};

sol_storage! {
    #[entrypoint]
    pub struct Treasury {
        address owner;
        uint256 balance;
    }
}

#[public]
impl Treasury {
    pub fn deposit(&mut self) {
        // BUG: msg::sender() and msg::value() are 0.9 API, removed in 0.10
        let amount = msg::value();
        let current = self.balance.get();
        self.balance.set(current + amount);
    }

    pub fn get_owner(&self) -> Address {
        // BUG: msg::sender() is 0.9 API
        msg::sender()
    }

    pub fn get_balance(&self) -> U256 {
        self.balance.get()
    }
}
