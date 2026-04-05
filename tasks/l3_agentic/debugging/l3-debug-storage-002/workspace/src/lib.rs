#![cfg_attr(not(any(test, feature = "export-abi")), no_main)]
#![cfg_attr(not(any(test, feature = "export-abi")), no_std)]
#[macro_use]
extern crate alloc;

use alloc::{vec, vec::Vec};
use stylus_sdk::prelude::*;
use alloy_primitives::U256;

sol_storage! {
    #[entrypoint]
    pub struct Vault {
        uint256 total_deposited;
        mapping(address => uint256) deposits;
    }
}

#[public]
impl Vault {
    pub fn deposit(&mut self) {
        let sender = self.vm().msg_sender();
        let amount = self.vm().msg_value();
        // BUG: .get() returns a copy, mutations don't persist
        let mut current = self.deposits.get(sender);
        current = current + amount;
        let mut total = self.total_deposited.get();
        total = total + amount;
    }

    pub fn get_deposit(&self, addr: alloy_primitives::Address) -> U256 {
        self.deposits.get(addr)
    }

    pub fn get_total(&self) -> U256 {
        self.total_deposited.get()
    }
}
