#![cfg_attr(not(any(test, feature = "export-abi")), no_main)]
#![cfg_attr(not(any(test, feature = "export-abi")), no_std)]
#[macro_use]
extern crate alloc;

use alloc::{vec, vec::Vec};
use stylus_sdk::prelude::*;
use alloy_primitives::{Address, U256};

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
        // FIX: use .setter().set() to persist mapping updates
        let current = self.deposits.get(sender);
        self.deposits.setter(sender).set(current + amount);
        let total = self.total_deposited.get();
        self.total_deposited.set(total + amount);
    }

    pub fn get_deposit(&self, addr: Address) -> U256 {
        self.deposits.get(addr)
    }

    pub fn get_total(&self) -> U256 {
        self.total_deposited.get()
    }
}
