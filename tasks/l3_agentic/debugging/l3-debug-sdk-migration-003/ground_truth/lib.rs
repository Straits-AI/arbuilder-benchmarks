#![cfg_attr(not(any(test, feature = "export-abi")), no_main)]
#![cfg_attr(not(any(test, feature = "export-abi")), no_std)]
#[macro_use]
extern crate alloc;

use alloc::{vec, vec::Vec};
use stylus_sdk::prelude::*;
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
        // FIX: use self.vm().msg_value() instead of msg::value()
        let amount = self.vm().msg_value();
        let current = self.balance.get();
        self.balance.set(current + amount);
    }

    pub fn get_owner(&self) -> Address {
        // FIX: use self.vm().msg_sender() instead of msg::sender()
        self.vm().msg_sender()
    }

    pub fn get_balance(&self) -> U256 {
        self.balance.get()
    }
}
